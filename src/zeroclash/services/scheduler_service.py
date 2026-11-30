"""Application service orchestrating scheduling proposals, validation, and human approval."""

from collections.abc import Callable
import re
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from zeroclash.domain.disruption import (
    detect_affected_activity_ids,
    expand_windows,
    parse_extra_unavailability,
)
from zeroclash.domain.exceptions import (
    EntityNotFoundError,
    ScheduleValidationError,
    StaleProposalError,
)
from zeroclash.domain.models import (
    SLOTS_PER_DAY,
    Activity,
    CatalogAdditions,
    DayOfWeek,
    EntityUnavailability,
    GenerationProposalContext,
    Group,
    InstitutionProfile,
    InstructorSubstitution,
    OperationType,
    Person,
    ProposalStatus,
    RepairProposalContext,
    Resource,
    ResourceType,
    ScheduleProposal,
    ScheduleState,
    SubjectRequirement,
    TimeWindow,
    activity_instructor_ids,
    compute_catalog_additions_fingerprint,
    compute_generation_context_fingerprint,
    compute_repair_context_fingerprint,
    compute_schedule_state_fingerprint,
    expand_subject_requirements,
    institution_default_operating_windows,
    is_additional_resource_compatible,
    is_primary_resource_compatible,
    resolve_updated_preferences,
    slot_to_clock,
    verify_sha256_fingerprint,
    weekly_teaching_load,
)
from zeroclash.domain.requests import (
    AddActivityRequest,
    CreateInstitutionWorkspaceRequest,
    DraftGroupRequest,
    DraftPersonRequest,
    GenerateTimetableRequest,
    RepairScheduleRequest,
    UpdateActivityRequest,
    WorkspaceResourceRequest,
)
from zeroclash.repository.base import ScheduleRepository
from zeroclash.services.diff import compute_schedule_diff
from zeroclash.solver.engine import solve_schedule
from zeroclash.solver.status import SolverOutcomeStatus, SolverResult, describe_solver_status
from zeroclash.validator.deterministic import (
    ValidationResult,
    validate_schedule,
    validate_workspace_catalog,
)

_ROOM_RESOURCE_TYPES: frozenset[ResourceType] = frozenset(
    {
        ResourceType.LECTURE_HALL,
        ResourceType.COMPUTER_LAB,
        ResourceType.SEMINAR_ROOM,
    }
)


class TeacherChange(BaseModel):
    """One teacher change in a proposal, and why it may or may not be automatic."""

    model_config = ConfigDict(extra="forbid")

    reason: str
    activity_id: str
    activity_title: str
    from_person_id: str | None = None
    from_person_name: str | None = None
    to_person_id: str | None = None
    to_person_name: str | None = None
    affected_activity_ids: list[str] = Field(default_factory=list)
    approval_reasons: list[str] = Field(default_factory=list)

    @property
    def automatic_allowed(self) -> bool:
        """Return True only when nothing requires an administrator."""
        return not self.approval_reasons


class RecoveryPlan(BaseModel):
    """The validated recovery options available for one disruption.

    Every proposal in `alternatives` was produced by a real OR-Tools solve and passed
    the independent deterministic validator. `rejected_strategies` records, in plain
    words, why each strategy that was tried did not yield an option, so an empty plan
    still explains itself rather than looking like a silent failure.
    """

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    reason: str
    base_revision: int
    affected_activity_ids: list[str] = Field(default_factory=list)
    alternatives: list[ScheduleProposal] = Field(default_factory=list)
    rejected_strategies: list[str] = Field(default_factory=list)
    summary: str

    @property
    def has_options(self) -> bool:
        """Return True when at least one solved, validated recovery option exists."""
        return bool(self.alternatives)


class WorkspaceSetupResult(BaseModel):
    """Outcome of creating one institution workspace.

    `timetable_generated` is deliberately absent: creating a workspace writes the
    academic catalog and the UNSCHEDULED activity set only. The timetable itself still
    has to be produced by OR-Tools and pass independent validation, so this result can
    never be mistaken for a finished timetable.
    """

    model_config = ConfigDict(extra="forbid")

    institution_name: str
    institution_type: str
    revision_number: int
    replaced_existing: bool
    backup_path: str | None = None
    people_created: int
    groups_created: int
    resources_created: int
    subject_requirements_created: int
    activities_created: int
    total_weekly_slots_required: int
    schedulable_slots_per_week: int
    warnings: list[str] = Field(default_factory=list)
    summary: str

AUTONOMOUS_ACTOR = "autonomous_agent"

_APPROVABLE_SOLVER_STATUSES = frozenset(
    {SolverOutcomeStatus.OPTIMAL.value, SolverOutcomeStatus.FEASIBLE.value}
)


def _slugify(text: str, fallback: str) -> str:
    """Return a short lowercase slug suitable for embedding in an identifier."""
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:24] or fallback


def _generate_unique_activity_id(title: str, existing_ids: set[str]) -> str:
    """Create a readable, collision-free activity identifier."""
    slug = _slugify(title, "activity")
    while True:
        candidate = f"act_{slug}_{uuid4().hex[:6]}"
        if candidate not in existing_ids:
            return candidate


def _generate_unique_entity_id(prefix: str, name: str, existing_ids: set[str]) -> str:
    """Create a readable, collision-free persistent ID for a new person or group.

    Python owns every persistent identifier. A draft entity supplied by the agent
    carries only a `client_ref` that is meaningful inside one request; this function
    turns it into a stable ID following the same convention as the seed catalog
    (`inst_<slug>_<suffix>`, `grp_<slug>_<suffix>`).
    """
    slug = _slugify(name, prefix)
    while True:
        candidate = f"{prefix}_{slug}_{uuid4().hex[:6]}"
        if candidate not in existing_ids:
            return candidate


class SchedulerService:
    """Coordinates repository state, OR-Tools optimization, deterministic validation, and approval."""

    def __init__(
        self,
        repository: ScheduleRepository,
        solver_fn: Callable[..., SolverResult] = solve_schedule,
        validator_fn: Callable[..., ValidationResult] = validate_schedule,
        solver_timeout_seconds: float = 5.0,
        generation_timeout_seconds: float = 30.0,
    ) -> None:
        self.repository = repository
        self.solver_fn = solver_fn
        self.validator_fn = validator_fn
        self.solver_timeout_seconds = solver_timeout_seconds
        self.generation_timeout_seconds = generation_timeout_seconds

    def _validate_activity_references(
        self,
        activity: Activity,
        active_state: ScheduleState,
        *,
        strict_preferred_primary: bool = False,
        strict_preferred_additional: bool = False,
    ) -> None:
        """Verify instructors, group, and preferred resources exist (and optionally match type/capacity).

        Every instructor is checked, not just the primary one, so a co-instructor can never
        reference a Person record that does not exist in the state being scheduled.
        """
        people_by_id = {p.id: p for p in active_state.people}
        groups_by_id = {g.id: g for g in active_state.groups}
        resources_by_id = {r.id: r for r in active_state.resources}

        if activity.person_id in activity.co_person_ids:
            raise ScheduleValidationError(
                [
                    f"Activity '{activity.id}' lists its primary instructor "
                    f"'{activity.person_id}' again as a co-instructor."
                ]
            )

        for instructor_id in activity_instructor_ids(activity):
            if instructor_id not in people_by_id:
                raise EntityNotFoundError("person", instructor_id)

        if activity.group_id not in groups_by_id:
            raise EntityNotFoundError("group", activity.group_id)

        group = groups_by_id[activity.group_id]

        for res_id in activity.preferred_resource_ids:
            res = resources_by_id.get(res_id)
            if res is None:
                raise EntityNotFoundError("resource", res_id)
            if strict_preferred_primary and not is_primary_resource_compatible(
                res, activity.required_resource_type, group.size
            ):
                if res.resource_type != activity.required_resource_type:
                    raise ScheduleValidationError(
                        [
                            f"Preferred room '{res.name}' has type '{res.resource_type.value}', "
                            f"which does not match required type '{activity.required_resource_type.value}'."
                        ]
                    )
                raise ScheduleValidationError(
                    [
                        f"Preferred room '{res.name}' (capacity {res.capacity}) cannot accommodate "
                        f"group '{group.name}' (size {group.size})."
                    ]
                )

        for res_id in activity.preferred_additional_resource_ids:
            res = resources_by_id.get(res_id)
            if res is None:
                raise EntityNotFoundError("resource", res_id)
            if strict_preferred_additional and not is_additional_resource_compatible(
                res, activity.additional_resource_types
            ):
                raise ScheduleValidationError(
                    [
                        f"Preferred additional resource '{res.name}' has type "
                        f"'{res.resource_type.value}', which does not match additional_resource_types."
                    ]
                )

    def _resolve_draft_availability(
        self,
        *,
        kind: str,
        client_ref: str,
        name: str,
        availability: list[TimeWindow],
        use_institution_default: bool,
        profile: InstitutionProfile | None = None,
        opt_in_field: str = "use_institution_default_availability",
    ) -> list[TimeWindow]:
        """Resolve a draft entity's availability without ever inventing one.

        Availability comes from exactly two places: explicit windows in the request, or
        an explicit opt-in to the institution's own configured operating window. Silence
        is never treated as consent -- it raises a focused question instead, because a
        guessed availability window would silently decide when real people must work.

        The institution default is derived from `profile` (the institution being created
        or the active one), never from a hardcoded week.
        """
        if availability:
            return [window.model_copy(deep=True) for window in availability]
        effective_profile = profile or InstitutionProfile()
        if use_institution_default:
            return institution_default_operating_windows(effective_profile)
        raise ScheduleValidationError(
            [
                f"New {kind} '{name}' (client_ref='{client_ref}') has no availability windows, "
                f"and ZeroClash never invents availability. Please either provide explicit "
                f"availability windows for '{client_ref}', or confirm the institution's "
                f"configured operating window ({effective_profile.describe()}) by setting "
                f"{opt_in_field}=true for that draft."
            ]
        )

    def _reject_ambiguous_name(
        self,
        *,
        kind: str,
        draft_name: str,
        client_ref: str,
        existing_by_name: dict[str, str],
        reference_field: str,
    ) -> None:
        """Refuse to create a new record whose name matches an existing one.

        An ambiguous name must never be silently treated as a brand-new entity: that is
        how duplicate instructors and phantom sections get into a catalog. The user is
        asked to disambiguate by real ID instead.
        """
        existing_id = existing_by_name.get(draft_name.strip().casefold())
        if existing_id is None:
            return
        raise ScheduleValidationError(
            [
                f"A {kind} named '{draft_name}' already exists in the catalog "
                f"(id='{existing_id}'). This request is ambiguous: if you mean that existing "
                f"{kind}, reference it by {reference_field}='{existing_id}' instead of creating "
                f"a new record; if this is genuinely a different {kind}, give a distinguishing "
                f"name before adding it as client_ref='{client_ref}'."
            ]
        )

    def _resolve_catalog_additions(
        self,
        request: AddActivityRequest,
        active_state: ScheduleState,
    ) -> tuple[CatalogAdditions, dict[str, str]]:
        """Turn draft catalog entities into validated domain records with stable IDs.

        Returns the authorized `CatalogAdditions` plus a map from each request-scoped
        `client_ref` to the persistent ID Python generated for it. Raises before anything
        is written if the drafts are ambiguous, incomplete, or collide with the catalog.
        """
        if request.catalog_additions is None:
            return CatalogAdditions(), {}

        people_by_name = {
            person.name.strip().casefold(): person.id for person in active_state.people
        }
        groups_by_name = {
            group.name.strip().casefold(): group.id for group in active_state.groups
        }
        existing_person_ids = {person.id for person in active_state.people}
        existing_group_ids = {group.id for group in active_state.groups}

        ref_to_id: dict[str, str] = {}
        new_people: list[Person] = []
        new_groups: list[Group] = []
        seen_person_names: dict[str, str] = {}
        seen_group_names: dict[str, str] = {}

        for draft in request.catalog_additions.people:
            self._reject_ambiguous_name(
                kind="instructor",
                draft_name=draft.name,
                client_ref=draft.client_ref,
                existing_by_name=people_by_name,
                reference_field="person_id",
            )
            name_key = draft.name.strip().casefold()
            if name_key in seen_person_names:
                raise ScheduleValidationError(
                    [
                        f"catalog_additions lists two new instructors both named '{draft.name}' "
                        f"(client_ref='{seen_person_names[name_key]}' and "
                        f"client_ref='{draft.client_ref}'). Give them distinguishing names, or "
                        "reference one of them a single time."
                    ]
                )
            seen_person_names[name_key] = draft.client_ref

            availability = self._resolve_draft_availability(
                kind="instructor",
                client_ref=draft.client_ref,
                name=draft.name,
                availability=draft.availability,
                use_institution_default=draft.use_institution_default_availability,
            )
            new_id = _generate_unique_entity_id(
                "inst", draft.name, existing_person_ids | set(ref_to_id.values())
            )
            existing_person_ids.add(new_id)
            ref_to_id[draft.client_ref] = new_id
            new_people.append(
                Person(id=new_id, name=draft.name, role=draft.role, availability=availability)
            )

        for draft in request.catalog_additions.groups:
            self._reject_ambiguous_name(
                kind="student group",
                draft_name=draft.name,
                client_ref=draft.client_ref,
                existing_by_name=groups_by_name,
                reference_field="group_id",
            )
            name_key = draft.name.strip().casefold()
            if name_key in seen_group_names:
                raise ScheduleValidationError(
                    [
                        f"catalog_additions lists two new student groups both named "
                        f"'{draft.name}' (client_ref='{seen_group_names[name_key]}' and "
                        f"client_ref='{draft.client_ref}'). Give them distinguishing names, or "
                        "reference one of them a single time."
                    ]
                )
            seen_group_names[name_key] = draft.client_ref

            availability = self._resolve_draft_availability(
                kind="student group",
                client_ref=draft.client_ref,
                name=draft.name,
                availability=draft.availability,
                use_institution_default=draft.use_institution_default_availability,
            )
            new_id = _generate_unique_entity_id(
                "grp", draft.name, existing_group_ids | set(ref_to_id.values())
            )
            existing_group_ids.add(new_id)
            ref_to_id[draft.client_ref] = new_id
            new_groups.append(
                Group(id=new_id, name=draft.name, size=draft.size, availability=availability)
            )

        return CatalogAdditions(people=new_people, groups=new_groups), ref_to_id

    def _validate_add_references(
        self,
        request: AddActivityRequest,
        reference_state: ScheduleState,
        *,
        resolved_person_id: str,
        resolved_co_person_ids: list[str],
        resolved_group_id: str,
    ) -> str:
        """Validate referenced entities and return a unique activity ID for ADD.

        `reference_state` already contains any new people and student groups this
        proposal introduces, so a draft instructor resolves exactly like an existing one.
        """
        existing_activity_ids = {a.id for a in reference_state.activities}

        normalized_title = request.title.strip().casefold()
        duplicate = next(
            (
                a
                for a in reference_state.activities
                if a.group_id == resolved_group_id
                and a.title.strip().casefold() == normalized_title
            ),
            None,
        )
        if duplicate is not None:
            groups_by_id = {g.id: g for g in reference_state.groups}
            group_label = (
                groups_by_id[resolved_group_id].name
                if resolved_group_id in groups_by_id
                else resolved_group_id
            )
            raise ScheduleValidationError(
                [
                    f"A '{duplicate.title}' activity (activity_id='{duplicate.id}') already exists "
                    f"for group '{group_label}'. This ADD request is ambiguous: clarify whether you "
                    f"want to update that existing activity instead (use propose_update with "
                    f"activity_id='{duplicate.id}'), or confirm this is a genuinely new, separate "
                    "section (e.g. by giving it a distinguishing title) before adding a duplicate."
                ]
            )

        if request.activity_id is not None:
            if request.activity_id in existing_activity_ids:
                raise ScheduleValidationError(
                    [f"Activity ID '{request.activity_id}' already exists in active schedule."]
                )
            new_id = request.activity_id
        else:
            new_id = _generate_unique_activity_id(request.title, existing_activity_ids)

        probe_activity = Activity(
            id=new_id,
            title=request.title,
            person_id=resolved_person_id,
            co_person_ids=list(resolved_co_person_ids),
            group_id=resolved_group_id,
            duration_slots=request.duration_slots,
            required_resource_type=request.required_resource_type,
            additional_resource_types=list(request.additional_resource_types),
            preferred_days=list(request.preferred_days),
            preferred_start_slots=list(request.preferred_start_slots),
            preferred_resource_ids=list(request.preferred_resource_ids),
            preferred_additional_resource_ids=list(request.preferred_additional_resource_ids),
        )
        self._validate_activity_references(probe_activity, reference_state)
        return new_id

    def _build_rejected_unapprovable_proposal(
        self,
        *,
        active_state: ScheduleState,
        operation: OperationType,
        summary: str,
        solver_status: str,
        solver_message: str,
        solve_time_ms: float,
        errors: list[str],
        affected_activity_ids: list[str] | None = None,
    ) -> ScheduleProposal:
        """Return an unsaved, non-approvable proposal explaining why scheduling failed."""
        return ScheduleProposal(
            base_revision=active_state.revision_number,
            operation=operation,
            summary=summary,
            proposed_state=active_state.model_copy(deep=True),
            diffs=[],
            moved_activity_ids=[],
            affected_activity_ids=list(affected_activity_ids or []),
            solver_status=solver_status,
            solver_message=solver_message,
            solve_time_ms=solve_time_ms,
            validation_passed=False,
            validation_errors=errors,
            status=ProposalStatus.REJECTED,
        )

    def _build_no_changes_needed_proposal(
        self,
        *,
        active_state: ScheduleState,
        reason: str,
        solver_message: str = "",
        solve_time_ms: float = 0.0,
    ) -> ScheduleProposal:
        """Return an unsaved NO_CHANGES_NEEDED response without creating a PENDING proposal."""
        msg = solver_message or describe_solver_status(SolverOutcomeStatus.NO_CHANGES_NEEDED)
        return ScheduleProposal(
            base_revision=active_state.revision_number,
            operation=OperationType.REPAIR,
            summary=(
                f"No changes needed for '{reason}': "
                "no scheduled activities are affected by the reported disruption."
            ),
            proposed_state=active_state.model_copy(deep=True),
            diffs=[],
            moved_activity_ids=[],
            affected_activity_ids=[],
            solver_status=SolverOutcomeStatus.NO_CHANGES_NEEDED.value,
            solver_message=msg,
            solve_time_ms=solve_time_ms,
            validation_passed=True,
            validation_errors=[],
            status=ProposalStatus.REJECTED,
        )

    def _validate_repair_request(
        self,
        request: RepairScheduleRequest,
        active_state: ScheduleState,
    ) -> None:
        """Validate disruption structure and referenced entities before REPAIR solving."""
        if not isinstance(request, RepairScheduleRequest):
            raise ScheduleValidationError(
                ["REPAIR requires a valid RepairScheduleRequest object."]
            )

        if not (
            request.unavailable_people
            or request.unavailable_resources
            or request.unavailable_groups
            or request.affected_activity_ids
        ):
            raise ScheduleValidationError(
                [
                    "REPAIR requires meaningful disruption information or explicit "
                    "affected_activity_ids."
                ]
            )

        people_by_id = {p.id: p for p in active_state.people}
        groups_by_id = {g.id: g for g in active_state.groups}
        resources_by_id = {r.id: r for r in active_state.resources}
        activities_by_id = {a.id: a for a in active_state.activities}

        def _validate_entries(
            entries: list[EntityUnavailability],
            valid_ids: set[str],
            entity_type: str,
        ) -> None:
            for entry in entries:
                if entry.entity_id not in valid_ids:
                    raise EntityNotFoundError(entity_type, entry.entity_id)
                if not entry.windows:
                    raise ScheduleValidationError(
                        [f"Disruption entry for {entity_type} '{entry.entity_id}' has no time windows."]
                    )
                for win in entry.windows:
                    if not (0 <= win.start_slot < win.end_slot <= SLOTS_PER_DAY):
                        raise ScheduleValidationError(
                            [
                                f"Disruption window for {entity_type} '{entry.entity_id}' has "
                                f"invalid slot range [{win.start_slot}, {win.end_slot})."
                            ]
                        )

        _validate_entries(request.unavailable_people, set(people_by_id), "person")
        _validate_entries(request.unavailable_resources, set(resources_by_id), "resource")
        _validate_entries(request.unavailable_groups, set(groups_by_id), "group")

        for act_id in request.affected_activity_ids:
            if act_id not in activities_by_id:
                raise EntityNotFoundError("activity", act_id)

    def _resolve_workspace_resource_hours(
        self,
        draft: WorkspaceResourceRequest,
        profile: InstitutionProfile,
    ) -> list[TimeWindow]:
        """Resolve a new room's operating hours without ever inventing them."""
        if draft.operating_hours:
            return [window.model_copy(deep=True) for window in draft.operating_hours]
        if draft.use_institution_default_operating_hours:
            return institution_default_operating_windows(profile)
        raise ScheduleValidationError(
            [
                f"New room '{draft.name}' (client_ref='{draft.client_ref}') has no operating "
                "hours, and ZeroClash never invents them. Either provide explicit operating "
                f"hours, or confirm the institution's configured operating window "
                f"({profile.describe()}) by setting "
                "use_institution_default_operating_hours=true for that room."
            ]
        )

    def create_institution_workspace(
        self,
        request: CreateInstitutionWorkspaceRequest,
        actor: str = "human",
    ) -> WorkspaceSetupResult:
        """Create the academic workspace of one college or university, atomically.

        This writes the institution profile, the academic catalog (instructors,
        sections, rooms), the weekly teaching requirements, and the UNSCHEDULED activity
        set expanded from them. It writes no assignments: the timetable is produced
        afterwards by `generate_full_timetable`, which runs OR-Tools and independent
        validation exactly as it always has.

        Safety properties:

        * An existing workspace holding academic data is never replaced unless the
          request sets `confirm_replace_existing`, and the refusal names what would be
          lost.
        * The previous record is backed up to a timestamped JSON file before any write.
        * The whole catalog is validated by the independent deterministic validator
          BEFORE anything is persisted; on any error nothing is written at all.
        * Python generates every persistent ID. The caller supplies only request-scoped
          `client_ref`s, so the model never mints a database identifier.
        """
        if not isinstance(request, CreateInstitutionWorkspaceRequest):
            raise ScheduleValidationError(
                ["Workspace creation requires a valid CreateInstitutionWorkspaceRequest."]
            )

        profile = request.profile.to_profile()
        existing = self.repository.describe_existing_workspace()
        holds_academic_data = bool(existing) and bool(
            existing.get("people") or existing.get("groups") or existing.get("activities")
        )

        if holds_academic_data and not request.confirm_replace_existing:
            assert existing is not None
            raise ScheduleValidationError(
                [
                    "This would replace the existing workspace for "
                    f"'{existing['institution_name']}' "
                    f"({existing['institution_type']}, revision "
                    f"#{existing['revision_number']}): "
                    f"{existing['people']} instructor(s), {existing['groups']} section(s), "
                    f"{existing['resources']} room(s), {existing['activities']} class(es), "
                    f"and {existing['assignments']} timetable placement(s) would no longer "
                    "be the active workspace. The previous record is backed up first, but "
                    "ZeroClash will not overwrite an institution by accident. Confirm "
                    "explicitly with confirm_replace_existing=true."
                ]
            )

        taken_ids: set[str] = set()
        warnings: list[str] = []

        # --- instructors -------------------------------------------------
        people: list[Person] = []
        person_id_by_ref: dict[str, str] = {}
        names_seen: dict[str, str] = {}
        for draft in request.instructors:
            folded = draft.name.strip().casefold()
            if folded in names_seen:
                raise ScheduleValidationError(
                    [
                        f"Two instructors in this request are both named '{draft.name}' "
                        f"(client_ref='{names_seen[folded]}' and "
                        f"client_ref='{draft.client_ref}'). An ambiguous name is never "
                        "silently treated as two different people: give each a "
                        "distinguishing name."
                    ]
                )
            names_seen[folded] = draft.client_ref
            person_id = _generate_unique_entity_id("inst", draft.name, taken_ids)
            taken_ids.add(person_id)
            person_id_by_ref[draft.client_ref] = person_id
            people.append(
                Person(
                    id=person_id,
                    name=draft.name,
                    role=draft.role,
                    max_weekly_slots=draft.max_weekly_slots,
                    availability=self._resolve_draft_availability(
                        kind="instructor",
                        client_ref=draft.client_ref,
                        name=draft.name,
                        availability=draft.availability,
                        use_institution_default=draft.use_institution_default_availability,
                        profile=profile,
                    ),
                )
            )

        # --- sections ----------------------------------------------------
        groups: list[Group] = []
        group_id_by_ref: dict[str, str] = {}
        group_names_seen: dict[str, str] = {}
        for draft in request.groups:
            folded = draft.name.strip().casefold()
            if folded in group_names_seen:
                raise ScheduleValidationError(
                    [
                        f"Two sections in this request are both named '{draft.name}' "
                        f"(client_ref='{group_names_seen[folded]}' and "
                        f"client_ref='{draft.client_ref}'). Give each section a "
                        "distinguishing name."
                    ]
                )
            group_names_seen[folded] = draft.client_ref
            group_id = _generate_unique_entity_id("grp", draft.name, taken_ids)
            taken_ids.add(group_id)
            group_id_by_ref[draft.client_ref] = group_id
            groups.append(
                Group(
                    id=group_id,
                    name=draft.name,
                    size=draft.size,
                    availability=self._resolve_draft_availability(
                        kind="student section",
                        client_ref=draft.client_ref,
                        name=draft.name,
                        availability=draft.availability,
                        use_institution_default=draft.use_institution_default_availability,
                        profile=profile,
                    ),
                    department=draft.department,
                    program=draft.program,
                    academic_level=draft.academic_level,
                    section=draft.section,
                )
            )

        # --- rooms and equipment -----------------------------------------
        resources: list[Resource] = []
        for draft in request.resources:
            prefix = "room" if draft.resource_type in _ROOM_RESOURCE_TYPES else "eq"
            resource_id = _generate_unique_entity_id(prefix, draft.name, taken_ids)
            taken_ids.add(resource_id)
            resources.append(
                Resource(
                    id=resource_id,
                    name=draft.name,
                    resource_type=draft.resource_type,
                    capacity=draft.capacity,
                    operating_hours=self._resolve_workspace_resource_hours(draft, profile),
                )
            )

        # --- weekly teaching requirements --------------------------------
        requirements: list[SubjectRequirement] = []
        for draft in request.subjects:
            requirement_id = _generate_unique_entity_id(
                "req", f"{draft.subject}_{draft.group_ref}", taken_ids
            )
            taken_ids.add(requirement_id)
            requirements.append(
                SubjectRequirement(
                    id=requirement_id,
                    subject=draft.subject,
                    group_id=group_id_by_ref[draft.group_ref],
                    instructor_ids=[person_id_by_ref[ref] for ref in draft.instructor_refs],
                    co_instructor_ids=[
                        person_id_by_ref[ref] for ref in draft.co_instructor_refs
                    ],
                    sessions_per_week=draft.sessions_per_week,
                    duration_slots=draft.duration_slots or profile.default_period_slots,
                    required_resource_type=draft.required_resource_type,
                    additional_resource_types=list(draft.additional_resource_types),
                    preferred_days=list(draft.preferred_days),
                    preferred_start_slots=list(draft.preferred_start_slots),
                    allow_automatic_substitution=draft.allow_automatic_substitution,
                )
            )

        groups_by_id = {group.id: group for group in groups}
        activities = expand_subject_requirements(
            requirements,
            groups_by_id=groups_by_id,
            existing_activity_ids=sorted(taken_ids),
        )

        workspace_state = ScheduleState(
            revision_number=1,
            timezone=profile.timezone,
            profile=profile,
            people=people,
            groups=groups,
            resources=resources,
            subject_requirements=requirements,
            activities=activities,
            assignments=[],
        )

        # Independent deterministic validation BEFORE anything is written.
        catalog_check = validate_workspace_catalog(workspace_state)
        warnings.extend(catalog_check.warnings)
        if not catalog_check.passed:
            raise ScheduleValidationError(catalog_check.errors)

        weekly_slots_required = sum(
            requirement.total_slots_per_week() for requirement in requirements
        )
        schedulable_slots = sum(
            len(profile.open_slots_for_day(day)) for day in profile.working_days
        )
        summary = (
            f"Created {profile.institution_type.value} workspace '{profile.name}': "
            f"{len(people)} instructor(s), {len(groups)} section(s), "
            f"{len(resources)} room(s)/resource(s), {len(requirements)} subject "
            f"requirement(s) expanded into {len(activities)} unscheduled class(es). "
            "No timetable placements were written."
        )

        committed, backup_path = self.repository.initialize_workspace(
            workspace_state,
            actor=actor,
            summary=summary,
        )

        return WorkspaceSetupResult(
            institution_name=profile.name,
            institution_type=profile.institution_type.value,
            revision_number=committed.revision_number,
            replaced_existing=holds_academic_data,
            backup_path=str(backup_path) if backup_path is not None else None,
            people_created=len(committed.people),
            groups_created=len(committed.groups),
            resources_created=len(committed.resources),
            subject_requirements_created=len(committed.subject_requirements),
            activities_created=len(committed.activities),
            total_weekly_slots_required=weekly_slots_required,
            schedulable_slots_per_week=schedulable_slots,
            warnings=warnings,
            summary=summary,
        )

    def propose_add(self, request: AddActivityRequest) -> ScheduleProposal:
        """Propose adding a new activity without moving, modifying, or removing existing ones.

        The request may introduce new instructors and a new student group alongside the
        activity. They are resolved here, merged into the single candidate state, and
        committed with it as one revision -- or, if anything fails, not at all.
        """
        active_state = self.repository.get_active_schedule()
        catalog_additions, ref_to_id = self._resolve_catalog_additions(request, active_state)

        working_state = active_state.model_copy(deep=True)
        working_state.people.extend(
            person.model_copy(deep=True) for person in catalog_additions.people
        )
        working_state.groups.extend(
            group.model_copy(deep=True) for group in catalog_additions.groups
        )

        resolved_person_id = (
            request.person_id
            if request.person_id is not None
            else ref_to_id[str(request.person_ref)]
        )
        resolved_co_person_ids = [
            *request.co_person_ids,
            *(ref_to_id[ref] for ref in request.co_person_refs),
        ]
        resolved_group_id = (
            request.group_id
            if request.group_id is not None
            else ref_to_id[str(request.group_ref)]
        )

        new_activity_id = self._validate_add_references(
            request,
            working_state,
            resolved_person_id=resolved_person_id,
            resolved_co_person_ids=resolved_co_person_ids,
            resolved_group_id=resolved_group_id,
        )

        new_activity = Activity(
            id=new_activity_id,
            title=request.title,
            person_id=resolved_person_id,
            co_person_ids=resolved_co_person_ids,
            group_id=resolved_group_id,
            duration_slots=request.duration_slots,
            required_resource_type=request.required_resource_type,
            additional_resource_types=list(request.additional_resource_types),
            preferred_days=list(request.preferred_days),
            preferred_start_slots=list(request.preferred_start_slots),
            preferred_resource_ids=list(request.preferred_resource_ids),
            preferred_additional_resource_ids=list(request.preferred_additional_resource_ids),
        )

        additions_for_proposal = None if catalog_additions.is_empty else catalog_additions
        working_state.activities.append(new_activity)

        locked_ids = {a.id for a in active_state.activities}
        baseline_map = {a.activity_id: a for a in active_state.assignments}
        required_days = set(request.required_days) if request.required_days else None
        required_start_slots = (
            set(request.required_start_slots) if request.required_start_slots else None
        )

        solver_result = self.solver_fn(
            working_state,
            operation=OperationType.ADD,
            locked_activity_ids=locked_ids,
            target_activity_id=new_activity_id,
            allow_move_others=False,
            baseline_assignments=baseline_map,
            timeout_seconds=self.solver_timeout_seconds,
            required_days=required_days,
            required_start_slots=required_start_slots,
        )

        if solver_result.status not in (
            SolverOutcomeStatus.OPTIMAL,
            SolverOutcomeStatus.FEASIBLE,
        ):
            reason = solver_result.message or (
                f"Solver ended with status {solver_result.status.value}."
            )
            return self._build_rejected_unapprovable_proposal(
                active_state=active_state,
                operation=OperationType.ADD,
                summary=f"Cannot add '{new_activity.title}': {reason}",
                solver_status=solver_result.status.value,
                solver_message=solver_result.message,
                solve_time_ms=solver_result.solve_time_ms,
                errors=[reason],
            )

        candidate_state = working_state.model_copy(
            deep=True,
            update={"assignments": solver_result.assignments},
        )
        validation = self.validator_fn(
            baseline_state=active_state,
            candidate_state=candidate_state,
            operation=OperationType.ADD,
            allow_move_others=False,
            required_days=required_days,
            required_start_slots=required_start_slots,
            catalog_additions=additions_for_proposal,
        )
        diff_report = compute_schedule_diff(active_state, candidate_state)

        combined_errors = list(validation.errors)
        if diff_report.moved_existing_count > 0:
            combined_errors.append(
                f"ADD policy violation: {diff_report.moved_existing_count} existing activity(s) moved."
            )

        if not validation.passed or combined_errors:
            return self._build_rejected_unapprovable_proposal(
                active_state=active_state,
                operation=OperationType.ADD,
                summary=(
                    f"Proposed addition of '{new_activity.title}' failed independent validation: "
                    + "; ".join(combined_errors)
                ),
                solver_status=solver_result.status.value,
                solver_message=solver_result.message,
                solve_time_ms=solver_result.solve_time_ms,
                errors=combined_errors,
            )

        added_item = next(
            (item for item in diff_report.items if item.activity_id == new_activity_id),
            None,
        )
        summary = (
            added_item.summary
            if added_item is not None
            else f"Added '{new_activity.title}' ({new_activity_id})."
        )

        proposal = ScheduleProposal(
            base_revision=active_state.revision_number,
            operation=OperationType.ADD,
            summary=summary,
            proposed_state=candidate_state,
            diffs=diff_report.items,
            moved_activity_ids=diff_report.moved_activity_ids,
            catalog_additions=additions_for_proposal,
            solver_status=solver_result.status.value,
            solver_message=solver_result.message,
            solve_time_ms=solver_result.solve_time_ms,
            validation_passed=True,
            validation_errors=[],
            validated_state_hash=compute_schedule_state_fingerprint(candidate_state),
            validated_context_hash=(
                compute_catalog_additions_fingerprint(additions_for_proposal)
                if additions_for_proposal is not None
                else None
            ),
            status=ProposalStatus.PENDING,
        )
        return self.repository.save_proposal(proposal)

    def propose_update(self, request: UpdateActivityRequest) -> ScheduleProposal:
        """Propose updating an existing activity, protecting other activities unless permitted."""
        active_state = self.repository.get_active_schedule()
        existing_index = next(
            (
                idx
                for idx, act in enumerate(active_state.activities)
                if act.id == request.activity_id
            ),
            None,
        )
        if existing_index is None:
            raise EntityNotFoundError("activity", request.activity_id)

        existing_activity = active_state.activities[existing_index]
        people_by_id = {p.id: p for p in active_state.people}
        groups_by_id = {g.id: g for g in active_state.groups}
        resources_by_id = {r.id: r for r in active_state.resources}

        target_person_id = (
            request.person_id if request.person_id is not None else existing_activity.person_id
        )
        if target_person_id not in people_by_id:
            raise EntityNotFoundError("person", target_person_id)

        target_co_person_ids = (
            list(request.co_person_ids)
            if request.co_person_ids is not None
            else list(existing_activity.co_person_ids)
        )
        if target_person_id in target_co_person_ids:
            raise ScheduleValidationError(
                [
                    f"Activity '{request.activity_id}': instructor '{target_person_id}' cannot be "
                    "both the primary instructor and a co-instructor."
                ]
            )
        for co_person_id in target_co_person_ids:
            if co_person_id not in people_by_id:
                raise EntityNotFoundError("person", co_person_id)

        target_group_id = (
            request.group_id if request.group_id is not None else existing_activity.group_id
        )
        target_group = groups_by_id.get(target_group_id)
        if target_group is None:
            raise EntityNotFoundError("group", target_group_id)

        target_required_type = (
            request.required_resource_type
            if request.required_resource_type is not None
            else existing_activity.required_resource_type
        )
        target_additional_types = (
            list(request.additional_resource_types)
            if request.additional_resource_types is not None
            else list(existing_activity.additional_resource_types)
        )

        resolved_primary_prefs, resolved_add_prefs = resolve_updated_preferences(
            existing_activity,
            target_group_id=target_group_id,
            target_group_size=target_group.size,
            target_required_type=target_required_type,
            target_additional_types=target_additional_types,
            requested_preferred_primary=request.preferred_resource_ids,
            requested_preferred_additional=request.preferred_additional_resource_ids,
            resources_by_id=resources_by_id,
        )

        updates: dict[str, object] = {
            "preferred_resource_ids": resolved_primary_prefs,
            "preferred_additional_resource_ids": resolved_add_prefs,
        }
        for field_name in (
            "title",
            "person_id",
            "co_person_ids",
            "group_id",
            "duration_slots",
            "required_resource_type",
            "additional_resource_types",
            "preferred_days",
            "preferred_start_slots",
        ):
            val = getattr(request, field_name)
            if val is not None:
                updates[field_name] = list(val) if isinstance(val, list) else val

        updated_activity = existing_activity.model_copy(deep=True, update=updates)

        # required_days/required_start_slots are transient hard solve-time constraints, not
        # persisted Activity fields, so a request specifying only those must not be treated
        # as a no-op even though the Activity definition itself is unchanged.
        has_explicit_requirement = bool(request.required_days) or bool(request.required_start_slots)
        if (
            updated_activity.model_dump() == existing_activity.model_dump()
            and not has_explicit_requirement
        ):
            raise ScheduleValidationError(
                [
                    f"Update request for activity '{request.activity_id}' specifies no actual "
                    "changes compared to the current schedule."
                ]
            )

        self._validate_activity_references(
            updated_activity,
            active_state,
            strict_preferred_primary=request.preferred_resource_ids is not None,
            strict_preferred_additional=request.preferred_additional_resource_ids is not None,
        )

        working_state = active_state.model_copy(deep=True)
        working_state.activities[existing_index] = updated_activity

        locked_ids = (
            set()
            if request.allow_move_others
            else {a.id for a in active_state.activities if a.id != request.activity_id}
        )
        baseline_map = {a.activity_id: a for a in active_state.assignments}
        required_days = set(request.required_days) if request.required_days else None
        required_start_slots = (
            set(request.required_start_slots) if request.required_start_slots else None
        )

        solver_result = self.solver_fn(
            working_state,
            operation=OperationType.UPDATE,
            locked_activity_ids=locked_ids,
            target_activity_id=request.activity_id,
            allow_move_others=request.allow_move_others,
            baseline_assignments=baseline_map,
            timeout_seconds=self.solver_timeout_seconds,
            required_days=required_days,
            required_start_slots=required_start_slots,
        )

        if solver_result.status not in (
            SolverOutcomeStatus.OPTIMAL,
            SolverOutcomeStatus.FEASIBLE,
        ):
            reason = solver_result.message or (
                f"Solver ended with status {solver_result.status.value}."
            )
            if (
                solver_result.status == SolverOutcomeStatus.INFEASIBLE
                and not request.allow_move_others
            ):
                reason = (
                    f"{reason} (allow_move_others=False prevented relocating other activities.)"
                )
            return self._build_rejected_unapprovable_proposal(
                active_state=active_state,
                operation=OperationType.UPDATE,
                summary=f"Cannot update '{updated_activity.title}': {reason}",
                solver_status=solver_result.status.value,
                solver_message=solver_result.message,
                solve_time_ms=solver_result.solve_time_ms,
                errors=[reason],
            )

        candidate_state = working_state.model_copy(
            deep=True,
            update={"assignments": solver_result.assignments},
        )
        validation = self.validator_fn(
            baseline_state=active_state,
            candidate_state=candidate_state,
            operation=OperationType.UPDATE,
            allow_move_others=request.allow_move_others,
            target_activity_id=request.activity_id,
            update_request=request,
            required_days=required_days,
            required_start_slots=required_start_slots,
        )
        diff_report = compute_schedule_diff(
            active_state,
            candidate_state,
            target_activity_id=request.activity_id,
        )

        combined_errors = list(validation.errors)
        if not request.allow_move_others and diff_report.moved_non_target_count > 0:
            combined_errors.append(
                f"UPDATE policy violation: {diff_report.moved_non_target_count} unrelated activity(s) moved "
                "without allow_move_others=True."
            )

        if not validation.passed or combined_errors:
            return self._build_rejected_unapprovable_proposal(
                active_state=active_state,
                operation=OperationType.UPDATE,
                summary=(
                    f"Proposed update of '{updated_activity.title}' failed independent validation: "
                    + "; ".join(combined_errors)
                ),
                solver_status=solver_result.status.value,
                solver_message=solver_result.message,
                solve_time_ms=solver_result.solve_time_ms,
                errors=combined_errors,
            )

        target_item = next(
            (item for item in diff_report.items if item.activity_id == request.activity_id),
            None,
        )
        summary = (
            target_item.summary
            if target_item is not None
            else f"Updated '{updated_activity.title}' ({request.activity_id})."
        )
        if diff_report.moved_non_target_count > 0:
            summary = (
                f"{summary} Moved {diff_report.moved_non_target_count} other activity(s)."
            )

        proposal = ScheduleProposal(
            base_revision=active_state.revision_number,
            operation=OperationType.UPDATE,
            summary=summary,
            proposed_state=candidate_state,
            diffs=diff_report.items,
            moved_activity_ids=diff_report.moved_activity_ids,
            solver_status=solver_result.status.value,
            solver_message=solver_result.message,
            solve_time_ms=solver_result.solve_time_ms,
            validation_passed=True,
            validation_errors=[],
            validated_state_hash=compute_schedule_state_fingerprint(candidate_state),
            status=ProposalStatus.PENDING,
        )
        return self.repository.save_proposal(proposal)

    def propose_repair(self, request: RepairScheduleRequest) -> ScheduleProposal:
        """Propose a clash-free repair for unavailability disruptions, preserving unaffected classes unless permitted."""
        active_state = self.repository.get_active_schedule()
        self._validate_repair_request(request, active_state)

        detected_affected = detect_affected_activity_ids(active_state, request)
        explicit_affected = set(request.affected_activity_ids)
        resolved_affected = detected_affected | explicit_affected

        if not resolved_affected:
            return self._build_no_changes_needed_proposal(
                active_state=active_state,
                reason=request.reason,
            )

        sorted_affected = sorted(resolved_affected)
        locked_ids = (
            set()
            if request.allow_move_others
            else {a.id for a in active_state.activities if a.id not in resolved_affected}
        )
        baseline_map = {a.activity_id: a for a in active_state.assignments}

        solver_result = self.solver_fn(
            active_state.model_copy(deep=True),
            operation=OperationType.REPAIR,
            locked_activity_ids=locked_ids,
            affected_activity_ids=resolved_affected,
            allow_move_others=request.allow_move_others,
            extra_unavailability=request,
            baseline_assignments=baseline_map,
            timeout_seconds=self.solver_timeout_seconds,
        )

        if solver_result.status == SolverOutcomeStatus.NO_CHANGES_NEEDED:
            return self._build_no_changes_needed_proposal(
                active_state=active_state,
                reason=request.reason,
                solver_message=solver_result.message,
                solve_time_ms=solver_result.solve_time_ms,
            )

        if solver_result.status not in (
            SolverOutcomeStatus.OPTIMAL,
            SolverOutcomeStatus.FEASIBLE,
        ):
            reason = solver_result.message or (
                f"Solver ended with status {solver_result.status.value}."
            )
            if (
                solver_result.status == SolverOutcomeStatus.INFEASIBLE
                and not request.allow_move_others
            ):
                reason = (
                    f"{reason} (allow_move_others=False prevented relocating unaffected activities.)"
                )
            return self._build_rejected_unapprovable_proposal(
                active_state=active_state,
                operation=OperationType.REPAIR,
                summary=f"Cannot repair schedule for '{request.reason}': {reason}",
                solver_status=solver_result.status.value,
                solver_message=solver_result.message,
                solve_time_ms=solver_result.solve_time_ms,
                errors=[reason],
                affected_activity_ids=sorted_affected,
            )

        candidate_state = active_state.model_copy(
            deep=True,
            update={"assignments": solver_result.assignments},
        )
        validation = self.validator_fn(
            baseline_state=active_state,
            candidate_state=candidate_state,
            operation=OperationType.REPAIR,
            allow_move_others=request.allow_move_others,
            affected_activity_ids=resolved_affected,
            extra_unavailability=request,
        )
        diff_report = compute_schedule_diff(
            active_state,
            candidate_state,
            affected_activity_ids=resolved_affected,
        )

        combined_errors = list(validation.errors)
        if not request.allow_move_others and diff_report.moved_unaffected_count > 0:
            combined_errors.append(
                f"REPAIR policy violation: {diff_report.moved_unaffected_count} unaffected "
                "activity(s) moved without allow_move_others=True."
            )

        if not validation.passed or combined_errors:
            return self._build_rejected_unapprovable_proposal(
                active_state=active_state,
                operation=OperationType.REPAIR,
                summary=(
                    f"Proposed repair for '{request.reason}' failed independent validation: "
                    + "; ".join(combined_errors)
                ),
                solver_status=solver_result.status.value,
                solver_message=solver_result.message,
                solve_time_ms=solver_result.solve_time_ms,
                errors=combined_errors,
                affected_activity_ids=sorted_affected,
            )

        repair_context = RepairProposalContext(
            reason=request.reason,
            unavailable_people=list(request.unavailable_people),
            unavailable_resources=list(request.unavailable_resources),
            unavailable_groups=list(request.unavailable_groups),
            explicit_affected_activity_ids=list(request.affected_activity_ids),
            resolved_affected_activity_ids=sorted_affected,
            allow_move_others=request.allow_move_others,
        )
        summary = (
            f"Repair for '{request.reason}': {len(resolved_affected)} affected, "
            f"{len(diff_report.moved_affected_activity_ids)} affected moved, "
            f"{diff_report.moved_unaffected_count} unaffected moved."
        )

        proposal = ScheduleProposal(
            base_revision=active_state.revision_number,
            operation=OperationType.REPAIR,
            summary=summary,
            proposed_state=candidate_state,
            diffs=diff_report.items,
            moved_activity_ids=diff_report.moved_activity_ids,
            affected_activity_ids=sorted_affected,
            repair_context=repair_context,
            solver_status=solver_result.status.value,
            solver_message=solver_result.message,
            solve_time_ms=solver_result.solve_time_ms,
            validation_passed=True,
            validation_errors=[],
            validated_state_hash=compute_schedule_state_fingerprint(candidate_state),
            validated_context_hash=compute_repair_context_fingerprint(repair_context),
            status=ProposalStatus.PENDING,
        )
        return self.repository.save_proposal(proposal)

    def _eligible_substitutes(
        self,
        state: ScheduleState,
        activity: Activity,
        *,
        unavailable_person_ids: set[str],
        blocked_person_slots: dict[str, set[tuple[DayOfWeek, int]]],
        planned_extra_load: dict[str, int] | None = None,
    ) -> list[str]:
        """Return instructors explicitly authorized to lead `activity` and free to do it.

        Eligibility comes from exactly one place: the `instructor_ids` pool of the
        activity's own subject requirement, which an administrator filled in. An activity
        with no subject requirement has no authorized substitutes, and this returns an
        empty list rather than guessing from role or availability.
        """
        if activity.subject_requirement_id is None:
            return []
        requirement = next(
            (
                req
                for req in state.subject_requirements
                if req.id == activity.subject_requirement_id
            ),
            None,
        )
        if requirement is None:
            return []

        assignment = next(
            (a for a in state.assignments if a.activity_id == activity.id), None
        )
        if assignment is None:
            return []
        occupied_slots = {
            (assignment.day, slot)
            for slot in range(assignment.start_slot, assignment.end_slot)
        }

        people_by_id = {person.id: person for person in state.people}
        busy: dict[str, set[tuple[DayOfWeek, int]]] = {}
        for other in state.activities:
            if other.id == activity.id:
                continue
            other_assignment = next(
                (a for a in state.assignments if a.activity_id == other.id), None
            )
            if other_assignment is None:
                continue
            other_slots = {
                (other_assignment.day, slot)
                for slot in range(other_assignment.start_slot, other_assignment.end_slot)
            }
            for instructor_id in activity_instructor_ids(other):
                busy.setdefault(instructor_id, set()).update(other_slots)

        load = weekly_teaching_load(state.activities)
        eligible: list[str] = []
        for candidate_id in requirement.instructor_ids:
            if candidate_id == activity.person_id:
                continue
            if candidate_id in unavailable_person_ids:
                continue
            if candidate_id in activity.co_person_ids:
                continue
            person = people_by_id.get(candidate_id)
            if person is None:
                continue
            available = expand_windows(person.availability) - blocked_person_slots.get(
                candidate_id, set()
            )
            if not occupied_slots.issubset(available):
                continue
            if occupied_slots & busy.get(candidate_id, set()):
                continue
            projected = (
                load.get(candidate_id, 0)
                + (planned_extra_load or {}).get(candidate_id, 0)
                + activity.duration_slots
            )
            if person.max_weekly_slots is not None and projected > person.max_weekly_slots:
                continue
            eligible.append(candidate_id)
        # Prefer replacements whose workload can actually be confirmed; otherwise keep
        # the administrator's listed order.
        return sorted(
            eligible, key=lambda pid: people_by_id[pid].max_weekly_slots is None
        )

    def _propose_substitution_recovery(
        self,
        request: RepairScheduleRequest,
        active_state: ScheduleState,
        resolved_affected: set[str],
    ) -> tuple[ScheduleProposal | None, str]:
        """Propose swapping in authorized substitutes for absent lead instructors.

        Only a lead instructor who is reported unavailable during a class is ever
        replaced. A room closure, equipment failure, or co-instructor absence never
        causes a teacher swap. Returns `(proposal, "")`, or `(None, reason)` when the
        strategy does not apply or does not solve. A returned proposal has been solved
        by OR-Tools and has passed independent validation.
        """
        blocked_people, blocked_resources, blocked_groups = parse_extra_unavailability(
            request
        )
        unavailable_person_ids = {
            entry.entity_id for entry in request.unavailable_people
        }

        substitutions: list[InstructorSubstitution] = []
        planned_extra_load: dict[str, int] = {}
        activities_by_id = {a.id: a for a in active_state.activities}
        assignments_by_id = {a.activity_id: a for a in active_state.assignments}
        for activity_id in sorted(resolved_affected):
            activity = activities_by_id.get(activity_id)
            assignment = assignments_by_id.get(activity_id)
            if activity is None or assignment is None:
                continue
            absent_slots = blocked_people.get(activity.person_id, set())
            if not any(
                (assignment.day, slot) in absent_slots
                for slot in range(assignment.start_slot, assignment.end_slot)
            ):
                continue
            eligible = self._eligible_substitutes(
                active_state,
                activity,
                unavailable_person_ids=unavailable_person_ids,
                blocked_person_slots=blocked_people,
                planned_extra_load=planned_extra_load,
            )
            if not eligible:
                return None, (
                    "no authorized, simultaneously free replacement instructor within "
                    f"their weekly workload limit exists for '{activity.title}'."
                )
            assert activity.subject_requirement_id is not None
            planned_extra_load[eligible[0]] = (
                planned_extra_load.get(eligible[0], 0) + activity.duration_slots
            )
            substitutions.append(
                InstructorSubstitution(
                    activity_id=activity.id,
                    from_person_id=activity.person_id,
                    to_person_id=eligible[0],
                    subject_requirement_id=activity.subject_requirement_id,
                )
            )

        if not substitutions:
            return None, (
                "does not apply: no affected class has an absent lead instructor."
            )

        substitution_by_activity = {s.activity_id: s for s in substitutions}
        substituted_activities = [
            (
                activity.model_copy(
                    update={"person_id": substitution_by_activity[activity.id].to_person_id}
                )
                if activity.id in substitution_by_activity
                else activity.model_copy(deep=True)
            )
            for activity in active_state.activities
        ]
        working_state = active_state.model_copy(
            deep=True, update={"activities": substituted_activities}
        )

        baseline_map = {a.activity_id: a for a in active_state.assignments}
        locked_ids = {
            a.id for a in active_state.activities if a.id not in resolved_affected
        }
        solver_result = self.solver_fn(
            working_state.model_copy(deep=True),
            operation=OperationType.REPAIR,
            locked_activity_ids=locked_ids,
            affected_activity_ids=resolved_affected,
            allow_move_others=False,
            extra_unavailability=request,
            baseline_assignments=baseline_map,
            timeout_seconds=self.solver_timeout_seconds,
        )
        if solver_result.status not in (
            SolverOutcomeStatus.OPTIMAL,
            SolverOutcomeStatus.FEASIBLE,
        ):
            return None, (
                solver_result.message
                or f"solver ended with status {solver_result.status.value}."
            )

        candidate_state = working_state.model_copy(
            deep=True, update={"assignments": solver_result.assignments}
        )
        validation = self.validator_fn(
            baseline_state=active_state,
            candidate_state=candidate_state,
            operation=OperationType.REPAIR,
            allow_move_others=False,
            affected_activity_ids=resolved_affected,
            extra_unavailability=request,
            authorized_substitutions=substitutions,
        )
        if not validation.passed or validation.errors:
            return None, "; ".join(validation.errors) or "failed independent validation."

        diff_report = compute_schedule_diff(
            active_state, candidate_state, affected_activity_ids=resolved_affected
        )
        if diff_report.moved_unaffected_count > 0:
            return None, "would have moved unaffected classes."

        people_by_id = {person.id: person for person in active_state.people}
        swap_text = ", ".join(
            f"{people_by_id[s.from_person_id].name} -> {people_by_id[s.to_person_id].name}"
            f" for '{activities_by_id[s.activity_id].title}'"
            for s in substitutions
            if s.from_person_id in people_by_id and s.to_person_id in people_by_id
        )
        repair_context = RepairProposalContext(
            reason=request.reason,
            unavailable_people=list(request.unavailable_people),
            unavailable_resources=list(request.unavailable_resources),
            unavailable_groups=list(request.unavailable_groups),
            explicit_affected_activity_ids=list(request.affected_activity_ids),
            resolved_affected_activity_ids=sorted(resolved_affected),
            allow_move_others=False,
            authorized_substitutions=substitutions,
            strategy="SUBSTITUTE_INSTRUCTOR",
        )
        summary = (
            f"Recovery for '{request.reason}' by authorized substitute instructor: "
            f"{swap_text}. {len(diff_report.moved_affected_activity_ids)} class(es) "
            f"moved in time, 0 unaffected class(es) touched."
        )
        proposal = ScheduleProposal(
            base_revision=active_state.revision_number,
            operation=OperationType.REPAIR,
            summary=summary,
            proposed_state=candidate_state,
            diffs=diff_report.items,
            moved_activity_ids=diff_report.moved_activity_ids,
            affected_activity_ids=sorted(resolved_affected),
            repair_context=repair_context,
            solver_status=solver_result.status.value,
            solver_message=solver_result.message,
            solve_time_ms=solver_result.solve_time_ms,
            validation_passed=True,
            validation_errors=[],
            validated_state_hash=compute_schedule_state_fingerprint(candidate_state),
            validated_context_hash=compute_repair_context_fingerprint(repair_context),
            status=ProposalStatus.PENDING,
        )
        return self.repository.save_proposal(proposal), ""

    def propose_recovery_alternatives(
        self,
        request: RepairScheduleRequest,
        max_alternatives: int = 3,
    ) -> RecoveryPlan:
        """Produce up to `max_alternatives` genuinely solved, validated recovery options.

        Strategies are tried in order of least disruption:

        1. SUBSTITUTE_INSTRUCTOR - every affected class keeps its slot and gets an
           authorized substitute from its subject requirement's instructor pool.
        2. RESCHEDULE_AFFECTED - the affected classes move in time; nothing else moves.
        3. RESCHEDULE_WITH_DISPLACEMENT - other classes may move too. Offered ONLY when
           the request itself set allow_move_others; this method never grants that
           permission to itself.

        No hard constraint is ever relaxed to produce an alternative: each option is an
        independent OR-Tools solve of the same unmodified constraint set, and an option
        that does not solve AND pass independent validation is not returned at all. The
        alternatives are saved as PENDING proposals against the current revision, so
        approving one automatically makes the others stale.
        """
        if not isinstance(request, RepairScheduleRequest):
            raise ScheduleValidationError(
                ["Recovery planning requires a valid RepairScheduleRequest object."]
            )

        active_state = self.repository.get_active_schedule()
        self._validate_repair_request(request, active_state)

        resolved_affected = detect_affected_activity_ids(active_state, request) | set(
            request.affected_activity_ids
        )
        if not resolved_affected:
            return RecoveryPlan(
                reason=request.reason,
                base_revision=active_state.revision_number,
                affected_activity_ids=[],
                alternatives=[],
                rejected_strategies=[],
                summary=(
                    f"No class is affected by '{request.reason}', so no recovery is "
                    "needed."
                ),
            )

        alternatives: list[ScheduleProposal] = []
        rejected: list[str] = []

        substitution, substitution_reason = self._propose_substitution_recovery(
            request, active_state, resolved_affected
        )
        if substitution is not None:
            alternatives.append(substitution)
        else:
            rejected.append(f"SUBSTITUTE_INSTRUCTOR: {substitution_reason}")

        if len(alternatives) < max_alternatives:
            reschedule = self.propose_repair(
                request.model_copy(update={"allow_move_others": False})
            )
            if reschedule.validation_passed and reschedule.status == ProposalStatus.PENDING:
                alternatives.append(reschedule)
            else:
                rejected.append(
                    "RESCHEDULE_AFFECTED: "
                    + (
                        "; ".join(reschedule.validation_errors)
                        or reschedule.solver_message
                        or "no valid placement found without moving other classes."
                    )
                )

        if request.allow_move_others and len(alternatives) < max_alternatives:
            displaced = self.propose_repair(
                request.model_copy(update={"allow_move_others": True})
            )
            if displaced.validation_passed and displaced.status == ProposalStatus.PENDING:
                alternatives.append(displaced)
            else:
                rejected.append(
                    "RESCHEDULE_WITH_DISPLACEMENT: "
                    + (
                        "; ".join(displaced.validation_errors)
                        or displaced.solver_message
                        or "no valid placement found even when other classes may move."
                    )
                )
        elif not request.allow_move_others:
            rejected.append(
                "RESCHEDULE_WITH_DISPLACEMENT: not attempted because the request did not "
                "authorize moving unaffected classes (allow_move_others=False)."
            )

        alternatives = alternatives[:max_alternatives]
        if alternatives:
            summary = (
                f"{len(alternatives)} solved and independently validated recovery "
                f"option(s) for '{request.reason}' affecting "
                f"{len(resolved_affected)} class(es)."
            )
        else:
            summary = (
                f"No valid recovery exists for '{request.reason}' affecting "
                f"{len(resolved_affected)} class(es) without relaxing a hard constraint. "
                "ZeroClash will not present an unsolved or unvalidated timetable."
            )

        return RecoveryPlan(
            reason=request.reason,
            base_revision=active_state.revision_number,
            affected_activity_ids=sorted(resolved_affected),
            alternatives=alternatives,
            rejected_strategies=rejected,
            summary=summary,
        )

    def _report_missing_generation_inputs(
        self,
        active_state: ScheduleState,
        scoped_activities: list[Activity],
    ) -> None:
        """Raise a clarification error when mandatory generation input data is absent.

        Complete generation never invents academic requirements. If the configured
        department data lacks something the solver genuinely needs (faculty or section
        availability, or any room that can physically host an activity), say exactly
        what is missing instead of returning an opaque INFEASIBLE result.
        """
        people_by_id = {p.id: p for p in active_state.people}
        groups_by_id = {g.id: g for g in active_state.groups}
        missing: list[str] = []

        for activity in scoped_activities:
            group = groups_by_id.get(activity.group_id)
            for instructor_id in activity_instructor_ids(activity):
                person = people_by_id.get(instructor_id)
                if person is not None and not person.availability:
                    msg = (
                        f"Faculty member '{person.name}' ({person.id}) has no availability windows "
                        f"configured, which is required to schedule '{activity.title}'."
                    )
                    if msg not in missing:
                        missing.append(msg)
            if group is not None and not group.availability:
                msg = (
                    f"Student section '{group.name}' ({group.id}) has no availability windows "
                    f"configured, which is required to schedule '{activity.title}'."
                )
                if msg not in missing:
                    missing.append(msg)
            if group is not None and not any(
                is_primary_resource_compatible(
                    res, activity.required_resource_type, group.size
                )
                for res in active_state.resources
            ):
                missing.append(
                    f"No room of type '{activity.required_resource_type.value}' with capacity "
                    f">= {group.size} exists for '{activity.title}' ({activity.id}, section "
                    f"'{group.name}')."
                )
            for add_type in activity.additional_resource_types:
                if not any(
                    is_additional_resource_compatible(res, (add_type,))
                    for res in active_state.resources
                ):
                    missing.append(
                        f"No '{add_type.value}' resource exists for required activity "
                        f"'{activity.title}' ({activity.id})."
                    )

        if missing:
            raise ScheduleValidationError(
                [
                    "Complete timetable generation cannot proceed because mandatory academic "
                    "or resource data is missing. Please provide the following before "
                    "generating: " + " ".join(missing)
                ]
            )

    def _resolve_generation_scope(
        self,
        request: GenerateTimetableRequest,
        active_state: ScheduleState,
    ) -> tuple[list[Activity], list[str], list[str]]:
        """Resolve the complete required activity set, the in-scope IDs, and locked IDs.

        Returns `(scoped_activities, scoped_ids, locked_ids)` where `locked_ids` are
        out-of-scope activities pinned to their already-committed placement.
        """
        if not active_state.activities:
            raise ScheduleValidationError(
                [
                    "The academic catalog contains no activities, so there is nothing to "
                    "generate. Add the required courses, labs, and seminars to the department "
                    "data first."
                ]
            )

        groups_by_id = {g.id: g for g in active_state.groups}
        for group_id in request.group_ids:
            if group_id not in groups_by_id:
                raise EntityNotFoundError("group", group_id)

        activities_by_id = {a.id: a for a in active_state.activities}
        for req in request.activity_requirements:
            if req.activity_id not in activities_by_id:
                raise EntityNotFoundError("activity", req.activity_id)

        if request.group_ids:
            selected_groups = set(request.group_ids)
            scoped_activities = [
                a for a in active_state.activities if a.group_id in selected_groups
            ]
            if not scoped_activities:
                raise ScheduleValidationError(
                    [
                        "No required activities exist for the requested student section(s) "
                        f"{sorted(selected_groups)}; nothing to generate."
                    ]
                )
        else:
            scoped_activities = list(active_state.activities)

        scoped_ids = [a.id for a in scoped_activities]
        scoped_id_set = set(scoped_ids)
        assigned_ids = {a.activity_id for a in active_state.assignments}

        for req in request.activity_requirements:
            if req.activity_id not in scoped_id_set:
                raise ScheduleValidationError(
                    [
                        f"Explicit day/time requirement targets activity '{req.activity_id}', "
                        "which is outside the requested generation scope. Include its student "
                        "section in group_ids, or drop the requirement."
                    ]
                )

        out_of_scope_unscheduled = sorted(
            a.id
            for a in active_state.activities
            if a.id not in scoped_id_set and a.id not in assigned_ids
        )
        if out_of_scope_unscheduled:
            raise ScheduleValidationError(
                [
                    "Required activity(s) "
                    f"{out_of_scope_unscheduled} are still unscheduled but fall outside the "
                    "requested generation scope, so generating now would silently leave them "
                    "out. Generate for all sections, or include their section(s) in group_ids."
                ]
            )

        in_scope_already_scheduled = sorted(scoped_id_set & assigned_ids)
        if in_scope_already_scheduled and not request.replace_existing:
            raise ScheduleValidationError(
                [
                    f"{len(in_scope_already_scheduled)} activity(s) in the requested scope "
                    f"already have a committed timetable placement ({in_scope_already_scheduled}). "
                    "Complete generation will not overwrite an existing valid timetable. Confirm "
                    "regeneration explicitly with replace_existing=True, or use propose_add / "
                    "propose_update / propose_repair for incremental changes."
                ]
            )

        locked_ids = sorted(
            a.id
            for a in active_state.activities
            if a.id not in scoped_id_set and a.id in assigned_ids
        )
        return scoped_activities, scoped_ids, locked_ids

    def generate_full_timetable(
        self,
        request: GenerateTimetableRequest,
    ) -> ScheduleProposal:
        """Generate ONE complete validated timetable for the entire required activity set.

        All required activities are solved together in a single OR-Tools CP-SAT
        optimization, then the whole resulting schedule is independently validated
        before a single atomic revision can be committed. An existing valid timetable is
        never overwritten unless `replace_existing=True`.
        """
        if not isinstance(request, GenerateTimetableRequest):
            raise ScheduleValidationError(
                ["Complete generation requires a valid GenerateTimetableRequest object."]
            )

        active_state = self.repository.get_active_schedule()
        scoped_activities, scoped_ids, locked_ids = self._resolve_generation_scope(
            request, active_state
        )

        for activity in active_state.activities:
            self._validate_activity_references(activity, active_state)
        self._report_missing_generation_inputs(active_state, scoped_activities)

        required_days_by_activity = {
            req.activity_id: set(req.required_days)
            for req in request.activity_requirements
            if req.required_days
        }
        required_start_slots_by_activity = {
            req.activity_id: set(req.required_start_slots)
            for req in request.activity_requirements
            if req.required_start_slots
        }

        baseline_map = {a.activity_id: a for a in active_state.assignments}
        required_activity_ids = sorted(a.id for a in active_state.activities)
        scope_label = (
            f"section(s) {sorted(request.group_ids)}"
            if request.group_ids
            else "all configured sections"
        )

        solver_result = self.solver_fn(
            active_state.model_copy(deep=True),
            operation=OperationType.GENERATE,
            locked_activity_ids=set(locked_ids),
            allow_move_others=False,
            baseline_assignments=baseline_map,
            timeout_seconds=self.generation_timeout_seconds,
            required_days_by_activity=required_days_by_activity,
            required_start_slots_by_activity=required_start_slots_by_activity,
        )

        if solver_result.status not in (
            SolverOutcomeStatus.OPTIMAL,
            SolverOutcomeStatus.FEASIBLE,
        ):
            reason = solver_result.message or (
                f"Solver ended with status {solver_result.status.value}."
            )
            if solver_result.status == SolverOutcomeStatus.INFEASIBLE and locked_ids:
                reason = (
                    f"{reason} (Out-of-scope activities {locked_ids} were pinned to their "
                    "committed placements; widening the generation scope may help.)"
                )
            return self._build_rejected_unapprovable_proposal(
                active_state=active_state,
                operation=OperationType.GENERATE,
                summary=(
                    f"Cannot generate a complete timetable for {scope_label} "
                    f"({len(scoped_ids)} required activity(s)): {reason}"
                ),
                solver_status=solver_result.status.value,
                solver_message=solver_result.message,
                solve_time_ms=solver_result.solve_time_ms,
                errors=[reason],
            )

        candidate_state = active_state.model_copy(
            deep=True,
            update={"assignments": solver_result.assignments},
        )

        validation = self.validator_fn(
            baseline_state=active_state,
            candidate_state=candidate_state,
            operation=OperationType.GENERATE,
            allow_move_others=False,
            locked_activity_ids=set(locked_ids),
            required_days_by_activity=required_days_by_activity,
            required_start_slots_by_activity=required_start_slots_by_activity,
        )
        diff_report = compute_schedule_diff(active_state, candidate_state)

        combined_errors = list(validation.errors)
        scheduled_ids = {a.activity_id for a in candidate_state.assignments}
        required_activity_ids_set = set(required_activity_ids)
        unscheduled = sorted(required_activity_ids_set - scheduled_ids)
        if unscheduled:
            combined_errors.append(
                "GENERATE policy violation: required activity(s) left unscheduled: "
                f"{unscheduled}."
            )
        orphan_assignments = sorted(scheduled_ids - required_activity_ids_set)
        if orphan_assignments:
            combined_errors.append(
                "GENERATE policy violation: assignment(s) produced for unknown activity(s): "
                f"{orphan_assignments}."
            )

        if not validation.passed or combined_errors:
            return self._build_rejected_unapprovable_proposal(
                active_state=active_state,
                operation=OperationType.GENERATE,
                summary=(
                    f"Proposed complete timetable for {scope_label} failed independent "
                    "validation: " + "; ".join(combined_errors)
                ),
                solver_status=solver_result.status.value,
                solver_message=solver_result.message,
                solve_time_ms=solver_result.solve_time_ms,
                errors=combined_errors,
            )

        generation_context = GenerationProposalContext(
            reason=request.reason,
            group_ids=list(request.group_ids),
            replace_existing=request.replace_existing,
            required_activity_ids=required_activity_ids,
            scoped_activity_ids=sorted(scoped_ids),
            locked_activity_ids=list(locked_ids),
            activity_requirements=list(request.activity_requirements),
        )

        mode_label = "Regenerated" if request.replace_existing else "Generated"
        summary = (
            f"{mode_label} complete timetable for {scope_label}: "
            f"{len(scoped_ids)} required activity(s) scheduled exactly once "
            f"({len(locked_ids)} out-of-scope activity(s) preserved unchanged); "
            f"solver={solver_result.status.value}."
        )

        proposal = ScheduleProposal(
            base_revision=active_state.revision_number,
            operation=OperationType.GENERATE,
            summary=summary,
            proposed_state=candidate_state,
            diffs=diff_report.items,
            moved_activity_ids=diff_report.moved_activity_ids,
            generation_context=generation_context,
            solver_status=solver_result.status.value,
            solver_message=solver_result.message,
            solve_time_ms=solver_result.solve_time_ms,
            validation_passed=True,
            validation_errors=[],
            validated_state_hash=compute_schedule_state_fingerprint(candidate_state),
            validated_context_hash=compute_generation_context_fingerprint(generation_context),
            status=ProposalStatus.PENDING,
        )
        return self.repository.save_proposal(proposal)

    def describe_teacher_changes(
        self,
        baseline_state: ScheduleState,
        proposal: ScheduleProposal,
    ) -> list[TeacherChange]:
        """List every teacher change to an EXISTING class and whether it may be automatic.

        A change may be committed without a human only when all of these hold: the class
        has a subject requirement that explicitly permits automatic substitution, the
        replacement is on that subject's approved list, and the replacement has a
        recorded weekly limit that the new load stays within. Availability and clashes
        are enforced separately by the independent validator. Anything missing or
        unclear yields a reason, and any reason means an administrator must approve.
        """
        baseline = {a.id: a for a in baseline_state.activities}
        requirements = {r.id: r for r in baseline_state.subject_requirements}
        people = {p.id: p for p in baseline_state.people} | {
            p.id: p for p in proposal.proposed_state.people
        }
        load = weekly_teaching_load(proposal.proposed_state.activities)

        def name_of(person_id: str | None) -> str | None:
            if person_id is None:
                return None
            return people[person_id].name if person_id in people else person_id

        context = proposal.repair_context
        disruption = context.reason if context else proposal.summary
        if context and context.unavailable_people:
            # The caller's reason may be missing or generic, so Python always records
            # who was reported unavailable and exactly when.
            absences = "; ".join(
                f"{name_of(entry.entity_id)} unavailable "
                + ", ".join(
                    f"{w.day.value} {slot_to_clock(w.start_slot)}-{slot_to_clock(w.end_slot)}"
                    for w in entry.windows
                )
                for entry in context.unavailable_people
            )
            disruption = f"{disruption} ({absences})"

        changed: list[tuple[Activity, Activity]] = [
            (baseline[a.id], a)
            for a in proposal.proposed_state.activities
            if a.id in baseline
            and set(activity_instructor_ids(a))
            != set(activity_instructor_ids(baseline[a.id]))
        ]
        affected = sorted(
            set(proposal.affected_activity_ids) | {after.id for _, after in changed}
        )

        changes: list[TeacherChange] = []
        for before, after in changed:
            old_ids = set(activity_instructor_ids(before))
            new_ids = set(activity_instructor_ids(after))
            added = sorted(new_ids - old_ids)
            removed = sorted(old_ids - new_ids)
            replacement = added[0] if added else None
            reasons: list[str] = []

            requirement = requirements.get(before.subject_requirement_id or "")
            is_lead_swap = (
                len(added) == 1
                and removed == [before.person_id]
                and after.person_id == replacement
            )
            if not is_lead_swap:
                reasons.append(
                    "Only a one-for-one lead substitution can be automatic; this changes "
                    "the teaching team in another way."
                )
            if requirement is None:
                reasons.append(
                    "This class has no subject requirement, so no substitution "
                    "authorization is recorded."
                )
            else:
                if not requirement.allow_automatic_substitution:
                    reasons.append(
                        f"'{requirement.subject}' does not grant automatic substitution."
                    )
                if replacement is not None and replacement not in requirement.instructor_ids:
                    reasons.append(
                        f"{name_of(replacement)} is not an approved teacher of "
                        f"'{requirement.subject}'."
                    )
            if replacement is not None:
                person = people.get(replacement)
                if person is None or not person.availability:
                    reasons.append(f"No confirmed availability for {name_of(replacement)}.")
                if person is None or person.max_weekly_slots is None:
                    reasons.append(
                        f"No weekly workload limit is recorded for {name_of(replacement)}, "
                        "so workload cannot be confirmed."
                    )
                elif load.get(replacement, 0) > person.max_weekly_slots:
                    reasons.append(
                        f"This would exceed the weekly workload limit of {person.name}."
                    )

            from_id = removed[0] if removed else None
            changes.append(
                TeacherChange(
                    reason=disruption,
                    activity_id=after.id,
                    activity_title=after.title,
                    from_person_id=from_id,
                    from_person_name=name_of(from_id),
                    to_person_id=replacement,
                    to_person_name=name_of(replacement),
                    affected_activity_ids=affected,
                    approval_reasons=reasons,
                )
            )
        return changes

    def set_automatic_substitution(
        self, permitted_requirement_ids: list[str], actor: str = "human"
    ) -> ScheduleState:
        """Grant or revoke automatic substitution. This is an administrator action only."""
        if actor == AUTONOMOUS_ACTOR:
            raise ScheduleValidationError(
                ["The agent cannot grant itself automatic substitution permission."]
            )
        state = self.repository.get_active_schedule()
        known = {r.id for r in state.subject_requirements}
        unknown = sorted(set(permitted_requirement_ids) - known)
        if unknown:
            raise EntityNotFoundError("subject requirement", unknown[0])
        return self.repository.set_automatic_substitution(
            set(permitted_requirement_ids), actor=actor
        )

    def approve_proposal(
        self,
        proposal_id: str,
        actor: str = "human",
    ) -> ScheduleState:
        """Commit an approved, validated pending proposal if active revision matches base_revision."""
        proposal = self.repository.get_proposal(proposal_id)
        active_state = self.repository.get_active_schedule()

        if proposal.status == ProposalStatus.STALE:
            raise StaleProposalError(
                proposal_id=proposal_id,
                expected_revision=proposal.base_revision,
                actual_revision=active_state.revision_number,
            )

        if proposal.status != ProposalStatus.PENDING:
            raise ScheduleValidationError(
                [
                    f"Proposal '{proposal_id}' cannot be approved from status "
                    f"'{proposal.status.value}'."
                ]
            )

        if not proposal.validation_passed or proposal.validation_errors:
            raise ScheduleValidationError(
                proposal.validation_errors
                or [f"Proposal '{proposal_id}' has not passed deterministic validation."]
            )

        if proposal.solver_status not in _APPROVABLE_SOLVER_STATUSES:
            raise ScheduleValidationError(
                [
                    f"Proposal '{proposal_id}' has non-feasible solver status "
                    f"'{proposal.solver_status}' and cannot be committed."
                ]
            )

        if proposal.base_revision != active_state.revision_number:
            # Delegate to repository so proposal is marked STALE before raising StaleProposalError.
            return self.repository.commit_proposal(proposal_id, actor=actor)

        self._verify_stored_proposal_before_commit(proposal, active_state)

        # Defense in depth: whatever called us, an autonomous commit may not change a
        # teacher without recorded authorization. The proposal stays PENDING.
        if actor == AUTONOMOUS_ACTOR:
            blocked = [
                reason
                for change in self.describe_teacher_changes(active_state, proposal)
                for reason in change.approval_reasons
            ]
            if blocked:
                raise ScheduleValidationError(
                    ["Administrator approval is required for this teacher change.", *blocked]
                )

        return self.repository.commit_proposal(proposal_id, actor=actor)

    def _verify_stored_proposal_before_commit(
        self,
        proposal: ScheduleProposal,
        active_state: ScheduleState,
    ) -> None:
        """Re-verify stored proposal integrity and constraints immediately prior to commit."""
        expected_hash = compute_schedule_state_fingerprint(proposal.proposed_state)
        if (
            not proposal.validated_state_hash
            or not proposal.validated_state_hash.strip()
        ):
            if proposal.operation in (
                OperationType.ADD,
                OperationType.UPDATE,
                OperationType.REPAIR,
                OperationType.GENERATE,
            ):
                raise ScheduleValidationError(
                    [
                        f"Proposal '{proposal.proposal_id}' lacks the required integrity fingerprint "
                        "and must be recreated before it can be approved."
                    ]
                )
        elif not verify_sha256_fingerprint(proposal.validated_state_hash, expected_hash):
            raise ScheduleValidationError(
                [
                    f"Proposal '{proposal.proposal_id}' failed integrity check: "
                    "stored proposed_state does not match the validated fingerprint."
                ]
            )

        if proposal.operation == OperationType.ADD:
            live_diff = compute_schedule_diff(active_state, proposal.proposed_state)
            if (
                live_diff.items != proposal.diffs
                or live_diff.moved_activity_ids != proposal.moved_activity_ids
            ):
                raise ScheduleValidationError(
                    ["Stored ADD proposal candidate state no longer matches its validated diff."]
                )
            live_validation = self.validator_fn(
                baseline_state=active_state,
                candidate_state=proposal.proposed_state,
                operation=OperationType.ADD,
                allow_move_others=False,
                catalog_additions=proposal.catalog_additions,
            )
            if not live_validation.passed or live_validation.errors:
                raise ScheduleValidationError(
                    live_validation.errors
                    or ["Stored ADD proposal failed independent re-validation prior to commit."]
                )
        elif proposal.operation == OperationType.UPDATE:
            # Identify the target by change_type rather than changed_fields: an UPDATE that only
            # sets required_days/required_start_slots (transient hard solve-time constraints, not
            # persisted Activity fields) legitimately produces an empty changed_fields list for
            # the target even though its placement moved. compute_schedule_diff always classifies
            # the explicit target_activity_id as "MODIFIED" regardless of changed_fields, and no
            # other activity can be "MODIFIED" in a validation-passing UPDATE proposal (unrelated
            # activity definition changes are already rejected before PENDING), so change_type
            # reliably and uniquely identifies the target here.
            target_candidates = [
                item.activity_id for item in proposal.diffs if item.change_type == "MODIFIED"
            ]
            if len(target_candidates) != 1:
                raise ScheduleValidationError(
                    ["Stored UPDATE proposal diff metadata is missing or ambiguous."]
                )
            target_id = target_candidates[0]
            allow_move_others = any(
                item.activity_id != target_id
                and (
                    item.day_time_changed
                    or item.primary_resource_changed
                    or item.additional_resources_changed
                )
                for item in proposal.diffs
            )
            live_diff = compute_schedule_diff(
                active_state,
                proposal.proposed_state,
                target_activity_id=target_id,
            )
            if (
                live_diff.items != proposal.diffs
                or live_diff.moved_activity_ids != proposal.moved_activity_ids
            ):
                raise ScheduleValidationError(
                    ["Stored UPDATE proposal candidate state no longer matches its validated diff."]
                )
            live_validation = self.validator_fn(
                baseline_state=active_state,
                candidate_state=proposal.proposed_state,
                operation=OperationType.UPDATE,
                allow_move_others=allow_move_others,
                target_activity_id=target_id,
            )
            if not live_validation.passed or live_validation.errors:
                raise ScheduleValidationError(
                    live_validation.errors
                    or ["Stored UPDATE proposal failed independent re-validation prior to commit."]
                )
        elif proposal.operation == OperationType.GENERATE:
            if proposal.generation_context is None:
                raise ScheduleValidationError(
                    [
                        f"GENERATE proposal '{proposal.proposal_id}' is missing stored "
                        "generation_context and must be recreated before approval."
                    ]
                )
            if (
                not proposal.validated_context_hash
                or not proposal.validated_context_hash.strip()
            ):
                raise ScheduleValidationError(
                    [
                        f"Proposal '{proposal.proposal_id}' lacks the required generation-context "
                        "integrity fingerprint and must be recreated before it can be approved."
                    ]
                )
            gen_ctx = proposal.generation_context
            expected_gen_hash = compute_generation_context_fingerprint(gen_ctx)
            if not verify_sha256_fingerprint(proposal.validated_context_hash, expected_gen_hash):
                raise ScheduleValidationError(
                    [
                        f"Proposal '{proposal.proposal_id}' failed generation-context integrity "
                        "check: stored generation_context does not match the validated "
                        "context fingerprint."
                    ]
                )

            live_required_ids = sorted(a.id for a in active_state.activities)
            if live_required_ids != sorted(gen_ctx.required_activity_ids):
                raise ScheduleValidationError(
                    [
                        "Stored GENERATE proposal no longer covers the live academic catalog: "
                        "the required activity set changed after the proposal was validated."
                    ]
                )

            live_assigned_ids = {a.activity_id for a in active_state.assignments}
            scoped_set = set(gen_ctx.scoped_activity_ids)
            if not gen_ctx.replace_existing and (scoped_set & live_assigned_ids):
                raise ScheduleValidationError(
                    [
                        "Stored GENERATE proposal was created as an initial generation "
                        "(replace_existing=False), but in-scope activity(s) "
                        f"{sorted(scoped_set & live_assigned_ids)} now already have committed "
                        "placements. Committing would overwrite an existing timetable."
                    ]
                )

            live_diff = compute_schedule_diff(active_state, proposal.proposed_state)
            if (
                live_diff.items != proposal.diffs
                or live_diff.moved_activity_ids != proposal.moved_activity_ids
            ):
                raise ScheduleValidationError(
                    [
                        "Stored GENERATE proposal candidate state no longer matches its "
                        "validated diff."
                    ]
                )

            live_validation = self.validator_fn(
                baseline_state=active_state,
                candidate_state=proposal.proposed_state,
                operation=OperationType.GENERATE,
                allow_move_others=False,
                locked_activity_ids=set(gen_ctx.locked_activity_ids),
                required_days_by_activity=gen_ctx.required_days_by_activity(),
                required_start_slots_by_activity=gen_ctx.required_start_slots_by_activity(),
            )
            if not live_validation.passed or live_validation.errors:
                raise ScheduleValidationError(
                    live_validation.errors
                    or [
                        "Stored GENERATE proposal failed independent re-validation prior to commit."
                    ]
                )
        elif proposal.operation == OperationType.REPAIR:
            if proposal.repair_context is None:
                raise ScheduleValidationError(
                    [
                        f"REPAIR proposal '{proposal.proposal_id}' is missing stored repair_context "
                        "and must be recreated before approval."
                    ]
                )
            if (
                not proposal.validated_context_hash
                or not proposal.validated_context_hash.strip()
            ):
                raise ScheduleValidationError(
                    [
                        f"Proposal '{proposal.proposal_id}' lacks the required repair-context "
                        "integrity fingerprint and must be recreated before it can be approved."
                    ]
                )
            expected_ctx_hash = compute_repair_context_fingerprint(proposal.repair_context)
            if not verify_sha256_fingerprint(proposal.validated_context_hash, expected_ctx_hash):
                raise ScheduleValidationError(
                    [
                        f"Proposal '{proposal.proposal_id}' failed repair-context integrity check: "
                        "stored repair_context does not match the validated context fingerprint."
                    ]
                )
            if sorted(proposal.affected_activity_ids) != sorted(
                proposal.repair_context.resolved_affected_activity_ids
            ):
                raise ScheduleValidationError(
                    [
                        f"Proposal '{proposal.proposal_id}' failed repair-context integrity check: "
                        "affected_activity_ids do not match repair_context."
                    ]
                )

            ctx = proposal.repair_context
            reconstructed_request = RepairScheduleRequest(
                reason=ctx.reason,
                unavailable_people=ctx.unavailable_people,
                unavailable_resources=ctx.unavailable_resources,
                unavailable_groups=ctx.unavailable_groups,
                affected_activity_ids=ctx.explicit_affected_activity_ids,
                allow_move_others=ctx.allow_move_others,
            )
            self._validate_repair_request(reconstructed_request, active_state)

            expected_affected = (
                detect_affected_activity_ids(active_state, reconstructed_request)
                | set(ctx.explicit_affected_activity_ids)
            )
            if sorted(expected_affected) != sorted(ctx.resolved_affected_activity_ids):
                raise ScheduleValidationError(
                    [
                        "Stored REPAIR affected_activity_ids no longer match reconstructed disruption impact."
                    ]
                )

            live_diff = compute_schedule_diff(
                active_state,
                proposal.proposed_state,
                affected_activity_ids=expected_affected,
            )
            if (
                live_diff.items != proposal.diffs
                or live_diff.moved_activity_ids != proposal.moved_activity_ids
            ):
                raise ScheduleValidationError(
                    ["Stored REPAIR proposal candidate state no longer matches its validated diff."]
                )

            live_validation = self.validator_fn(
                baseline_state=active_state,
                candidate_state=proposal.proposed_state,
                operation=OperationType.REPAIR,
                allow_move_others=ctx.allow_move_others,
                affected_activity_ids=expected_affected,
                extra_unavailability=reconstructed_request,
                authorized_substitutions=list(ctx.authorized_substitutions),
            )
            if not live_validation.passed or live_validation.errors:
                raise ScheduleValidationError(
                    live_validation.errors
                    or ["Stored REPAIR proposal failed independent re-validation prior to commit."]
                )

    def reject_proposal(self, proposal_id: str) -> ScheduleProposal:
        """Reject a pending proposal without altering the active schedule or revision."""
        return self.repository.reject_proposal(proposal_id)
