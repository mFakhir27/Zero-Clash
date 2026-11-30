"""Independent deterministic schedule and policy validator.

This module intentionally has zero dependencies on OR-Tools, Gemini, Streamlit,
or Firestore so every proposed schedule can be verified independently.
"""

from collections.abc import Mapping
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, Field

from zeroclash.domain.disruption import (
    detect_affected_activity_ids,
    expand_windows,
    has_unavailability_entries,
    parse_extra_unavailability,
)
from zeroclash.domain.models import (
    SLOTS_PER_DAY,
    Activity,
    Assignment,
    CatalogAdditions,
    DayOfWeek,
    Group,
    InstitutionProfile,
    InstructorSubstitution,
    OperationType,
    Person,
    Resource,
    ScheduleState,
    SubjectRequirement,
    activity_instructor_ids,
    is_additional_resource_compatible,
    is_primary_resource_compatible,
    resolve_updated_preferences,
    workload_violations,
)
from zeroclash.domain.requests import (
    RepairScheduleRequest,
    UpdateActivityRequest,
)

CHECKED_CONSTRAINTS: tuple[str, ...] = (
    "activity_assignments_complete",
    "entity_references_exist",
    "slot_bounds_valid",
    "end_of_day_bound_le_20",
    "assignment_duration_matches_activity",
    "no_person_overlap",
    "instructor_weekly_workload_respected",
    "co_instructors_distinct_and_resolvable",
    "co_instructor_simultaneous_availability_respected",
    "no_group_overlap",
    "no_resource_overlap",
    "resource_capacity_sufficient",
    "resource_type_matches",
    "additional_resources_valid",
    "no_duplicate_resources_in_activity",
    "person_availability_respected",
    "visiting_faculty_availability_respected",
    "group_availability_respected",
    "resource_operating_hours_respected",
    "friday_jummah_break_respected",
    "institution_working_days_respected",
    "institution_operating_window_respected",
    "institution_break_windows_respected",
    "institution_profile_preserved",
    "institution_timezone_asia_karachi",
    "institution_timezone_matches_profile",
    "operation_preservation_policy",
    "existing_catalog_records_preserved",
    "candidate_catalog_additions_authorized",
    "no_unauthorized_resource_additions",
    "subject_requirements_preserved",
    "subject_requirement_references_valid",
    "repair_substitutions_limited_to_affected_activities",
    "repair_substitutions_require_absent_instructor",
    "repair_substitutions_authorized_by_subject_requirement",
    "explicit_required_day_slot_constraints_respected",
    "generation_activity_catalog_preserved",
    "generation_all_required_activities_scheduled_exactly_once",
    "generation_out_of_scope_activities_preserved",
)


WORKSPACE_CHECKED_CONSTRAINTS: tuple[str, ...] = (
    "institution_profile_internally_consistent",
    "institution_timezone_matches_profile",
    "workspace_has_no_assignments",
    "entity_references_exist",
    "subject_requirement_references_valid",
    "every_section_has_at_least_one_class",
    "every_activity_has_a_compatible_room",
    "person_availability_within_operating_windows",
    "group_availability_within_operating_windows",
    "weekly_slot_demand_is_satisfiable",
)


class ValidationResult(BaseModel):
    """Structured outcome returned by the independent deterministic validator."""

    passed: bool
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    checked_constraints: list[str] = Field(default_factory=list)


def _activity_core_signature(
    activity: Activity,
) -> tuple[str, str, tuple[str, ...], str, int, str, tuple[str, ...], str | None]:
    """Return comparable core definition tuple for activity preservation checks.

    Co-instructors are part of an activity's core definition, so silently adding or
    removing one is a definition change that preservation checks must detect.
    """
    return (
        activity.title,
        activity.person_id,
        tuple(activity.co_person_ids),
        activity.group_id,
        activity.duration_slots,
        activity.required_resource_type.value,
        tuple(rt.value for rt in activity.additional_resource_types),
        activity.subject_requirement_id,
    )


def _canonical_entity_map(
    entities: list[Person] | list[Group] | list[Resource],
) -> dict[str, dict[str, Any]]:
    """Return {entity_id: canonical JSON dump} for byte-exact comparison.

    Deliberately an ID-keyed mapping of serialized dicts rather than a set of model
    instances: Pydantic models are not hashable, and comparing canonical dumps detects
    a field-level edit to an existing record that identity comparison would miss.
    """
    return {entity.id: entity.model_dump(mode="json") for entity in entities}


def _canonical_requirement_map(
    requirements: list[SubjectRequirement],
) -> dict[str, dict[str, Any]]:
    """Return {requirement_id: canonical JSON dump} for byte-exact comparison."""
    return {req.id: req.model_dump(mode="json") for req in requirements}


def _check_institution_configuration_preserved(
    baseline_state: ScheduleState,
    candidate_state: ScheduleState,
    operation: OperationType,
    errors: list[str],
) -> None:
    """Verify a scheduling proposal leaves the institution's configuration untouched.

    `institution_profile_preserved` - a proposal may place activities; it may never
    change the institution's working week, operating window, break windows, timezone,
    type, or name. Allowing that would let a proposal quietly delete the constraint it
    was about to violate.

    `subject_requirements_preserved` - the weekly teaching requirements are academic
    policy, not a scheduling decision, so a proposal may not add, remove, or edit one.
    """
    baseline_profile = baseline_state.profile.model_dump(mode="json")
    candidate_profile = candidate_state.profile.model_dump(mode="json")
    if baseline_profile != candidate_profile:
        changed = sorted(
            key
            for key in set(baseline_profile) | set(candidate_profile)
            if baseline_profile.get(key) != candidate_profile.get(key)
        )
        errors.append(
            f"{operation.value} modified the institution profile field(s) {changed}; a "
            "scheduling proposal may never change the institution's own configuration."
        )

    base_reqs = _canonical_requirement_map(baseline_state.subject_requirements)
    cand_reqs = _canonical_requirement_map(candidate_state.subject_requirements)
    removed = sorted(set(base_reqs) - set(cand_reqs))
    if removed:
        errors.append(
            f"{operation.value} removed subject requirement(s) {removed}; a scheduling "
            "proposal may never delete academic teaching requirements."
        )
    added = sorted(set(cand_reqs) - set(base_reqs))
    if added:
        errors.append(
            f"{operation.value} introduced subject requirement(s) {added}; a scheduling "
            "proposal may never create academic teaching requirements."
        )
    modified = sorted(
        req_id
        for req_id in (set(base_reqs) & set(cand_reqs))
        if base_reqs[req_id] != cand_reqs[req_id]
    )
    if modified:
        errors.append(
            f"{operation.value} modified subject requirement(s) {modified}; a scheduling "
            "proposal may never edit academic teaching requirements."
        )


def _check_subject_requirement_references(
    state: ScheduleState, errors: list[str]
) -> None:
    """Verify every subject requirement and activity link resolves inside this state.

    `subject_requirement_references_valid` - a requirement must point at a real student
    group and at real, explicitly authorized instructors, and an activity that claims to
    come from a requirement must name one that exists and must agree with it about the
    student group. Nothing here is inferred: an unresolvable reference is an error, never
    a guess.
    """
    person_ids = {person.id for person in state.people}
    group_ids = {group.id for group in state.groups}
    requirements_by_id = {req.id: req for req in state.subject_requirements}

    for req in state.subject_requirements:
        if req.group_id not in group_ids:
            errors.append(
                f"Subject requirement '{req.id}' ({req.subject}) references unknown student "
                f"group '{req.group_id}'."
            )
        missing = sorted(
            pid
            for pid in (*req.instructor_ids, *req.co_instructor_ids)
            if pid not in person_ids
        )
        if missing:
            errors.append(
                f"Subject requirement '{req.id}' ({req.subject}) references unknown "
                f"instructor(s) {missing}."
            )

    for activity in state.activities:
        if activity.subject_requirement_id is None:
            continue
        req = requirements_by_id.get(activity.subject_requirement_id)
        if req is None:
            errors.append(
                f"Activity '{activity.id}' claims subject requirement "
                f"'{activity.subject_requirement_id}', which does not exist."
            )
            continue
        if req.group_id != activity.group_id:
            errors.append(
                f"Activity '{activity.id}' is assigned to student group "
                f"'{activity.group_id}' but its subject requirement '{req.id}' is for "
                f"group '{req.group_id}'."
            )


def _check_catalog_integrity(
    baseline_state: ScheduleState,
    candidate_state: ScheduleState,
    operation: OperationType,
    catalog_additions: CatalogAdditions | None,
    errors: list[str],
) -> None:
    """Verify the candidate's catalog differs from the baseline only as authorized.

    Covers three invariants for every operation:

    * `existing_catalog_records_preserved` - no existing person, student group, or
      resource may be removed or edited by a scheduling proposal.
    * `candidate_catalog_additions_authorized` - new people/groups must match the
      proposal's persisted `CatalogAdditions` exactly, and each must be referenced by a
      newly added activity. With no `CatalogAdditions` the authorized set is empty, so
      an operation that smuggles catalog changes into `proposed_state` is rejected.
    * `no_unauthorized_resource_additions` - a proposal may never invent a room or a
      piece of equipment.
    """
    authorized_people = (
        _canonical_entity_map(catalog_additions.people) if catalog_additions else {}
    )
    authorized_groups = (
        _canonical_entity_map(catalog_additions.groups) if catalog_additions else {}
    )

    collections: tuple[tuple[str, Any, Any, dict[str, dict[str, Any]]], ...] = (
        ("person", baseline_state.people, candidate_state.people, authorized_people),
        ("student group", baseline_state.groups, candidate_state.groups, authorized_groups),
        ("resource", baseline_state.resources, candidate_state.resources, {}),
    )

    for label, base_items, cand_items, authorized in collections:
        base_map = _canonical_entity_map(base_items)
        cand_map = _canonical_entity_map(cand_items)

        removed = sorted(set(base_map) - set(cand_map))
        if removed:
            errors.append(
                f"{operation.value} removed existing {label} record(s) {removed}; a scheduling "
                "proposal may never delete catalog records."
            )

        modified = sorted(
            entity_id
            for entity_id in (set(base_map) & set(cand_map))
            if base_map[entity_id] != cand_map[entity_id]
        )
        if modified:
            errors.append(
                f"{operation.value} modified existing {label} record(s) {modified}; a scheduling "
                "proposal may never edit catalog records."
            )

        added = sorted(set(cand_map) - set(base_map))
        if not authorized:
            if added:
                errors.append(
                    f"{operation.value} introduced unauthorized new {label} record(s) {added}; "
                    f"this operation authorizes no new {label} records."
                )
            continue

        unauthorized = sorted(set(added) - set(authorized))
        if unauthorized:
            errors.append(
                f"{operation.value} introduced {label} record(s) {unauthorized} that are not "
                "listed in the proposal's authorized catalog additions."
            )
        absent = sorted(set(authorized) - set(added))
        if absent:
            errors.append(
                f"Authorized new {label} record(s) {absent} are missing from the candidate state."
            )
        for entity_id in sorted(set(added) & set(authorized)):
            if cand_map[entity_id] != authorized[entity_id]:
                errors.append(
                    f"New {label} record '{entity_id}' in the candidate state does not match the "
                    "authorized catalog addition it claims to be."
                )

    if catalog_additions is None or catalog_additions.is_empty:
        return

    if operation != OperationType.ADD:
        errors.append(
            f"Catalog additions are only supported by the ADD operation, not {operation.value}."
        )
        return

    baseline_activity_ids = {activity.id for activity in baseline_state.activities}
    added_activities = [
        activity
        for activity in candidate_state.activities
        if activity.id not in baseline_activity_ids
    ]
    referenced_people: set[str] = set()
    referenced_groups: set[str] = set()
    for activity in added_activities:
        referenced_people.update(activity_instructor_ids(activity))
        referenced_groups.add(activity.group_id)

    orphan_people = sorted(catalog_additions.person_ids() - referenced_people)
    if orphan_people:
        errors.append(
            f"New instructor record(s) {orphan_people} are not referenced by any newly added "
            "activity, which would leave orphan catalog entries."
        )
    orphan_groups = sorted(catalog_additions.group_ids() - referenced_groups)
    if orphan_groups:
        errors.append(
            f"New student group record(s) {orphan_groups} are not referenced by any newly added "
            "activity, which would leave orphan catalog entries."
        )


def _schedulable_slots_per_week(profile: InstitutionProfile) -> int:
    """Return how many slots the institution's week actually offers for teaching."""
    return sum(len(profile.open_slots_for_day(day)) for day in profile.working_days)


def analyze_timetable_feasibility(state: ScheduleState) -> list[str]:
    """Return the concrete arithmetic reasons this activity set cannot be timetabled.

    These are necessary conditions derived by counting, with no OR-Tools involvement, so
    each one names a REAL blocking constraint rather than guessing. An empty list means
    no counting argument rules the timetable out; it does NOT promise the timetable is
    feasible, because resource and availability interactions can still block it. Only a
    solver run can establish feasibility, and only an UNSAT proof can establish
    infeasibility.
    """
    blockers: list[str] = []
    profile = state.profile
    slots_per_week = _schedulable_slots_per_week(profile)
    groups_by_id = {group.id: group for group in state.groups}
    people_by_id = {person.id: person for person in state.people}

    group_demand: dict[str, int] = {}
    person_demand: dict[str, int] = {}
    for activity in state.activities:
        group_demand[activity.group_id] = (
            group_demand.get(activity.group_id, 0) + activity.duration_slots
        )
        for instructor_id in activity_instructor_ids(activity):
            person_demand[instructor_id] = (
                person_demand.get(instructor_id, 0) + activity.duration_slots
            )

    for group_id, demand in sorted(group_demand.items()):
        group = groups_by_id.get(group_id)
        label = group.name if group else group_id
        if demand > slots_per_week:
            blockers.append(
                f"Section '{label}' needs {demand} teaching slot(s) per week but the "
                f"{'/'.join(d.value for d in profile.working_days)} working week offers "
                f"only {slots_per_week} schedulable slot(s) after the operating window "
                "and breaks are applied."
            )
            continue
        if group is not None and group.availability:
            available = len(
                {
                    (day, slot)
                    for day, slot in expand_windows(group.availability)
                    if slot in set(profile.open_slots_for_day(day))
                }
            )
            if demand > available:
                blockers.append(
                    f"Section '{label}' needs {demand} teaching slot(s) per week but is "
                    f"only available for {available} schedulable slot(s)."
                )

    for person_id, demand in sorted(person_demand.items()):
        person = people_by_id.get(person_id)
        label = person.name if person else person_id
        if person is None or not person.availability:
            continue
        available = len(
            {
                (day, slot)
                for day, slot in expand_windows(person.availability)
                if slot in set(profile.open_slots_for_day(day))
            }
        )
        if demand > available:
            blockers.append(
                f"Instructor '{label}' is assigned {demand} teaching slot(s) per week but "
                f"is only available for {available} schedulable slot(s)."
            )

    blockers.extend(workload_violations(state.people, state.activities))

    rooms_by_type: dict[ResourceType, list[Resource]] = {}
    for resource in state.resources:
        rooms_by_type.setdefault(resource.resource_type, []).append(resource)

    type_demand: dict[ResourceType, int] = {}
    for activity in state.activities:
        type_demand[activity.required_resource_type] = (
            type_demand.get(activity.required_resource_type, 0) + activity.duration_slots
        )
    for resource_type, demand in sorted(type_demand.items(), key=lambda item: item[0].value):
        rooms = rooms_by_type.get(resource_type, [])
        capacity_slots = len(rooms) * slots_per_week
        if demand > capacity_slots:
            blockers.append(
                f"The timetable needs {demand} slot(s) of '{resource_type.value}' but the "
                f"institution has {len(rooms)} such room(s), offering only "
                f"{capacity_slots} room-slot(s) per week."
            )

    return blockers


def validate_workspace_catalog(state: ScheduleState) -> ValidationResult:
    """Independently verify a freshly created academic workspace before it is committed.

    A workspace holds the catalog and the unscheduled activity set; it holds no
    assignments, so this checks structural integrity and the counting conditions that
    make a timetable possible at all. It never produces or approves a placement: the
    timetable still has to come from OR-Tools and pass `validate_schedule`.

    Zero dependencies on OR-Tools, Gemini, Streamlit, or Firestore.
    """
    errors: list[str] = []
    warnings: list[str] = []
    profile = state.profile

    if state.timezone != profile.timezone:
        errors.append(
            f"Workspace timezone '{state.timezone}' does not match the institution "
            f"profile's timezone '{profile.timezone}'."
        )

    if state.assignments:
        errors.append(
            f"A newly created workspace must hold no timetable placements, but "
            f"{len(state.assignments)} assignment(s) are present. The timetable must come "
            "from the solver and pass independent validation."
        )

    _check_subject_requirement_references(state, errors)

    people_by_id = {person.id: person for person in state.people}
    groups_by_id = {group.id: group for group in state.groups}

    for activity in state.activities:
        missing = sorted(
            pid for pid in activity_instructor_ids(activity) if pid not in people_by_id
        )
        if missing:
            errors.append(
                f"Activity '{activity.id}' ({activity.title}) references unknown "
                f"instructor(s) {missing}."
            )
        group = groups_by_id.get(activity.group_id)
        if group is None:
            errors.append(
                f"Activity '{activity.id}' ({activity.title}) references unknown student "
                f"group '{activity.group_id}'."
            )
            continue
        compatible = [
            resource
            for resource in state.resources
            if is_primary_resource_compatible(
                resource, activity.required_resource_type, group.size
            )
        ]
        if not compatible:
            errors.append(
                f"No room of type '{activity.required_resource_type.value}' has capacity "
                f">= {group.size} for section '{group.name}', so '{activity.title}' can "
                "never be placed. Add a large enough room or reduce the section size."
            )
        for additional_type in activity.additional_resource_types:
            if not any(
                is_additional_resource_compatible(resource, (additional_type,))
                for resource in state.resources
            ):
                errors.append(
                    f"No resource of type '{additional_type.value}' exists for "
                    f"'{activity.title}'."
                )

    scheduled_group_ids = {activity.group_id for activity in state.activities}
    sections_without_classes = sorted(
        group.name for group in state.groups if group.id not in scheduled_group_ids
    )
    if sections_without_classes:
        errors.append(
            f"Section(s) {sections_without_classes} have no classes at all, so creating "
            "them would leave an empty cohort."
        )

    for person in state.people:
        if not person.availability:
            errors.append(
                f"Instructor '{person.name}' has no availability, so no class can be "
                "assigned to them. State their availability or use the institution's "
                "configured operating window explicitly."
            )
            continue
        outside = sorted(
            f"{day.value} slot {slot}"
            for day, slot in expand_windows(person.availability)
            if slot not in set(profile.open_slots_for_day(day))
        )
        if outside:
            warnings.append(
                f"Instructor '{person.name}' states availability outside the institution's "
                f"schedulable time ({len(outside)} slot(s), first: {outside[0]}); that time "
                "can never be used."
            )

    for group in state.groups:
        if not group.availability:
            errors.append(
                f"Section '{group.name}' has no availability, so nothing can be scheduled "
                "for it. State its availability or use the institution's configured "
                "operating window explicitly."
            )

    errors.extend(analyze_timetable_feasibility(state))

    return ValidationResult(
        passed=not errors,
        errors=errors,
        warnings=warnings,
        checked_constraints=list(WORKSPACE_CHECKED_CONSTRAINTS),
    )


def _check_timezone(state: ScheduleState, errors: list[str], warnings: list[str]) -> None:
    """Validate the state's timezone against the institution's own declared timezone.

    `institution_timezone_matches_profile` - the stored schedule timezone must equal the
    institution profile's timezone, so a configuration change can never leave the active
    schedule silently interpreted in a different zone. For the shipped Pakistani profile
    that required value is Asia/Karachi, which is what
    `institution_timezone_asia_karachi` has always meant.
    """
    expected_timezone = state.profile.timezone
    if state.timezone != expected_timezone:
        errors.append(
            f"Institution timezone must be '{expected_timezone}' (the institution "
            f"profile's configured timezone), got '{state.timezone}'."
        )
        return

    try:
        institution_tz = ZoneInfo(state.timezone)
    except ZoneInfoNotFoundError:
        errors.append(f"Unable to load ZoneInfo('{state.timezone}').")
        return

    if state.updated_at.tzinfo is None or state.updated_at.utcoffset() is None:
        errors.append("ScheduleState.updated_at must be timezone-aware.")
        return

    converted = state.updated_at.astimezone(institution_tz)
    if converted.tzinfo is None:
        errors.append(
            f"Failed to convert ScheduleState.updated_at to {expected_timezone}."
        )
    elif state.updated_at.utcoffset() != converted.utcoffset():
        warnings.append(
            "ScheduleState.updated_at was stored in a different UTC offset and converted "
            f"to {expected_timezone}."
        )


def _check_required_placement(
    candidate_state: ScheduleState,
    activity_id: str,
    required_days: set[DayOfWeek] | None,
    required_start_slots: set[int] | None,
    errors: list[str],
) -> None:
    """Verify one activity's candidate assignment satisfies explicit hard day/slot requirements.

    These are independent of the solver: even if a buggy or stubbed solver returns an
    assignment that silently ignores an explicit hard requirement (e.g. "on Tuesday"),
    this check catches it so autonomous mode never commits an unsatisfied revision.
    """
    if not required_days and not required_start_slots:
        return
    assignment = next(
        (a for a in candidate_state.assignments if a.activity_id == activity_id), None
    )
    if assignment is None:
        return
    if required_days and assignment.day not in required_days:
        errors.append(
            f"Activity '{activity_id}' has an explicit hard requirement to be scheduled on "
            f"{sorted(d.value for d in required_days)}, but was placed on '{assignment.day.value}'."
        )
    if required_start_slots and assignment.start_slot not in required_start_slots:
        errors.append(
            f"Activity '{activity_id}' has an explicit hard requirement to start at slot(s) "
            f"{sorted(required_start_slots)}, but was placed at start_slot {assignment.start_slot}."
        )


def _check_repair_substitutions(
    baseline_state: ScheduleState,
    base_activities: Mapping[str, Activity],
    affected_ids: set[str],
    substitutions: list[InstructorSubstitution],
    errors: list[str],
    blocked_people: Mapping[str, set[tuple[DayOfWeek, int]]] | None = None,
) -> dict[str, InstructorSubstitution]:
    """Independently re-derive whether each claimed instructor substitution is authorized.

    `repair_substitutions_limited_to_affected_activities` - a repair may only change the
    lead instructor of an activity the disruption actually hit. Substituting anyone
    else's class is a silent edit to an unrelated course.

    `repair_substitutions_require_absent_instructor` - the instructor being replaced
    must actually be reported unavailable during that class. A room closure, an
    equipment failure, or a co-instructor's absence never justifies replacing a lead
    instructor who is able to teach.

    `repair_substitutions_authorized_by_subject_requirement` - the replacement must
    appear in the `instructor_ids` pool of THAT activity's own subject requirement.
    Eligibility is never inferred from a role, a name, or availability: an activity with
    no subject requirement has no authorized substitutes at all.

    Returns the substitutions that passed, keyed by activity ID, so the definition
    preservation check can permit exactly those person_id changes and nothing else.
    """
    requirements_by_id = {req.id: req for req in baseline_state.subject_requirements}
    authorized: dict[str, InstructorSubstitution] = {}

    out_of_scope = sorted(
        substitution.activity_id
        for substitution in substitutions
        if substitution.activity_id not in affected_ids
    )
    if out_of_scope:
        errors.append(
            f"REPAIR claims instructor substitutions for activity(s) {out_of_scope} that "
            "the reported disruption did not affect; a repair may not reassign an "
            "unrelated class."
        )

    for substitution in substitutions:
        base_activity = base_activities.get(substitution.activity_id)
        if base_activity is None:
            errors.append(
                f"REPAIR claims a substitution for unknown activity "
                f"'{substitution.activity_id}'."
            )
            continue
        if base_activity.person_id != substitution.from_person_id:
            errors.append(
                f"Substitution for '{substitution.activity_id}' claims to replace "
                f"'{substitution.from_person_id}', but that class is led by "
                f"'{base_activity.person_id}'."
            )
            continue
        baseline_assignment = next(
            (
                a
                for a in baseline_state.assignments
                if a.activity_id == substitution.activity_id
            ),
            None,
        )
        absent_slots = (blocked_people or {}).get(substitution.from_person_id, set())
        if baseline_assignment is None or not any(
            (baseline_assignment.day, slot) in absent_slots
            for slot in range(
                baseline_assignment.start_slot, baseline_assignment.end_slot
            )
        ):
            errors.append(
                f"Substitution for '{substitution.activity_id}' replaces "
                f"'{substitution.from_person_id}', who is not reported unavailable "
                "during that class; only an absent instructor may be replaced."
            )
            continue
        if base_activity.subject_requirement_id is None:
            errors.append(
                f"Activity '{substitution.activity_id}' ({base_activity.title}) has no "
                "subject requirement, so no instructor is explicitly authorized to lead "
                "it and no replacement can be approved. Record the subject's authorized "
                "instructors first."
            )
            continue
        if base_activity.subject_requirement_id != substitution.subject_requirement_id:
            errors.append(
                f"Substitution for '{substitution.activity_id}' cites subject requirement "
                f"'{substitution.subject_requirement_id}', but that class belongs to "
                f"'{base_activity.subject_requirement_id}'."
            )
            continue
        requirement = requirements_by_id.get(substitution.subject_requirement_id)
        if requirement is None:
            errors.append(
                f"Substitution for '{substitution.activity_id}' cites subject requirement "
                f"'{substitution.subject_requirement_id}', which does not exist."
            )
            continue
        if substitution.to_person_id not in requirement.instructor_ids:
            errors.append(
                f"'{substitution.to_person_id}' is not an authorized instructor for "
                f"'{requirement.subject}' (subject requirement "
                f"'{requirement.id}' authorizes {sorted(requirement.instructor_ids)}), so "
                "they may not take over this class."
            )
            continue
        if substitution.to_person_id in base_activity.co_person_ids:
            errors.append(
                f"'{substitution.to_person_id}' already co-teaches "
                f"'{substitution.activity_id}', so they cannot also become its lead "
                "instructor."
            )
            continue
        authorized[substitution.activity_id] = substitution

    return authorized


def _check_preservation_policy(
    baseline_state: ScheduleState,
    candidate_state: ScheduleState,
    operation: OperationType,
    allow_move_others: bool,
    target_activity_id: str | None,
    affected_ids: set[str],
    has_disruption: bool,
    update_request: UpdateActivityRequest | None,
    errors: list[str],
    warnings: list[str],
    required_days: set[DayOfWeek] | None = None,
    required_start_slots: set[int] | None = None,
    locked_activity_ids: set[str] | None = None,
    required_days_by_activity: Mapping[str, set[DayOfWeek]] | None = None,
    required_start_slots_by_activity: Mapping[str, set[int]] | None = None,
    authorized_substitutions: list[InstructorSubstitution] | None = None,
    blocked_people: Mapping[str, set[tuple[DayOfWeek, int]]] | None = None,
) -> None:
    """Verify operation-specific preservation and permission rules."""
    base_activities = {a.id: a for a in baseline_state.activities}
    base_assignments = {a.activity_id: a for a in baseline_state.assignments}
    cand_activities = {a.id: a for a in candidate_state.activities}
    cand_assignments = {a.activity_id: a for a in candidate_state.assignments}

    if operation == OperationType.GENERATE:
        if allow_move_others:
            warnings.append(
                "allow_move_others is not used by GENERATE; generation scope is governed by "
                "replace_existing and the out-of-scope locked activity set."
            )

        extra_added = set(cand_activities) - set(base_activities)
        if extra_added:
            errors.append(
                f"GENERATE may not add new activities to the catalog: {sorted(extra_added)}."
            )
        missing = set(base_activities) - set(cand_activities)
        if missing:
            errors.append(
                f"GENERATE removed required activities from the catalog: {sorted(missing)}."
            )

        if not cand_activities:
            errors.append(
                "GENERATE requires at least one required activity in the academic catalog."
            )

        for act_id, base_act in base_activities.items():
            cand_act = cand_activities.get(act_id)
            if cand_act is not None and cand_act.model_dump() != base_act.model_dump():
                errors.append(
                    f"GENERATE altered the definition of activity '{act_id}' ({base_act.title})."
                )

        # Every required activity must be scheduled exactly once.
        assignment_counts: dict[str, int] = {}
        for assignment in candidate_state.assignments:
            assignment_counts[assignment.activity_id] = (
                assignment_counts.get(assignment.activity_id, 0) + 1
            )
        for act_id, cand_act in cand_activities.items():
            count = assignment_counts.get(act_id, 0)
            if count != 1:
                errors.append(
                    f"GENERATE must schedule required activity '{act_id}' ({cand_act.title}) "
                    f"exactly once, but it has {count} assignment(s)."
                )

        # Out-of-scope activities must keep their exact committed placement.
        for act_id in sorted(locked_activity_ids or set()):
            base_assign = base_assignments.get(act_id)
            cand_assign = cand_assignments.get(act_id)
            if base_assign is None:
                errors.append(
                    f"GENERATE treated activity '{act_id}' as out-of-scope/locked, but it has "
                    "no committed baseline assignment to preserve."
                )
                continue
            if cand_assign is None:
                errors.append(
                    f"GENERATE dropped the assignment of out-of-scope activity '{act_id}'."
                )
            elif cand_assign.placement_signature() != base_assign.placement_signature():
                errors.append(
                    f"GENERATE moved out-of-scope activity '{act_id}', which was not included "
                    "in the requested generation scope."
                )

        for act_id in sorted(
            set(required_days_by_activity or {}) | set(required_start_slots_by_activity or {})
        ):
            if act_id not in cand_activities:
                errors.append(
                    f"GENERATE received an explicit day/slot requirement for unknown "
                    f"activity '{act_id}'."
                )
                continue
            _check_required_placement(
                candidate_state,
                act_id,
                (required_days_by_activity or {}).get(act_id),
                (required_start_slots_by_activity or {}).get(act_id),
                errors,
            )
        return

    if operation == OperationType.ADD:
        if allow_move_others:
            warnings.append(
                "allow_move_others=True is ignored for ADD; existing activities remain locked."
            )

        added_ids = set(cand_activities) - set(base_activities)
        if not added_ids:
            errors.append("ADD operation must introduce at least one new activity.")
        elif len(added_ids) == 1:
            _check_required_placement(
                candidate_state, next(iter(added_ids)), required_days, required_start_slots, errors
            )

        for act_id, base_act in base_activities.items():
            cand_act = cand_activities.get(act_id)
            if cand_act is None:
                errors.append(f"ADD removed existing activity '{act_id}'.")
                continue
            if cand_act.model_dump() != base_act.model_dump():
                errors.append(
                    f"ADD modified definition of existing activity '{act_id}' ({base_act.title})."
                )
            base_assign = base_assignments.get(act_id)
            cand_assign = cand_assignments.get(act_id)
            if base_assign is None or cand_assign is None:
                errors.append(f"ADD is missing assignment for existing activity '{act_id}'.")
            elif cand_assign.placement_signature() != base_assign.placement_signature():
                errors.append(
                    f"ADD moved existing activity '{act_id}' ({base_act.title}), which is forbidden."
                )
        return

    if operation == OperationType.UPDATE:
        if not target_activity_id or target_activity_id not in base_activities:
            errors.append(
                f"UPDATE requires a valid target_activity_id present in baseline_state; "
                f"got '{target_activity_id}'."
            )
            return

        _check_required_placement(
            candidate_state, target_activity_id, required_days, required_start_slots, errors
        )

        extra_added = set(cand_activities) - set(base_activities)
        if extra_added:
            errors.append(
                f"UPDATE may not add unrelated new activities: {sorted(extra_added)}."
            )

        missing = set(base_activities) - set(cand_activities)
        if missing:
            errors.append(f"UPDATE removed existing activities: {sorted(missing)}.")

        cand_groups = {g.id: g for g in candidate_state.groups}
        cand_resources = {r.id: r for r in candidate_state.resources}
        base_target = base_activities[target_activity_id]
        cand_target = cand_activities.get(target_activity_id)

        if cand_target is not None:
            target_group = cand_groups.get(cand_target.group_id)
            if target_group is not None:
                for pref_res_id in cand_target.preferred_resource_ids:
                    pref_res = cand_resources.get(pref_res_id)
                    if pref_res is not None and not is_primary_resource_compatible(
                        pref_res,
                        cand_target.required_resource_type,
                        target_group.size,
                    ):
                        errors.append(
                            f"UPDATE target activity '{target_activity_id}' retains incompatible "
                            f"preferred_resource_id '{pref_res_id}' for type "
                            f"'{cand_target.required_resource_type.value}' and group size {target_group.size}."
                        )
            for pref_add_id in cand_target.preferred_additional_resource_ids:
                pref_add = cand_resources.get(pref_add_id)
                if pref_add is not None and not is_additional_resource_compatible(
                    pref_add,
                    cand_target.additional_resource_types,
                ):
                    errors.append(
                        f"UPDATE target activity '{target_activity_id}' retains incompatible "
                        f"preferred_additional_resource_id '{pref_add_id}' for "
                        f"additional_resource_types={[rt.value for rt in cand_target.additional_resource_types]}."
                    )

        if update_request is not None:
            if update_request.activity_id != target_activity_id:
                errors.append(
                    f"UPDATE target mismatch: request targets '{update_request.activity_id}', "
                    f"but validation target_activity_id is '{target_activity_id}'."
                )
            if cand_target is not None:
                effective_group_id = (
                    update_request.group_id
                    if update_request.group_id is not None
                    else base_target.group_id
                )
                effective_required_type = (
                    update_request.required_resource_type
                    if update_request.required_resource_type is not None
                    else base_target.required_resource_type
                )
                effective_additional_types = (
                    update_request.additional_resource_types
                    if update_request.additional_resource_types is not None
                    else base_target.additional_resource_types
                )
                effective_group = cand_groups.get(effective_group_id)
                expected_primary_prefs, expected_add_prefs = resolve_updated_preferences(
                    base_target,
                    target_group_id=effective_group_id,
                    target_group_size=effective_group.size if effective_group is not None else 0,
                    target_required_type=effective_required_type,
                    target_additional_types=effective_additional_types,
                    requested_preferred_primary=update_request.preferred_resource_ids,
                    requested_preferred_additional=update_request.preferred_additional_resource_ids,
                    resources_by_id=cand_resources,
                )
                for fname in (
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
                    requested_val = getattr(update_request, fname)
                    expected_val = (
                        requested_val
                        if requested_val is not None
                        else getattr(base_target, fname)
                    )
                    actual_val = getattr(cand_target, fname)
                    if actual_val != expected_val:
                        errors.append(
                            f"UPDATE failed to apply expected '{fname}' on target activity "
                            f"'{target_activity_id}': expected {expected_val!r}, got {actual_val!r}."
                        )
                if cand_target.preferred_resource_ids != expected_primary_prefs:
                    errors.append(
                        f"UPDATE failed to apply expected 'preferred_resource_ids' on target activity "
                        f"'{target_activity_id}': expected {expected_primary_prefs!r}, "
                        f"got {cand_target.preferred_resource_ids!r}."
                    )
                if cand_target.preferred_additional_resource_ids != expected_add_prefs:
                    errors.append(
                        f"UPDATE failed to apply expected 'preferred_additional_resource_ids' on target activity "
                        f"'{target_activity_id}': expected {expected_add_prefs!r}, "
                        f"got {cand_target.preferred_additional_resource_ids!r}."
                    )

        for act_id, base_act in base_activities.items():
            if act_id == target_activity_id:
                continue
            cand_act = cand_activities.get(act_id)
            if cand_act is not None and cand_act.model_dump() != base_act.model_dump():
                errors.append(
                    f"UPDATE modified unrelated activity definition '{act_id}' ({base_act.title})."
                )
            if not allow_move_others:
                base_assign = base_assignments.get(act_id)
                cand_assign = cand_assignments.get(act_id)
                if base_assign is not None and cand_assign is not None:
                    if cand_assign.placement_signature() != base_assign.placement_signature():
                        errors.append(
                            f"UPDATE moved non-target activity '{act_id}' ({base_act.title}) "
                            "without allow_move_others=True."
                        )
        return

    if operation == OperationType.REPAIR:
        if not has_disruption and not affected_ids:
            errors.append(
                "REPAIR requires disruption information (extra_unavailability) or explicit affected_activity_ids."
            )
            return

        if has_disruption and not affected_ids:
            warnings.append(
                "No baseline activities were affected by the reported disruption."
            )

        extra_added = set(cand_activities) - set(base_activities)
        if extra_added:
            errors.append(f"REPAIR may not add new activities: {sorted(extra_added)}.")
        missing = set(base_activities) - set(cand_activities)
        if missing:
            errors.append(f"REPAIR removed existing activities: {sorted(missing)}.")

        approved_substitutions = _check_repair_substitutions(
            baseline_state=baseline_state,
            base_activities=base_activities,
            affected_ids=affected_ids,
            substitutions=list(authorized_substitutions or []),
            errors=errors,
            blocked_people=blocked_people,
        )

        for act_id, base_act in base_activities.items():
            cand_act = cand_activities.get(act_id)
            if cand_act is not None and cand_act.model_dump() != base_act.model_dump():
                # The ONLY definition change a repair may make is a lead-instructor
                # swap that `_check_repair_substitutions` has independently authorized.
                substitution = approved_substitutions.get(act_id)
                expected_dump = (
                    base_act.model_copy(
                        update={"person_id": substitution.to_person_id}
                    ).model_dump()
                    if substitution is not None
                    else None
                )
                if expected_dump is None or cand_act.model_dump() != expected_dump:
                    errors.append(
                        f"REPAIR altered definition of activity '{act_id}' "
                        f"({base_act.title})."
                    )

            if not allow_move_others and act_id not in affected_ids:
                base_assign = base_assignments.get(act_id)
                cand_assign = cand_assignments.get(act_id)
                if base_assign is not None and cand_assign is not None:
                    if cand_assign.placement_signature() != base_assign.placement_signature():
                        errors.append(
                            f"REPAIR moved unaffected activity '{act_id}' ({base_act.title}) "
                            "without allow_move_others=True."
                        )


def validate_schedule(
    baseline_state: ScheduleState,
    candidate_state: ScheduleState,
    operation: OperationType,
    allow_move_others: bool = False,
    target_activity_id: str | None = None,
    affected_activity_ids: set[str] | list[str] | None = None,
    extra_unavailability: RepairScheduleRequest | Mapping[str, Any] | None = None,
    update_request: UpdateActivityRequest | None = None,
    required_days: set[DayOfWeek] | None = None,
    required_start_slots: set[int] | None = None,
    locked_activity_ids: set[str] | list[str] | None = None,
    required_days_by_activity: Mapping[str, set[DayOfWeek]] | None = None,
    required_start_slots_by_activity: Mapping[str, set[int]] | None = None,
    catalog_additions: CatalogAdditions | None = None,
    authorized_substitutions: list[InstructorSubstitution] | None = None,
) -> ValidationResult:
    """Independently verify all hard scheduling constraints and operation policies.

    `catalog_additions`, when given, is the exact set of new people and student groups
    this proposal is authorized to introduce. Anything else appearing in, missing from,
    or edited in the candidate's catalog is an error.

    `authorized_substitutions`, when given, is the exact set of lead-instructor swaps a
    REPAIR is authorized to make. Each one is re-derived against the activity's own
    subject requirement here, so an unauthorized replacement is rejected even if the
    proposal claims it was approved. With no substitutions the previous rule stands
    unchanged: a repair may not alter any activity definition.
    """
    errors: list[str] = []
    warnings: list[str] = []

    _check_catalog_integrity(
        baseline_state=baseline_state,
        candidate_state=candidate_state,
        operation=operation,
        catalog_additions=catalog_additions,
        errors=errors,
    )
    _check_institution_configuration_preserved(
        baseline_state=baseline_state,
        candidate_state=candidate_state,
        operation=operation,
        errors=errors,
    )
    _check_subject_requirement_references(candidate_state, errors)
    errors.extend(workload_violations(candidate_state.people, candidate_state.activities))

    blocked_people, blocked_resources, blocked_groups = parse_extra_unavailability(
        extra_unavailability
    )
    has_disruption = has_unavailability_entries(
        blocked_people, blocked_resources, blocked_groups
    )

    _check_timezone(candidate_state, errors, warnings)

    people_by_id = {p.id: p for p in candidate_state.people}
    groups_by_id = {g.id: g for g in candidate_state.groups}
    resources_by_id = {r.id: r for r in candidate_state.resources}
    activities_by_id = {a.id: a for a in candidate_state.activities}
    assignments_by_activity_id = {a.activity_id: a for a in candidate_state.assignments}

    for assignment in candidate_state.assignments:
        if assignment.activity_id not in activities_by_id:
            errors.append(
                f"Assignment references unknown activity '{assignment.activity_id}'."
            )

    person_avail_map = {
        p.id: expand_windows(p.availability) - blocked_people.get(p.id, set())
        for p in candidate_state.people
    }
    group_avail_map = {
        g.id: expand_windows(g.availability) - blocked_groups.get(g.id, set())
        for g in candidate_state.groups
    }
    resource_avail_map = {
        r.id: expand_windows(r.operating_hours) - blocked_resources.get(r.id, set())
        for r in candidate_state.resources
    }

    person_slots: dict[tuple[str, DayOfWeek, int], str] = {}
    group_slots: dict[tuple[str, DayOfWeek, int], str] = {}
    resource_slots: dict[tuple[str, DayOfWeek, int], str] = {}

    for activity in candidate_state.activities:
        person = people_by_id.get(activity.person_id)
        if person is None:
            errors.append(
                f"Activity '{activity.id}' references missing person '{activity.person_id}'."
            )

        # co_instructors_distinct_and_resolvable: the primary instructor must not be
        # repeated in co_person_ids, co_person_ids must hold no duplicates, and every
        # co-instructor must resolve to a real Person record.
        if activity.person_id in activity.co_person_ids:
            errors.append(
                f"Activity '{activity.id}' lists its primary instructor "
                f"'{activity.person_id}' again in co_person_ids."
            )
        if len(set(activity.co_person_ids)) != len(activity.co_person_ids):
            errors.append(
                f"Activity '{activity.id}' has duplicate co_person_ids entries: "
                f"{activity.co_person_ids}."
            )
        instructor_ids = activity_instructor_ids(activity)
        instructors: list[Any] = []
        for instructor_id in instructor_ids:
            resolved_instructor = people_by_id.get(instructor_id)
            if resolved_instructor is None:
                if instructor_id != activity.person_id:
                    errors.append(
                        f"Activity '{activity.id}' references missing co-instructor "
                        f"'{instructor_id}'."
                    )
                continue
            instructors.append(resolved_instructor)

        group = groups_by_id.get(activity.group_id)
        if group is None:
            errors.append(
                f"Activity '{activity.id}' references missing group '{activity.group_id}'."
            )

        for pref_res_id in activity.preferred_resource_ids:
            pref_res = resources_by_id.get(pref_res_id)
            if pref_res is None:
                warnings.append(
                    f"Activity '{activity.id}' lists unknown preferred resource '{pref_res_id}'."
                )
            elif group is not None and not is_primary_resource_compatible(
                pref_res, activity.required_resource_type, group.size
            ):
                warnings.append(
                    f"Activity '{activity.id}' lists incompatible preferred primary resource '{pref_res_id}'."
                )

        for pref_add_id in activity.preferred_additional_resource_ids:
            pref_add = resources_by_id.get(pref_add_id)
            if pref_add is None:
                warnings.append(
                    f"Activity '{activity.id}' lists unknown preferred additional resource '{pref_add_id}'."
                )
            elif not is_additional_resource_compatible(
                pref_add, activity.additional_resource_types
            ):
                warnings.append(
                    f"Activity '{activity.id}' lists incompatible preferred additional resource '{pref_add_id}'."
                )

        assignment = assignments_by_activity_id.get(activity.id)
        if assignment is None:
            errors.append(
                f"Activity '{activity.id}' ({activity.title}) does not have an assignment."
            )
            continue

        primary_resource = resources_by_id.get(assignment.resource_id)
        if primary_resource is None:
            errors.append(
                f"Assignment for '{activity.id}' references missing resource '{assignment.resource_id}'."
            )

        # Duplicate resource check within one activity (primary + additional).
        all_assigned_res_ids = assignment.all_resource_ids()
        if len(set(all_assigned_res_ids)) != len(all_assigned_res_ids):
            errors.append(
                f"Activity '{activity.id}' has duplicate resource allocation: {all_assigned_res_ids}."
            )

        # Positional 1-to-1 validation for additional resources.
        if len(assignment.additional_resource_ids) != len(activity.additional_resource_types):
            errors.append(
                f"Activity '{activity.id}' requires {len(activity.additional_resource_types)} "
                f"additional resource(s), but assignment provides {len(assignment.additional_resource_ids)}."
            )

        additional_resources: list[tuple[int, str, Any]] = []
        for idx, add_res_id in enumerate(assignment.additional_resource_ids):
            add_res = resources_by_id.get(add_res_id)
            if add_res is None:
                errors.append(
                    f"Assignment for '{activity.id}' references missing additional resource '{add_res_id}'."
                )
                continue
            if idx < len(activity.additional_resource_types):
                expected_type = activity.additional_resource_types[idx]
                if not is_additional_resource_compatible(add_res, (expected_type,)):
                    errors.append(
                        f"Additional resource at position {idx} for '{activity.id}' requires "
                        f"type '{expected_type.value}', but '{add_res.name}' is '{add_res.resource_type.value}'."
                    )
            additional_resources.append((idx, add_res_id, add_res))

        # Slot bounds and duration consistency.
        if (
            assignment.start_slot < 0
            or assignment.end_slot > SLOTS_PER_DAY
            or assignment.start_slot >= assignment.end_slot
        ):
            errors.append(
                f"Assignment for '{activity.id}' has invalid slot range "
                f"[{assignment.start_slot}, {assignment.end_slot})."
            )
            continue

        if assignment.start_slot + activity.duration_slots > SLOTS_PER_DAY:
            errors.append(
                f"Activity '{activity.id}' exceeds 18:00 daily bound: "
                f"start_slot ({assignment.start_slot}) + duration_slots ({activity.duration_slots}) > {SLOTS_PER_DAY}."
            )

        assigned_duration = assignment.end_slot - assignment.start_slot
        if assigned_duration != activity.duration_slots:
            errors.append(
                f"Assignment duration ({assigned_duration}) for '{activity.id}' "
                f"does not match activity duration ({activity.duration_slots})."
            )

        # Primary resource type and capacity checks.
        if primary_resource is not None:
            if primary_resource.resource_type != activity.required_resource_type:
                errors.append(
                    f"Activity '{activity.id}' requires resource type '{activity.required_resource_type.value}', "
                    f"but '{primary_resource.name}' is '{primary_resource.resource_type.value}'."
                )
            if group is not None and primary_resource.capacity < group.size:
                errors.append(
                    f"Room '{primary_resource.name}' (capacity {primary_resource.capacity}) cannot accommodate "
                    f"section '{group.name}' (size {group.size}) for '{activity.id}'."
                )

        # Institution working week, daily operating window, and declared break windows.
        # These are re-derived here from the state's own profile with no reference to the
        # solver, so a schedule that violates the institution's configuration is caught
        # even if the solver were buggy or stubbed.
        profile = candidate_state.profile
        if not profile.is_working_day(assignment.day):
            errors.append(
                f"Activity '{activity.id}' ({activity.title}) is scheduled on "
                f"{assignment.day.value}, which is not a working day for "
                f"'{profile.name}' (working week: "
                f"{'/'.join(d.value for d in profile.working_days)})."
            )
        if (
            assignment.start_slot < profile.day_start_slot
            or assignment.end_slot > profile.day_end_slot
        ):
            errors.append(
                f"Activity '{activity.id}' ({activity.title}) falls outside the daily "
                f"operating window of '{profile.name}': slots "
                f"[{assignment.start_slot}, {assignment.end_slot}) are not inside "
                f"[{profile.day_start_slot}, {profile.day_end_slot})."
            )
        blocking_break = profile.blocking_break(
            assignment.day, assignment.start_slot, assignment.end_slot
        )
        if blocking_break is not None:
            errors.append(
                f"Activity '{activity.id}' ({activity.title}) overlaps the "
                f"{blocking_break.name} ({blocking_break.day.value} "
                f"{blocking_break.clock_label()}), where no activity may be scheduled."
            )

        # Slot-by-slot availability and overlap checks.
        person_avail_reported: set[str] = set()
        person_overlap_reported: set[str] = set()
        group_avail_violation_reported = False
        primary_avail_violation_reported = False
        add_avail_reported: set[str] = set()

        for slot in range(assignment.start_slot, assignment.end_slot):
            day_slot = (assignment.day, slot)

            # person_availability_respected / visiting_faculty_availability_respected /
            # co_instructor_simultaneous_availability_respected: EVERY instructor must be
            # free for every slot the activity occupies.
            for instructor in instructors:
                if day_slot in person_avail_map[instructor.id]:
                    continue
                if instructor.id in person_avail_reported:
                    continue
                person_avail_reported.add(instructor.id)
                role_label = (
                    "Visiting faculty"
                    if instructor.role == "visiting_faculty"
                    else "Faculty"
                )
                if instructor.id == activity.person_id:
                    errors.append(
                        f"{role_label} '{instructor.name}' is unavailable on {assignment.day.value} "
                        f"slot {slot} for '{activity.id}'."
                    )
                else:
                    errors.append(
                        f"Co-instructor {role_label.lower()} '{instructor.name}' is unavailable "
                        f"on {assignment.day.value} slot {slot} for '{activity.id}', so not all "
                        "assigned instructors are simultaneously available."
                    )

            if group is not None and day_slot not in group_avail_map[group.id]:
                if not group_avail_violation_reported:
                    errors.append(
                        f"Student group '{group.name}' is unavailable on {assignment.day.value} "
                        f"slot {slot} for '{activity.id}'."
                    )
                    group_avail_violation_reported = True

            if primary_resource is not None and day_slot not in resource_avail_map[primary_resource.id]:
                if not primary_avail_violation_reported:
                    errors.append(
                        f"Resource '{primary_resource.name}' is outside operating hours on "
                        f"{assignment.day.value} slot {slot} for '{activity.id}'."
                    )
                    primary_avail_violation_reported = True

            for _, add_res_id, add_res in additional_resources:
                if day_slot not in resource_avail_map[add_res_id]:
                    if add_res_id not in add_avail_reported:
                        errors.append(
                            f"Additional resource '{add_res.name}' is unavailable on "
                            f"{assignment.day.value} slot {slot} for '{activity.id}'."
                        )
                        add_avail_reported.add(add_res_id)

            # no_person_overlap: checked per instructor, so a co-instructor who is already
            # teaching elsewhere in this slot is caught independently of the solver.
            for instructor in instructors:
                p_key = (instructor.id, assignment.day, slot)
                if p_key in person_slots:
                    other_id = person_slots[p_key]
                    if other_id != activity.id and instructor.id not in person_overlap_reported:
                        person_overlap_reported.add(instructor.id)
                        errors.append(
                            f"Instructor overlap for '{instructor.name}' on {assignment.day.value} "
                            f"slot {slot}: '{other_id}' and '{activity.id}'."
                        )
                else:
                    person_slots[p_key] = activity.id

            if group is not None:
                g_key = (group.id, assignment.day, slot)
                if g_key in group_slots:
                    other_id = group_slots[g_key]
                    errors.append(
                        f"Student group overlap for '{group.name}' on {assignment.day.value} slot {slot}: "
                        f"'{other_id}' and '{activity.id}'."
                    )
                else:
                    group_slots[g_key] = activity.id

            # Check overlaps across primary room AND all additional equipment resources.
            all_res_objs: list[tuple[str, str]] = []
            if primary_resource is not None:
                all_res_objs.append((primary_resource.id, primary_resource.name))
            for _, add_res_id, add_res in additional_resources:
                all_res_objs.append((add_res_id, add_res.name))

            for res_id, res_name in all_res_objs:
                r_key = (res_id, assignment.day, slot)
                if r_key in resource_slots:
                    other_id = resource_slots[r_key]
                    if other_id != activity.id:
                        errors.append(
                            f"Resource overlap for '{res_name}' on {assignment.day.value} slot {slot}: "
                            f"'{other_id}' and '{activity.id}'."
                        )
                else:
                    resource_slots[r_key] = activity.id

    if affected_activity_ids is not None:
        resolved_affected = set(affected_activity_ids)
    elif operation == OperationType.REPAIR:
        resolved_affected = detect_affected_activity_ids(baseline_state, extra_unavailability)
        if (
            isinstance(extra_unavailability, RepairScheduleRequest)
            and extra_unavailability.affected_activity_ids
        ):
            resolved_affected |= set(extra_unavailability.affected_activity_ids)
    else:
        resolved_affected = set()

    _check_preservation_policy(
        baseline_state=baseline_state,
        candidate_state=candidate_state,
        operation=operation,
        allow_move_others=allow_move_others,
        target_activity_id=target_activity_id,
        affected_ids=resolved_affected,
        has_disruption=has_disruption,
        update_request=update_request,
        required_days=required_days,
        required_start_slots=required_start_slots,
        locked_activity_ids=(
            set(locked_activity_ids) if locked_activity_ids is not None else None
        ),
        required_days_by_activity=required_days_by_activity,
        required_start_slots_by_activity=required_start_slots_by_activity,
        authorized_substitutions=authorized_substitutions,
        blocked_people=blocked_people,
        errors=errors,
        warnings=warnings,
    )

    return ValidationResult(
        passed=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        checked_constraints=list(CHECKED_CONSTRAINTS),
    )
