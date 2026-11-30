"""Core Pydantic v2 domain models for ZeroClash."""

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from enum import Enum
import hashlib
import hmac
import json
from typing import Literal
from uuid import uuid4
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

DEFAULT_INSTITUTION_TIMEZONE = "Asia/Karachi"

SLOTS_PER_DAY = 20


class DayOfWeek(str, Enum):
    """Operating days of the academic week (Monday through Friday)."""

    MON = "MON"
    TUE = "TUE"
    WED = "WED"
    THU = "THU"
    FRI = "FRI"


DAY_ORDER: tuple[DayOfWeek, ...] = (
    DayOfWeek.MON,
    DayOfWeek.TUE,
    DayOfWeek.WED,
    DayOfWeek.THU,
    DayOfWeek.FRI,
)

JUMMA_BREAK_DAY = DayOfWeek.FRI
# Half-hour slots 10, 11, 12 represent 13:00-14:30 on Friday.
JUMMA_BREAK_SLOTS: frozenset[int] = frozenset({10, 11, 12})


class ResourceType(str, Enum):
    """Supported room and portable equipment resource categories."""

    LECTURE_HALL = "lecture_hall"
    COMPUTER_LAB = "computer_lab"
    SEMINAR_ROOM = "seminar_room"
    PROJECTOR = "projector"
    MICROPHONE = "microphone"
    PORTABLE_SPEAKER = "portable_speaker"
    COMPUTER_CART = "computer_cart"


class OperationType(str, Enum):
    """Supported schedule modification operations."""

    ADD = "ADD"
    UPDATE = "UPDATE"
    REPAIR = "REPAIR"
    GENERATE = "GENERATE"


class ProposalStatus(str, Enum):
    """Lifecycle states of a schedule change proposal."""

    PENDING = "PENDING"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    STALE = "STALE"


class TimeWindow(BaseModel):
    """A half-open daily slot window `[start_slot, end_slot)` within 08:00-18:00."""

    day: DayOfWeek
    start_slot: int = Field(ge=0, lt=SLOTS_PER_DAY)
    end_slot: int = Field(gt=0, le=SLOTS_PER_DAY)

    @model_validator(mode="after")
    def _validate_slot_order(self) -> "TimeWindow":
        """Ensure start_slot is strictly less than end_slot."""
        if self.start_slot >= self.end_slot:
            raise ValueError(
                f"start_slot ({self.start_slot}) must be less than end_slot ({self.end_slot})."
            )
        return self

    def contains_range(self, start_slot: int, end_slot: int) -> bool:
        """Return True if `[start_slot, end_slot)` fits completely inside this window."""
        return self.start_slot <= start_slot and end_slot <= self.end_slot


class EntityUnavailability(BaseModel):
    """Temporary unavailability windows for a specific person, resource, or group."""

    model_config = ConfigDict(extra="forbid")

    entity_id: str = Field(min_length=1)
    windows: list[TimeWindow] = Field(min_length=1)

    @field_validator("entity_id")
    @classmethod
    def _strip_entity_id(cls, value: str) -> str:
        """Reject whitespace-only entity identifiers."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("EntityUnavailability.entity_id cannot be empty or whitespace only.")
        return cleaned


class RepairProposalContext(BaseModel):
    """Persisted disruption and policy context used to re-validate a REPAIR proposal."""

    model_config = ConfigDict(extra="forbid")

    reason: str = Field(min_length=1)
    unavailable_people: list[EntityUnavailability] = Field(default_factory=list)
    unavailable_resources: list[EntityUnavailability] = Field(default_factory=list)
    unavailable_groups: list[EntityUnavailability] = Field(default_factory=list)
    explicit_affected_activity_ids: list[str] = Field(default_factory=list)
    resolved_affected_activity_ids: list[str] = Field(default_factory=list)
    allow_move_others: bool = False


class ActivityTimeRequirement(BaseModel):
    """An explicit mandatory day and/or start-slot requirement for one specific activity.

    Used by complete timetable generation so an administrator can pin individual
    activities ("the FYP seminar must be on Tuesday") without converting every
    soft preference in the catalog into a hard constraint.
    """

    model_config = ConfigDict(extra="forbid")

    activity_id: str = Field(min_length=1)
    required_days: list[DayOfWeek] = Field(default_factory=list)
    required_start_slots: list[int] = Field(default_factory=list)

    @field_validator("activity_id")
    @classmethod
    def _strip_activity_id(cls, value: str) -> str:
        """Reject whitespace-only activity identifiers."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError(
                "ActivityTimeRequirement.activity_id cannot be empty or whitespace only."
            )
        return cleaned

    @field_validator("required_start_slots")
    @classmethod
    def _validate_required_slots(cls, slots: list[int]) -> list[int]:
        """Ensure every mandatory start slot falls within operating hours."""
        for slot in slots:
            if not 0 <= slot < SLOTS_PER_DAY:
                raise ValueError(
                    f"required_start_slots values must be in [0, {SLOTS_PER_DAY - 1}], got {slot}."
                )
        return slots

    @model_validator(mode="after")
    def _require_at_least_one_constraint(self) -> "ActivityTimeRequirement":
        """Reject a requirement entry that constrains nothing at all."""
        if not self.required_days and not self.required_start_slots:
            raise ValueError(
                f"ActivityTimeRequirement for '{self.activity_id}' must specify at least one "
                "required_days or required_start_slots value."
            )
        return self


class GenerationProposalContext(BaseModel):
    """Persisted scope and policy context used to re-validate a GENERATE proposal."""

    model_config = ConfigDict(extra="forbid")

    reason: str = Field(min_length=1)
    group_ids: list[str] = Field(default_factory=list)
    replace_existing: bool = False
    required_activity_ids: list[str] = Field(default_factory=list)
    scoped_activity_ids: list[str] = Field(default_factory=list)
    locked_activity_ids: list[str] = Field(default_factory=list)
    activity_requirements: list[ActivityTimeRequirement] = Field(default_factory=list)

    def required_days_by_activity(self) -> dict[str, set["DayOfWeek"]]:
        """Return mandatory day constraints keyed by activity ID."""
        return {
            req.activity_id: set(req.required_days)
            for req in self.activity_requirements
            if req.required_days
        }

    def required_start_slots_by_activity(self) -> dict[str, set[int]]:
        """Return mandatory start-slot constraints keyed by activity ID."""
        return {
            req.activity_id: set(req.required_start_slots)
            for req in self.activity_requirements
            if req.required_start_slots
        }


class Person(BaseModel):
    """A faculty member or staff member assigned to activities."""

    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    role: str = Field(default="faculty", min_length=1)
    availability: list[TimeWindow] = Field(default_factory=list)
    preferred_days: list[DayOfWeek] = Field(default_factory=list)
    preferred_windows: list[TimeWindow] = Field(default_factory=list)


class Group(BaseModel):
    """A student cohort/section with a fixed headcount."""

    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    size: int = Field(gt=0)
    availability: list[TimeWindow] = Field(default_factory=list)


class Resource(BaseModel):
    """A schedulable room or instructional resource."""

    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    resource_type: ResourceType
    capacity: int = Field(gt=0)
    operating_hours: list[TimeWindow] = Field(default_factory=list)


class Activity(BaseModel):
    """A schedulable course session, lab, or seminar."""

    id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    person_id: str = Field(min_length=1)
    co_person_ids: list[str] = Field(default_factory=list)
    group_id: str = Field(min_length=1)
    duration_slots: int = Field(gt=0, le=SLOTS_PER_DAY)
    required_resource_type: ResourceType
    additional_resource_types: list[ResourceType] = Field(default_factory=list)
    preferred_days: list[DayOfWeek] = Field(default_factory=list)
    preferred_start_slots: list[int] = Field(default_factory=list)
    preferred_resource_ids: list[str] = Field(default_factory=list)
    preferred_additional_resource_ids: list[str] = Field(default_factory=list)

    @field_validator("preferred_start_slots")
    @classmethod
    def _validate_preferred_slots(cls, slots: list[int]) -> list[int]:
        """Ensure every preferred start slot falls within 0..19."""
        for slot in slots:
            if not 0 <= slot < SLOTS_PER_DAY:
                raise ValueError(
                    f"preferred_start_slots values must be in [0, {SLOTS_PER_DAY - 1}], got {slot}."
                )
        return slots

    @field_validator("co_person_ids")
    @classmethod
    def _validate_co_person_ids(cls, ids: list[str]) -> list[str]:
        """Strip, reject blank entries, and deduplicate co-instructor identifiers."""
        cleaned: list[str] = []
        seen: set[str] = set()
        for raw_id in ids:
            value = raw_id.strip()
            if not value:
                raise ValueError(
                    "co_person_ids cannot contain empty or whitespace-only identifiers."
                )
            if value in seen:
                continue
            seen.add(value)
            cleaned.append(value)
        return cleaned

    @model_validator(mode="after")
    def _validate_distinct_instructors(self) -> "Activity":
        """Reject a co-instructor list that repeats the primary person_id."""
        if self.person_id in self.co_person_ids:
            raise ValueError(
                f"Activity '{self.id}': co_person_ids must not repeat the primary "
                f"person_id '{self.person_id}'."
            )
        return self


def activity_instructor_ids(activity: Activity) -> list[str]:
    """Return every instructor assigned to an activity: [person_id, *co_person_ids].

    This is the single shared source of truth for "who teaches this activity". The
    solver, the independent deterministic validator, disruption detection, the diff
    engine, the scheduler service, the agent tools, and the UI view models all call
    it instead of reading `person_id` directly, so a co-instructor can never be
    silently dropped from a constraint, an availability check, or a report.

    For an activity with no co-instructors this returns `[person_id]`, so every
    caller keeps its original single-instructor behavior exactly.
    """
    instructor_ids: list[str] = [activity.person_id]
    seen: set[str] = {activity.person_id}
    for co_id in activity.co_person_ids:
        if co_id not in seen:
            seen.add(co_id)
            instructor_ids.append(co_id)
    return instructor_ids


class Assignment(BaseModel):
    """Concrete placement of an Activity on a day, slot interval, and Resource bundle."""

    activity_id: str = Field(min_length=1)
    day: DayOfWeek
    start_slot: int = Field(ge=0, lt=SLOTS_PER_DAY)
    end_slot: int = Field(gt=0, le=SLOTS_PER_DAY)
    resource_id: str = Field(min_length=1)
    additional_resource_ids: list[str] = Field(default_factory=list)

    @field_validator("additional_resource_ids")
    @classmethod
    def _validate_additional_ids_non_empty(cls, ids: list[str]) -> list[str]:
        """Ensure every additional resource ID is non-empty."""
        for res_id in ids:
            if not res_id:
                raise ValueError("additional_resource_ids cannot contain empty strings.")
        return ids

    @model_validator(mode="after")
    def _validate_slot_bounds_and_unique_resources(self) -> "Assignment":
        """Ensure 0 <= start_slot < end_slot <= 20 and no duplicate resources in one activity."""
        if self.start_slot >= self.end_slot:
            raise ValueError(
                f"start_slot ({self.start_slot}) must be less than end_slot ({self.end_slot})."
            )
        all_ids = self.all_resource_ids()
        if len(set(all_ids)) != len(all_ids):
            raise ValueError(
                f"Duplicate resource assignment detected in activity '{self.activity_id}': {all_ids}."
            )
        return self

    def all_resource_ids(self) -> list[str]:
        """Return primary room ID followed by all additional equipment IDs."""
        return [self.resource_id, *self.additional_resource_ids]

    def placement_signature(self) -> tuple[DayOfWeek, int, int, str, tuple[str, ...]]:
        """Return comparable placement tuple covering day, slots, primary room, and equipment."""
        return (
            self.day,
            self.start_slot,
            self.end_slot,
            self.resource_id,
            tuple(self.additional_resource_ids),
        )


def _ensure_unique_ids(items: list[Person] | list[Group] | list[Resource] | list[Activity], label: str) -> None:
    """Validate that all entity IDs in a collection are unique."""
    seen: set[str] = set()
    for item in items:
        if item.id in seen:
            raise ValueError(f"Duplicate {label} id '{item.id}' in ScheduleState.")
        seen.add(item.id)


class ScheduleState(BaseModel):
    """Complete snapshot of entities and assignments at a specific schedule revision."""

    revision_number: int = Field(default=1, ge=1)
    timezone: str = Field(default=DEFAULT_INSTITUTION_TIMEZONE, min_length=1)
    people: list[Person] = Field(default_factory=list)
    groups: list[Group] = Field(default_factory=list)
    resources: list[Resource] = Field(default_factory=list)
    activities: list[Activity] = Field(default_factory=list)
    assignments: list[Assignment] = Field(default_factory=list)
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @field_validator("timezone")
    @classmethod
    def _validate_iana_timezone(cls, value: str) -> str:
        """Ensure timezone is a valid IANA timezone identifier loadable via ZoneInfo."""
        cleaned = value.strip()
        try:
            ZoneInfo(cleaned)
        except ZoneInfoNotFoundError as exc:
            raise ValueError(f"Unknown IANA timezone identifier: '{value}'.") from exc
        return cleaned

    def to_institution_timezone(self, dt: datetime) -> datetime:
        """Convert an aware datetime into the institution's configured IANA timezone."""
        return dt.astimezone(ZoneInfo(self.timezone))

    @model_validator(mode="after")
    def _validate_unique_collections(self) -> "ScheduleState":
        """Prevent duplicate entity or assignment identifiers in a state snapshot."""
        _ensure_unique_ids(self.people, "person")
        _ensure_unique_ids(self.groups, "group")
        _ensure_unique_ids(self.resources, "resource")
        _ensure_unique_ids(self.activities, "activity")

        seen_assignments: set[str] = set()
        for assignment in self.assignments:
            if assignment.activity_id in seen_assignments:
                raise ValueError(
                    f"Duplicate assignment for activity_id '{assignment.activity_id}'."
                )
            seen_assignments.add(assignment.activity_id)
        return self


def institution_default_operating_windows() -> list[TimeWindow]:
    """Return the institution's configured operating window: Mon-Fri 08:00-18:00,
    excluding the department-wide Friday 13:00-14:30 Jummah prayer break.

    This is the ONLY sanctioned default availability in the system and it is defined
    exactly once, here. It is never applied to a new person or group automatically:
    a caller must opt in explicitly, so missing availability is always either a
    deliberate institutional choice or a question put back to the user.
    """
    windows: list[TimeWindow] = []
    jummah_start = min(JUMMA_BREAK_SLOTS)
    jummah_end = max(JUMMA_BREAK_SLOTS) + 1
    for day in DAY_ORDER:
        if day != JUMMA_BREAK_DAY:
            windows.append(TimeWindow(day=day, start_slot=0, end_slot=SLOTS_PER_DAY))
            continue
        windows.append(TimeWindow(day=day, start_slot=0, end_slot=jummah_start))
        windows.append(TimeWindow(day=day, start_slot=jummah_end, end_slot=SLOTS_PER_DAY))
    return windows


class CatalogAdditions(BaseModel):
    """The new catalog records a single proposal is authorized to introduce.

    These are fully validated domain models, never drafts: Python has already
    resolved every client_ref and generated every stable ID by the time a
    CatalogAdditions is built. It is persisted on the proposal and fingerprinted,
    so the independent validator and the repository can both confirm the candidate
    state adds exactly these records and nothing else.

    Resources are deliberately absent. A proposal may introduce instructors and
    student groups; it may never invent rooms or equipment.
    """

    model_config = ConfigDict(extra="forbid")

    people: list[Person] = Field(default_factory=list)
    groups: list[Group] = Field(default_factory=list)

    @property
    def is_empty(self) -> bool:
        """Return True when this proposal introduces no new catalog records."""
        return not self.people and not self.groups

    def person_ids(self) -> set[str]:
        """Return the IDs of every newly introduced person."""
        return {person.id for person in self.people}

    def group_ids(self) -> set[str]:
        """Return the IDs of every newly introduced student group."""
        return {group.id for group in self.groups}


class ScheduleDiffItem(BaseModel):
    """Human-readable change record for a single activity in a proposal."""

    activity_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    change_type: Literal["ADDED", "MODIFIED", "MOVED", "UNCHANGED", "REMOVED"]
    person_id: str = ""
    person_name: str = ""
    co_person_ids: list[str] = Field(default_factory=list)
    co_person_names: list[str] = Field(default_factory=list)
    group_id: str = ""
    group_name: str = ""
    day_time: str = ""
    primary_resource_name: str = ""
    additional_resource_names: list[str] = Field(default_factory=list)
    changed_fields: list[str] = Field(default_factory=list)
    day_time_changed: bool = False
    primary_resource_changed: bool = False
    additional_resources_changed: bool = False
    affected_by_disruption: bool = False
    previous_assignment: Assignment | None = None
    new_assignment: Assignment | None = None
    summary: str = ""


class ScheduleProposal(BaseModel):
    """Proposed schedule change pending human review against a specific base revision."""

    proposal_id: str = Field(default_factory=lambda: f"prop_{uuid4().hex[:12]}")
    base_revision: int = Field(ge=1)
    operation: OperationType
    summary: str = Field(min_length=1)
    proposed_state: ScheduleState
    diffs: list[ScheduleDiffItem] = Field(default_factory=list)
    moved_activity_ids: list[str] = Field(default_factory=list)
    affected_activity_ids: list[str] = Field(default_factory=list)
    repair_context: RepairProposalContext | None = Field(default=None)
    generation_context: GenerationProposalContext | None = Field(default=None)
    catalog_additions: CatalogAdditions | None = Field(default=None)
    solver_status: str = Field(min_length=1)
    solver_message: str = ""
    solve_time_ms: float = 0.0
    validation_passed: bool = True
    validation_errors: list[str] = Field(default_factory=list)
    validated_state_hash: str | None = Field(default=None)
    validated_context_hash: str | None = Field(default=None)
    status: ProposalStatus = ProposalStatus.PENDING
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    resolved_at: datetime | None = None

    @property
    def moved_existing_count(self) -> int:
        """Return count of existing baseline activities whose placement changed."""
        return len(self.moved_activity_ids)

    @property
    def moved_affected_activity_ids(self) -> list[str]:
        """Return moved activities that were directly impacted by disruption."""
        affected_set = set(self.affected_activity_ids)
        return [aid for aid in self.moved_activity_ids if aid in affected_set]

    @property
    def moved_unaffected_activity_ids(self) -> list[str]:
        """Return moved baseline activities that were not directly affected by disruption."""
        affected_set = set(self.affected_activity_ids)
        return [aid for aid in self.moved_activity_ids if aid not in affected_set]

    @property
    def moved_unaffected_count(self) -> int:
        """Return count of moved unaffected baseline activities."""
        return len(self.moved_unaffected_activity_ids)

    @property
    def moved_non_target_count(self) -> int:
        """Return count of moved non-target / unaffected baseline activities."""
        if self.operation == OperationType.REPAIR:
            return len(self.moved_unaffected_activity_ids)
        return len(self.moved_activity_ids)


class ChangeHistoryEntry(BaseModel):
    """Immutable audit log entry recorded when a schedule revision is initialized or committed."""

    revision_number: int = Field(ge=1)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    operation: OperationType | Literal["SEED", "RESET", "MIGRATE"]
    actor: str = Field(default="system", min_length=1)
    summary: str = Field(min_length=1)
    proposal_id: str | None = None
    moved_activity_ids: list[str] = Field(default_factory=list)


def is_primary_resource_compatible(
    resource: Resource,
    required_type: ResourceType,
    group_size: int,
) -> bool:
    """Return True if a primary resource matches required type and accommodates group size."""
    return resource.resource_type == required_type and resource.capacity >= group_size


def is_additional_resource_compatible(
    resource: Resource,
    additional_types: Sequence[ResourceType],
) -> bool:
    """Return True if an additional resource matches at least one requested equipment type."""
    return resource.resource_type in additional_types


def filter_compatible_primary_preferences(
    preferred_resource_ids: Sequence[str],
    resources_by_id: Mapping[str, Resource],
    required_type: ResourceType,
    group_size: int,
) -> list[str]:
    """Keep primary room preference IDs that exist and match required type and capacity."""
    kept: list[str] = []
    seen: set[str] = set()
    for res_id in preferred_resource_ids:
        if res_id in seen:
            continue
        res = resources_by_id.get(res_id)
        if res is not None and is_primary_resource_compatible(res, required_type, group_size):
            kept.append(res_id)
            seen.add(res_id)
    return kept


def filter_compatible_additional_preferences(
    preferred_additional_resource_ids: Sequence[str],
    resources_by_id: Mapping[str, Resource],
    additional_types: Sequence[ResourceType],
) -> list[str]:
    """Keep additional resource preference IDs that exist and match requested types."""
    kept: list[str] = []
    seen: set[str] = set()
    for res_id in preferred_additional_resource_ids:
        if res_id in seen:
            continue
        res = resources_by_id.get(res_id)
        if res is not None and is_additional_resource_compatible(res, additional_types):
            kept.append(res_id)
            seen.add(res_id)
    return kept


def resolve_updated_preferences(
    base_activity: Activity,
    *,
    target_group_id: str,
    target_group_size: int,
    target_required_type: ResourceType,
    target_additional_types: Sequence[ResourceType],
    requested_preferred_primary: Sequence[str] | None,
    requested_preferred_additional: Sequence[str] | None,
    resources_by_id: Mapping[str, Resource],
) -> tuple[list[str], list[str]]:
    """Resolve effective resource preference lists after an UPDATE.

    Explicitly supplied lists are preserved verbatim so callers validate them strictly.
    Omitted (None) lists retain existing entries unless their governing compatibility
    field changed, in which case incompatible prior preferences are filtered out.
    """
    if requested_preferred_primary is not None:
        primary_prefs = list(requested_preferred_primary)
    elif (
        target_required_type != base_activity.required_resource_type
        or target_group_id != base_activity.group_id
    ):
        primary_prefs = filter_compatible_primary_preferences(
            base_activity.preferred_resource_ids,
            resources_by_id,
            target_required_type,
            target_group_size,
        )
    else:
        primary_prefs = list(base_activity.preferred_resource_ids)

    if requested_preferred_additional is not None:
        additional_prefs = list(requested_preferred_additional)
    elif list(target_additional_types) != list(base_activity.additional_resource_types):
        additional_prefs = filter_compatible_additional_preferences(
            base_activity.preferred_additional_resource_ids,
            resources_by_id,
            target_additional_types,
        )
    else:
        additional_prefs = list(base_activity.preferred_additional_resource_ids)

    return primary_prefs, additional_prefs


def _compute_canonical_model_hash(model: BaseModel) -> str:
    """Return a deterministic SHA-256 hex digest of a Pydantic model via canonical JSON."""
    canonical_payload = json.dumps(
        model.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(canonical_payload.encode("utf-8")).hexdigest()


def compute_schedule_state_fingerprint(state: ScheduleState) -> str:
    """Return a deterministic SHA-256 hex fingerprint of a serialized ScheduleState."""
    return _compute_canonical_model_hash(state)


def compute_repair_context_fingerprint(context: RepairProposalContext) -> str:
    """Return a deterministic SHA-256 hex fingerprint of a serialized RepairProposalContext."""
    return _compute_canonical_model_hash(context)


def compute_generation_context_fingerprint(context: GenerationProposalContext) -> str:
    """Return a deterministic SHA-256 hex fingerprint of a serialized GenerationProposalContext."""
    return _compute_canonical_model_hash(context)


def compute_catalog_additions_fingerprint(additions: CatalogAdditions) -> str:
    """Return a deterministic SHA-256 hex fingerprint of a serialized CatalogAdditions."""
    return _compute_canonical_model_hash(additions)


def verify_sha256_fingerprint(stored_hash: str | None, expected_hash: str) -> bool:
    """Verify a stored non-empty SHA-256 hex digest matches expected_hash in constant time."""
    if not stored_hash or not stored_hash.strip():
        return False
    return hmac.compare_digest(
        stored_hash.encode("utf-8"),
        expected_hash.encode("utf-8"),
    )
