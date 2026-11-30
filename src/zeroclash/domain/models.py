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
    """Days an institution may operate on (Monday through Saturday).

    Saturday exists because many Pakistani colleges teach a six-day week. Whether a
    given day is actually schedulable is decided by `InstitutionProfile.working_days`,
    never by this enum: the default profile is Monday-Friday, so adding SAT here does
    not make Saturday schedulable for any existing institution.
    """

    MON = "MON"
    TUE = "TUE"
    WED = "WED"
    THU = "THU"
    FRI = "FRI"
    SAT = "SAT"


DAY_ORDER: tuple[DayOfWeek, ...] = (
    DayOfWeek.MON,
    DayOfWeek.TUE,
    DayOfWeek.WED,
    DayOfWeek.THU,
    DayOfWeek.FRI,
    DayOfWeek.SAT,
)

# The working week an institution gets unless its profile says otherwise. This is the
# pre-existing ZeroClash behavior, so an old record that carries no profile keeps a
# Monday-Friday week exactly as before.
DEFAULT_WORKING_DAYS: tuple[DayOfWeek, ...] = (
    DayOfWeek.MON,
    DayOfWeek.TUE,
    DayOfWeek.WED,
    DayOfWeek.THU,
    DayOfWeek.FRI,
)

JUMMA_BREAK_DAY = DayOfWeek.FRI
# Half-hour slots 10, 11, 12 represent 13:00-14:30 on Friday.
JUMMA_BREAK_SLOTS: frozenset[int] = frozenset({10, 11, 12})

JUMMA_BREAK_NAME = "Jummah prayer break"

SLOT_MINUTES = 30
DAY_OPENS_AT_MINUTES = 8 * 60  # Slot 0 starts at 08:00.


def slot_to_clock(slot: int) -> str:
    """Render a slot index as a 24-hour HH:MM clock label on the fixed half-hour grid."""
    total = DAY_OPENS_AT_MINUTES + slot * SLOT_MINUTES
    return f"{total // 60:02d}:{total % 60:02d}"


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


class InstitutionType(str, Enum):
    """The kind of education institution a workspace represents."""

    COLLEGE = "college"
    UNIVERSITY = "university"


class BreakWindow(BaseModel):
    """A named, non-schedulable window `[start_slot, end_slot)` on one day.

    Every break declared here is enforced as a HARD constraint by both the OR-Tools
    solver and the independent deterministic validator. Nothing may be configured as a
    break unless both enforce it.
    """

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    day: DayOfWeek
    start_slot: int = Field(ge=0, lt=SLOTS_PER_DAY)
    end_slot: int = Field(gt=0, le=SLOTS_PER_DAY)

    @field_validator("name")
    @classmethod
    def _strip_name(cls, value: str) -> str:
        """Reject whitespace-only break names."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("BreakWindow.name cannot be empty or whitespace only.")
        return cleaned

    @model_validator(mode="after")
    def _validate_slot_order(self) -> "BreakWindow":
        """Ensure start_slot is strictly less than end_slot."""
        if self.start_slot >= self.end_slot:
            raise ValueError(
                f"Break '{self.name}': start_slot ({self.start_slot}) must be less than "
                f"end_slot ({self.end_slot})."
            )
        return self

    def slot_indices(self) -> range:
        """Return the slot indices this break occupies."""
        return range(self.start_slot, self.end_slot)

    def overlaps(self, day: DayOfWeek, start_slot: int, end_slot: int) -> bool:
        """Return True when `[start_slot, end_slot)` on `day` intersects this break."""
        if day != self.day:
            return False
        return start_slot < self.end_slot and self.start_slot < end_slot

    def clock_label(self) -> str:
        """Return a human-readable clock range for this break."""
        return f"{slot_to_clock(self.start_slot)}-{slot_to_clock(self.end_slot)}"


def jummah_break_window() -> BreakWindow:
    """Return the department-wide Friday 13:00-14:30 Jummah prayer break."""
    return BreakWindow(
        name=JUMMA_BREAK_NAME,
        day=JUMMA_BREAK_DAY,
        start_slot=min(JUMMA_BREAK_SLOTS),
        end_slot=max(JUMMA_BREAK_SLOTS) + 1,
    )


class InstitutionProfile(BaseModel):
    """The scheduling configuration of ONE education institution (college or university).

    Only settings that both the OR-Tools solver and the independent deterministic
    validator enforce are configurable here. The underlying time grid is deliberately
    NOT configurable: slots are fixed half-hours and slot 0 is fixed at 08:00, so a
    stored record can never mean two different wall-clock things. What IS configurable
    is the working week, the daily operating window within the grid, and the named
    break windows, and all three are enforced as hard constraints on both sides.

    `default_period_slots` is an administrative default used when expanding subject
    requirements into activities; it is enforced through each activity's
    `duration_slots`, not as a separate constraint.
    """

    model_config = ConfigDict(extra="forbid")

    name: str = Field(default="Computer Science Department", min_length=1)
    institution_type: InstitutionType = InstitutionType.UNIVERSITY
    timezone: str = Field(default=DEFAULT_INSTITUTION_TIMEZONE, min_length=1)
    working_days: list[DayOfWeek] = Field(
        default_factory=lambda: list(DEFAULT_WORKING_DAYS), min_length=1
    )
    day_start_slot: int = Field(default=0, ge=0, lt=SLOTS_PER_DAY)
    day_end_slot: int = Field(default=SLOTS_PER_DAY, gt=0, le=SLOTS_PER_DAY)
    default_period_slots: int = Field(default=2, gt=0, le=SLOTS_PER_DAY)
    breaks: list[BreakWindow] = Field(default_factory=lambda: [jummah_break_window()])

    @field_validator("name")
    @classmethod
    def _strip_name(cls, value: str) -> str:
        """Reject whitespace-only institution names."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("InstitutionProfile.name cannot be empty or whitespace only.")
        return cleaned

    @field_validator("timezone")
    @classmethod
    def _validate_iana_timezone(cls, value: str) -> str:
        """Ensure the declared institution timezone is a loadable IANA identifier."""
        cleaned = value.strip()
        try:
            ZoneInfo(cleaned)
        except ZoneInfoNotFoundError as exc:
            raise ValueError(f"Unknown IANA timezone identifier: '{value}'.") from exc
        return cleaned

    @field_validator("working_days")
    @classmethod
    def _normalize_working_days(cls, days: list[DayOfWeek]) -> list[DayOfWeek]:
        """Deduplicate working days and store them in canonical Monday-first order."""
        chosen = set(days)
        if not chosen:
            raise ValueError("InstitutionProfile.working_days must list at least one day.")
        return [day for day in DAY_ORDER if day in chosen]

    @model_validator(mode="after")
    def _validate_operating_window(self) -> "InstitutionProfile":
        """Ensure the operating window is non-empty and every break is usable."""
        if self.day_start_slot >= self.day_end_slot:
            raise ValueError(
                f"Institution '{self.name}': day_start_slot ({self.day_start_slot}) must be "
                f"less than day_end_slot ({self.day_end_slot})."
            )
        if self.default_period_slots > self.day_end_slot - self.day_start_slot:
            raise ValueError(
                f"Institution '{self.name}': default_period_slots "
                f"({self.default_period_slots}) does not fit inside the daily operating "
                f"window of {self.day_end_slot - self.day_start_slot} slot(s)."
            )
        seen: set[tuple[str, DayOfWeek, int, int]] = set()
        for brk in self.breaks:
            key = (brk.name, brk.day, brk.start_slot, brk.end_slot)
            if key in seen:
                raise ValueError(
                    f"Institution '{self.name}': duplicate break '{brk.name}' on "
                    f"{brk.day.value} {brk.clock_label()}."
                )
            seen.add(key)
        for day in self.working_days:
            if not self.open_slots_for_day(day):
                raise ValueError(
                    f"Institution '{self.name}': working day {day.value} has no schedulable "
                    "slot left once the operating window and break windows are applied."
                )
        return self

    def is_working_day(self, day: DayOfWeek) -> bool:
        """Return True when the institution operates on `day`."""
        return day in self.working_days

    def breaks_for_day(self, day: DayOfWeek) -> list[BreakWindow]:
        """Return every declared break window falling on `day`."""
        return [brk for brk in self.breaks if brk.day == day]

    def blocking_break(
        self, day: DayOfWeek, start_slot: int, end_slot: int
    ) -> BreakWindow | None:
        """Return the first break window that `[start_slot, end_slot)` on `day` violates."""
        for brk in self.breaks:
            if brk.overlaps(day, start_slot, end_slot):
                return brk
        return None

    def open_slots_for_day(self, day: DayOfWeek) -> list[int]:
        """Return every schedulable slot index on `day`, or [] when `day` is not worked."""
        if not self.is_working_day(day):
            return []
        blocked: set[int] = set()
        for brk in self.breaks_for_day(day):
            blocked.update(brk.slot_indices())
        return [
            slot
            for slot in range(self.day_start_slot, self.day_end_slot)
            if slot not in blocked
        ]

    def permits_placement(self, day: DayOfWeek, start_slot: int, duration_slots: int) -> bool:
        """Return True when a `duration_slots` session can legally start at `start_slot`."""
        end_slot = start_slot + duration_slots
        if not self.is_working_day(day):
            return False
        if start_slot < self.day_start_slot or end_slot > self.day_end_slot:
            return False
        return self.blocking_break(day, start_slot, end_slot) is None

    def operating_windows(self) -> list[TimeWindow]:
        """Return maximal contiguous schedulable windows across the whole working week.

        This is the institution's own configured availability: working days only, inside
        the daily operating window, with every declared break removed. It is the single
        sanctioned default availability for a newly created person or student group.
        """
        windows: list[TimeWindow] = []
        for day in self.working_days:
            open_slots = self.open_slots_for_day(day)
            run_start: int | None = None
            previous: int | None = None
            for slot in open_slots:
                if run_start is None:
                    run_start = slot
                elif previous is not None and slot != previous + 1:
                    windows.append(
                        TimeWindow(day=day, start_slot=run_start, end_slot=previous + 1)
                    )
                    run_start = slot
                previous = slot
            if run_start is not None and previous is not None:
                windows.append(TimeWindow(day=day, start_slot=run_start, end_slot=previous + 1))
        return windows

    def describe(self) -> str:
        """Return a one-line human-readable summary of this institution's configuration."""
        days = "/".join(day.value for day in self.working_days)
        breaks = (
            ", ".join(f"{b.name} {b.day.value} {b.clock_label()}" for b in self.breaks)
            or "none"
        )
        return (
            f"{self.name} ({self.institution_type.value}), {self.timezone}, {days}, "
            f"{slot_to_clock(self.day_start_slot)}-{slot_to_clock(self.day_end_slot)}, "
            f"breaks: {breaks}"
        )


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


class InstructorSubstitution(BaseModel):
    """One authorized replacement of an activity's lead instructor during a repair.

    A repair may normally not change an activity's definition at all. A substitution is
    the single narrowly scoped exception, and it is authorized by exactly one thing: the
    replacement appears in the `instructor_ids` pool of the activity's own
    `SubjectRequirement`, which an administrator filled in explicitly.
    `subject_requirement_id` records which authorization was relied on, so the
    independent validator can re-derive it without trusting the proposal.
    """

    model_config = ConfigDict(extra="forbid")

    activity_id: str = Field(min_length=1)
    from_person_id: str = Field(min_length=1)
    to_person_id: str = Field(min_length=1)
    subject_requirement_id: str = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_distinct_people(self) -> "InstructorSubstitution":
        """A substitution must actually change who is teaching."""
        if self.from_person_id == self.to_person_id:
            raise ValueError(
                f"Substitution for activity '{self.activity_id}' names "
                f"'{self.from_person_id}' as both the absent and the replacement "
                "instructor."
            )
        return self

    def describe(self) -> str:
        """Return a short human-readable description of this substitution."""
        return (
            f"{self.activity_id}: {self.from_person_id} -> {self.to_person_id} "
            f"(authorized by {self.subject_requirement_id})"
        )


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
    authorized_substitutions: list[InstructorSubstitution] = Field(default_factory=list)
    strategy: Literal[
        "SUBSTITUTE_INSTRUCTOR", "RESCHEDULE_AFFECTED", "RESCHEDULE_WITH_DISPLACEMENT"
    ] = "RESCHEDULE_AFFECTED"

    @model_validator(mode="after")
    def _validate_one_substitution_per_activity(self) -> "RepairProposalContext":
        """Two substitutions for one activity would make the authorized change ambiguous."""
        seen: set[str] = set()
        for substitution in self.authorized_substitutions:
            if substitution.activity_id in seen:
                raise ValueError(
                    f"Two substitutions are authorized for activity "
                    f"'{substitution.activity_id}'; only one lead instructor change per "
                    "activity is possible."
                )
            seen.add(substitution.activity_id)
        return self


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
    # Weekly teaching limit in half-hour slots. None means "not recorded", never
    # "unlimited": a recorded limit is a hard constraint, and a missing one means
    # workload cannot be confirmed for an automatic substitution.
    max_weekly_slots: int | None = Field(default=None, gt=0)


class Group(BaseModel):
    """A generic academic cohort/section with a fixed headcount.

    One model serves colleges and universities. The academic metadata fields are all
    optional and default to empty, so every record written before the Education
    expansion loads unchanged and keeps behaving exactly as before. They are
    descriptive only: no scheduling constraint is derived from them, so they can never
    make the solver and the validator disagree.

    College:    program="ICS", academic_level="First Year",  section="A"
    University: department="Computer Science", program="BSCS",
                academic_level="Semester 1", section="A"
    """

    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    size: int = Field(gt=0)
    availability: list[TimeWindow] = Field(default_factory=list)
    department: str = ""
    program: str = ""
    academic_level: str = ""
    section: str = ""

    @field_validator("department", "program", "academic_level", "section")
    @classmethod
    def _strip_academic_metadata(cls, value: str) -> str:
        """Normalize optional academic metadata, treating whitespace as unset."""
        return value.strip()

    def academic_path(self) -> str:
        """Return a readable academic path such as 'Computer Science / BSCS / Semester 1 / A'."""
        parts = [
            part
            for part in (self.department, self.program, self.academic_level, self.section)
            if part
        ]
        return " / ".join(parts)


class Resource(BaseModel):
    """A schedulable room or instructional resource."""

    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    resource_type: ResourceType
    capacity: int = Field(gt=0)
    operating_hours: list[TimeWindow] = Field(default_factory=list)


class SubjectRequirement(BaseModel):
    """A weekly teaching requirement: one subject taught to one section N times a week.

    This is the smallest honest representation of "BSCS Semester 1 Section A needs
    Programming Fundamentals three times a week, 60 minutes each, in a lecture hall,
    and Dr. Ayesha or Mr. Usman may lead it". It is NOT a schedule: an expansion layer
    turns it into `sessions_per_week` separate `Activity` records, and the existing
    OR-Tools engine places them. No second solver exists.

    `instructor_ids` is the explicitly administrator-authorized pool of people who may
    LEAD this subject, in preference order; `instructor_ids[0]` is the default lead.
    Nothing is inferred: ZeroClash never invents a teaching qualification, so if no
    instructor is authorized for a subject the workflow asks instead of guessing.

    `co_instructor_ids` are people who attend EVERY session alongside the lead
    (genuine co-teaching), and are disjoint from the eligible-lead pool.

    Being in `instructor_ids` makes someone ELIGIBLE; it does not by itself let ZeroClash
    swap them in without asking. `allow_automatic_substitution` is the institution's
    explicit grant for that, and it defaults to False so silence never grants it.
    """

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    subject: str = Field(min_length=1)
    group_id: str = Field(min_length=1)
    instructor_ids: list[str] = Field(min_length=1)
    co_instructor_ids: list[str] = Field(default_factory=list)
    sessions_per_week: int = Field(default=1, gt=0, le=SLOTS_PER_DAY)
    duration_slots: int = Field(gt=0, le=SLOTS_PER_DAY)
    required_resource_type: ResourceType
    additional_resource_types: list[ResourceType] = Field(default_factory=list)
    preferred_days: list[DayOfWeek] = Field(default_factory=list)
    preferred_start_slots: list[int] = Field(default_factory=list)
    preferred_resource_ids: list[str] = Field(default_factory=list)
    allow_automatic_substitution: bool = False

    @field_validator("id", "subject", "group_id")
    @classmethod
    def _strip_required_text(cls, value: str) -> str:
        """Reject whitespace-only identifiers and subject names."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError(
                "SubjectRequirement id, subject, and group_id cannot be empty or "
                "whitespace only."
            )
        return cleaned

    @field_validator("instructor_ids", "co_instructor_ids")
    @classmethod
    def _clean_instructor_ids(cls, ids: list[str]) -> list[str]:
        """Strip, reject blanks, and deduplicate instructor identifiers."""
        cleaned: list[str] = []
        seen: set[str] = set()
        for raw_id in ids:
            value = raw_id.strip()
            if not value:
                raise ValueError(
                    "SubjectRequirement instructor identifiers cannot be empty or "
                    "whitespace only."
                )
            if value in seen:
                continue
            seen.add(value)
            cleaned.append(value)
        return cleaned

    @field_validator("preferred_start_slots")
    @classmethod
    def _validate_preferred_slots(cls, slots: list[int]) -> list[int]:
        """Ensure every preferred start slot falls within the fixed daily grid."""
        for slot in slots:
            if not 0 <= slot < SLOTS_PER_DAY:
                raise ValueError(
                    f"preferred_start_slots values must be in [0, {SLOTS_PER_DAY - 1}], "
                    f"got {slot}."
                )
        return slots

    @model_validator(mode="after")
    def _validate_instructor_pools(self) -> "SubjectRequirement":
        """Require an authorized lead and keep co-teachers disjoint from the lead pool."""
        if not self.instructor_ids:
            raise ValueError(
                f"Subject requirement '{self.id}' ({self.subject}) has no authorized "
                "instructor. ZeroClash does not infer teaching qualifications: assign at "
                "least one instructor explicitly."
            )
        overlap = sorted(set(self.instructor_ids) & set(self.co_instructor_ids))
        if overlap:
            raise ValueError(
                f"Subject requirement '{self.id}': {overlap} appear as both an eligible "
                "lead instructor and a permanent co-instructor; choose one role."
            )
        return self

    @property
    def lead_instructor_id(self) -> str:
        """Return the default lead instructor for sessions of this subject."""
        return self.instructor_ids[0]

    def eligible_lead_ids(self) -> list[str]:
        """Return every instructor explicitly authorized to lead this subject."""
        return list(self.instructor_ids)

    def total_slots_per_week(self) -> int:
        """Return the total slot demand this requirement places on the week."""
        return self.sessions_per_week * self.duration_slots


class Activity(BaseModel):
    """A schedulable course session, lab, or seminar."""

    id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    person_id: str = Field(min_length=1)
    co_person_ids: list[str] = Field(default_factory=list)
    group_id: str = Field(min_length=1)
    subject_requirement_id: str | None = Field(default=None, min_length=1)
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


def _slug(text: str, fallback: str) -> str:
    """Return a short lowercase slug suitable for building deterministic entity IDs."""
    cleaned = "".join(ch.lower() if ch.isalnum() else "_" for ch in text.strip())
    collapsed = "_".join(part for part in cleaned.split("_") if part)
    return collapsed[:28] or fallback


def expand_subject_requirements(
    requirements: Sequence[SubjectRequirement],
    *,
    groups_by_id: Mapping[str, Group] | None = None,
    existing_activity_ids: Sequence[str] | None = None,
) -> list[Activity]:
    """Expand weekly teaching requirements into individual schedulable activities.

    This is the minimal teaching-requirement expansion layer: a requirement asking for
    three sessions a week becomes three separate `Activity` records, which the existing
    OR-Tools CP-SAT engine then places independently. The solver is not duplicated and
    no placement decision is made here.

    IDs are deterministic (`act_<group>_<subject>_s<n>`) so a regenerated workspace is
    reproducible, and are suffixed only if they would collide with an existing ID.
    """
    taken: set[str] = set(existing_activity_ids or ())
    expanded: list[Activity] = []
    for requirement in requirements:
        group = (groups_by_id or {}).get(requirement.group_id)
        group_slug = _slug(group.name if group else requirement.group_id, "grp")
        subject_slug = _slug(requirement.subject, "subject")
        for session_number in range(1, requirement.sessions_per_week + 1):
            base_id = f"act_{group_slug}_{subject_slug}_s{session_number}"
            activity_id = base_id
            suffix = 2
            while activity_id in taken:
                activity_id = f"{base_id}_{suffix}"
                suffix += 1
            taken.add(activity_id)
            title = requirement.subject
            if requirement.sessions_per_week > 1:
                title = f"{requirement.subject} (Session {session_number})"
            expanded.append(
                Activity(
                    id=activity_id,
                    title=title,
                    person_id=requirement.lead_instructor_id,
                    co_person_ids=list(requirement.co_instructor_ids),
                    group_id=requirement.group_id,
                    subject_requirement_id=requirement.id,
                    duration_slots=requirement.duration_slots,
                    required_resource_type=requirement.required_resource_type,
                    additional_resource_types=list(requirement.additional_resource_types),
                    preferred_days=list(requirement.preferred_days),
                    preferred_start_slots=list(requirement.preferred_start_slots),
                    preferred_resource_ids=list(requirement.preferred_resource_ids),
                )
            )
    return expanded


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


def _ensure_unique_ids(
    items: list[Person]
    | list[Group]
    | list[Resource]
    | list[Activity]
    | list[SubjectRequirement],
    label: str,
) -> None:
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
    profile: InstitutionProfile = Field(default_factory=InstitutionProfile)
    people: list[Person] = Field(default_factory=list)
    groups: list[Group] = Field(default_factory=list)
    resources: list[Resource] = Field(default_factory=list)
    subject_requirements: list[SubjectRequirement] = Field(default_factory=list)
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
        _ensure_unique_ids(self.subject_requirements, "subject requirement")
        _ensure_unique_ids(self.activities, "activity")

        seen_assignments: set[str] = set()
        for assignment in self.assignments:
            if assignment.activity_id in seen_assignments:
                raise ValueError(
                    f"Duplicate assignment for activity_id '{assignment.activity_id}'."
                )
            seen_assignments.add(assignment.activity_id)
        return self


def institution_default_operating_windows(
    profile: InstitutionProfile | None = None,
) -> list[TimeWindow]:
    """Return the institution's own configured operating windows.

    With no profile this is the historical ZeroClash default: Mon-Fri 08:00-18:00
    excluding the Friday 13:00-14:30 Jummah prayer break. With a profile it is that
    institution's working days, daily operating window, and declared breaks.

    This is the ONLY sanctioned default availability in the system and it is derived
    from the institution's own configuration, never invented. It is never applied to a
    new person or group automatically: a caller must opt in explicitly, so missing
    availability is always either a deliberate institutional choice or a question put
    back to the user.
    """
    return (profile or InstitutionProfile()).operating_windows()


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
    operation: OperationType | Literal["SEED", "RESET", "MIGRATE", "WORKSPACE"]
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


def weekly_teaching_load(activities: Sequence[Activity]) -> dict[str, int]:
    """Return each instructor's total weekly teaching slots, co-teaching included."""
    load: dict[str, int] = {}
    for activity in activities:
        for instructor_id in activity_instructor_ids(activity):
            load[instructor_id] = load.get(instructor_id, 0) + activity.duration_slots
    return load


def workload_violations(
    people: Sequence[Person], activities: Sequence[Activity]
) -> list[str]:
    """Describe every instructor whose recorded weekly limit would be exceeded."""
    load = weekly_teaching_load(activities)
    return [
        f"Instructor '{person.name}' would teach {load[person.id]} slot(s) per week, "
        f"above their recorded weekly limit of {person.max_weekly_slots}."
        for person in people
        if person.max_weekly_slots is not None
        and load.get(person.id, 0) > person.max_weekly_slots
    ]


def compute_institution_profile_fingerprint(profile: InstitutionProfile) -> str:
    """Return a deterministic SHA-256 hex fingerprint of a serialized InstitutionProfile."""
    return _compute_canonical_model_hash(profile)


def verify_sha256_fingerprint(stored_hash: str | None, expected_hash: str) -> bool:
    """Verify a stored non-empty SHA-256 hex digest matches expected_hash in constant time."""
    if not stored_hash or not stored_hash.strip():
        return False
    return hmac.compare_digest(
        stored_hash.encode("utf-8"),
        expected_hash.encode("utf-8"),
    )
