"""Structured Pydantic v2 request models for ADD, UPDATE, and REPAIR operations."""

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from zeroclash.domain.models import (
    SLOTS_PER_DAY,
    ActivityTimeRequirement,
    DayOfWeek,
    EntityUnavailability,
    ResourceType,
)


def _validate_optional_slots(slots: list[int] | None) -> list[int] | None:
    """Validate optional preferred start slots are within [0, 19]."""
    if slots is None:
        return None
    for slot in slots:
        if not 0 <= slot < SLOTS_PER_DAY:
            raise ValueError(
                f"preferred_start_slots values must be in [0, {SLOTS_PER_DAY - 1}], got {slot}."
            )
    return slots


def _clean_co_person_ids(values: list[str]) -> list[str]:
    """Strip, reject blank entries, and deduplicate requested co-instructor IDs."""
    cleaned: list[str] = []
    for item in values:
        value = item.strip()
        if not value:
            raise ValueError("co_person_ids cannot contain empty or whitespace-only identifiers.")
        cleaned.append(value)
    return _dedupe_preserve_order(cleaned)


def _dedupe_preserve_order(values: list) -> list:
    """Return unique items preserving their first-seen order."""
    seen: set = set()
    deduped: list = []
    for item in values:
        if item not in seen:
            seen.add(item)
            deduped.append(item)
    return deduped


class AddActivityRequest(BaseModel):
    """Request to schedule a brand-new activity without moving existing ones."""

    activity_id: str | None = Field(default=None, min_length=1)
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
    required_days: list[DayOfWeek] = Field(default_factory=list)
    required_start_slots: list[int] = Field(default_factory=list)

    @field_validator("co_person_ids")
    @classmethod
    def _check_co_person_ids(cls, values: list[str]) -> list[str]:
        """Normalize requested co-instructor IDs for a brand-new activity."""
        return _clean_co_person_ids(values)

    @model_validator(mode="after")
    def _validate_distinct_instructors(self) -> "AddActivityRequest":
        """Reject a co-instructor list that repeats the primary person_id."""
        if self.person_id in self.co_person_ids:
            raise ValueError(
                f"co_person_ids must not repeat the primary person_id '{self.person_id}'."
            )
        return self

    @field_validator("preferred_start_slots")
    @classmethod
    def _check_preferred_slots(cls, slots: list[int]) -> list[int]:
        """Validate preferred start slots fall inside operating hours."""
        validated = _validate_optional_slots(slots)
        return validated if validated is not None else []

    @field_validator("required_days")
    @classmethod
    def _dedupe_required_days(cls, days: list[DayOfWeek]) -> list[DayOfWeek]:
        """Deduplicate explicit hard-requirement days while preserving order."""
        return _dedupe_preserve_order(days)

    @field_validator("required_start_slots")
    @classmethod
    def _check_required_slots(cls, slots: list[int]) -> list[int]:
        """Validate explicit hard-requirement start slots fall inside operating hours and dedupe."""
        validated = _validate_optional_slots(slots)
        return _dedupe_preserve_order(validated if validated is not None else [])


class UpdateActivityRequest(BaseModel):
    """Request to update an existing activity, protecting others unless permitted."""

    model_config = ConfigDict(extra="forbid")

    activity_id: str = Field(min_length=1)
    title: str | None = Field(default=None, min_length=1)
    person_id: str | None = Field(default=None, min_length=1)
    co_person_ids: list[str] | None = None
    group_id: str | None = Field(default=None, min_length=1)
    duration_slots: int | None = Field(default=None, gt=0, le=SLOTS_PER_DAY)
    required_resource_type: ResourceType | None = None
    additional_resource_types: list[ResourceType] | None = None
    preferred_days: list[DayOfWeek] | None = None
    preferred_start_slots: list[int] | None = None
    preferred_resource_ids: list[str] | None = None
    preferred_additional_resource_ids: list[str] | None = None
    required_days: list[DayOfWeek] | None = None
    required_start_slots: list[int] | None = None
    allow_move_others: bool = False

    @field_validator("activity_id", "title", "person_id", "group_id")
    @classmethod
    def _strip_non_empty_strings(cls, value: str | None) -> str | None:
        """Reject whitespace-only strings and normalize surrounding whitespace."""
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("String field cannot be empty or whitespace only.")
        return cleaned

    @field_validator("preferred_resource_ids", "preferred_additional_resource_ids")
    @classmethod
    def _strip_resource_id_lists(cls, values: list[str] | None) -> list[str] | None:
        """Ensure optional resource ID lists contain no empty strings and no duplicates."""
        if values is None:
            return None
        cleaned_list: list[str] = []
        for item in values:
            cleaned = item.strip()
            if not cleaned:
                raise ValueError("Resource ID list cannot contain empty strings.")
            cleaned_list.append(cleaned)
        return _dedupe_preserve_order(cleaned_list)

    @field_validator("co_person_ids")
    @classmethod
    def _check_co_person_ids(cls, values: list[str] | None) -> list[str] | None:
        """Normalize optional co-instructor IDs; None means 'leave unchanged'."""
        if values is None:
            return None
        return _clean_co_person_ids(values)

    @field_validator("preferred_days")
    @classmethod
    def _dedupe_preferred_days(cls, days: list[DayOfWeek] | None) -> list[DayOfWeek] | None:
        """Deduplicate optional preferred days while preserving order."""
        if days is None:
            return None
        return _dedupe_preserve_order(days)

    @field_validator("preferred_start_slots")
    @classmethod
    def _check_preferred_slots(cls, slots: list[int] | None) -> list[int] | None:
        """Validate optional preferred start slots fall inside operating hours and dedupe."""
        validated = _validate_optional_slots(slots)
        if validated is None:
            return None
        return _dedupe_preserve_order(validated)

    @field_validator("required_days")
    @classmethod
    def _dedupe_required_days(cls, days: list[DayOfWeek] | None) -> list[DayOfWeek] | None:
        """Deduplicate optional explicit hard-requirement days while preserving order."""
        if days is None:
            return None
        return _dedupe_preserve_order(days)

    @field_validator("required_start_slots")
    @classmethod
    def _check_required_slots(cls, slots: list[int] | None) -> list[int] | None:
        """Validate optional explicit hard-requirement start slots fall inside operating hours and dedupe."""
        validated = _validate_optional_slots(slots)
        if validated is None:
            return None
        return _dedupe_preserve_order(validated)

    @model_validator(mode="after")
    def _validate_update_semantics(self) -> "UpdateActivityRequest":
        """Reject empty updates and contradictory resource preference combinations."""
        updatable_fields = (
            self.title,
            self.person_id,
            self.co_person_ids,
            self.group_id,
            self.duration_slots,
            self.required_resource_type,
            self.additional_resource_types,
            self.preferred_days,
            self.preferred_start_slots,
            self.preferred_resource_ids,
            self.preferred_additional_resource_ids,
            self.required_days,
            self.required_start_slots,
        )
        if all(field is None for field in updatable_fields):
            raise ValueError(
                "UpdateActivityRequest must specify at least one activity field to update."
            )
        if (
            self.additional_resource_types is not None
            and len(self.additional_resource_types) == 0
            and self.preferred_additional_resource_ids
        ):
            raise ValueError(
                "Cannot specify preferred_additional_resource_ids when "
                "additional_resource_types is empty."
            )
        if (
            self.co_person_ids is not None
            and self.person_id is not None
            and self.person_id in self.co_person_ids
        ):
            raise ValueError(
                f"co_person_ids must not repeat the primary person_id '{self.person_id}'."
            )
        return self


class RepairScheduleRequest(BaseModel):
    """Request to repair schedule disruptions caused by unavailability changes."""

    model_config = ConfigDict(extra="forbid")

    reason: str = Field(default="Schedule disruption repair", min_length=1)
    unavailable_people: list[EntityUnavailability] = Field(default_factory=list)
    unavailable_resources: list[EntityUnavailability] = Field(default_factory=list)
    unavailable_groups: list[EntityUnavailability] = Field(default_factory=list)
    affected_activity_ids: list[str] = Field(default_factory=list)
    allow_move_others: bool = False

    @field_validator("reason")
    @classmethod
    def _strip_reason(cls, value: str) -> str:
        """Reject whitespace-only repair reasons."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("RepairScheduleRequest.reason cannot be empty or whitespace only.")
        return cleaned

    @field_validator("affected_activity_ids")
    @classmethod
    def _strip_affected_activity_ids(cls, values: list[str]) -> list[str]:
        """Strip and deduplicate explicit affected activity IDs, rejecting blanks."""
        cleaned_list: list[str] = []
        for item in values:
            cleaned = item.strip()
            if not cleaned:
                raise ValueError("affected_activity_ids cannot contain empty strings.")
            cleaned_list.append(cleaned)
        return _dedupe_preserve_order(cleaned_list)

    @model_validator(mode="after")
    def _require_at_least_one_disruption(self) -> "RepairScheduleRequest":
        """Ensure a repair request specifies at least one disruption or affected activity."""
        if not (
            self.unavailable_people
            or self.unavailable_resources
            or self.unavailable_groups
            or self.affected_activity_ids
        ):
            raise ValueError(
                "RepairScheduleRequest requires at least one entry in "
                "unavailable_people, unavailable_resources, unavailable_groups, "
                "or affected_activity_ids."
            )
        return self


class GenerateTimetableRequest(BaseModel):
    """Request to generate one COMPLETE timetable for the configured academic activity set.

    Every required activity in scope is scheduled together in a single OR-Tools
    optimization. An existing valid timetable is never overwritten unless
    `replace_existing=True` explicitly authorizes regeneration.
    """

    model_config = ConfigDict(extra="forbid")

    reason: str = Field(default="Complete timetable generation", min_length=1)
    group_ids: list[str] = Field(default_factory=list)
    replace_existing: bool = False
    activity_requirements: list[ActivityTimeRequirement] = Field(default_factory=list)

    @field_validator("reason")
    @classmethod
    def _strip_reason(cls, value: str) -> str:
        """Reject whitespace-only generation reasons."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError(
                "GenerateTimetableRequest.reason cannot be empty or whitespace only."
            )
        return cleaned

    @field_validator("group_ids")
    @classmethod
    def _strip_group_ids(cls, values: list[str]) -> list[str]:
        """Strip and deduplicate requested student group IDs, rejecting blanks."""
        cleaned_list: list[str] = []
        for item in values:
            cleaned = item.strip()
            if not cleaned:
                raise ValueError("group_ids cannot contain empty strings.")
            cleaned_list.append(cleaned)
        return _dedupe_preserve_order(cleaned_list)

    @model_validator(mode="after")
    def _validate_unique_activity_requirements(self) -> "GenerateTimetableRequest":
        """Reject duplicate activity_requirements entries for the same activity."""
        seen: set[str] = set()
        for req in self.activity_requirements:
            if req.activity_id in seen:
                raise ValueError(
                    f"Duplicate activity_requirements entry for activity '{req.activity_id}'."
                )
            seen.add(req.activity_id)
        return self


RepairRequest = RepairScheduleRequest
