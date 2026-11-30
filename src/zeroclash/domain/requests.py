"""Structured Pydantic v2 request models for ADD, UPDATE, and REPAIR operations."""

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from zeroclash.domain.models import (
    SLOTS_PER_DAY,
    ActivityTimeRequirement,
    BreakWindow,
    DayOfWeek,
    EntityUnavailability,
    InstitutionProfile,
    InstitutionType,
    ResourceType,
    TimeWindow,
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


class DraftPersonRequest(BaseModel):
    """A NEW instructor proposed within one request, identified only by `client_ref`.

    The caller never supplies a persistent ID. `client_ref` is a short label that
    identifies this draft inside this request (so the activity can point at it);
    Python resolves it and generates the stable `Person.id` itself.
    """

    model_config = ConfigDict(extra="forbid")

    client_ref: str = Field(min_length=1)
    name: str = Field(min_length=1)
    role: str = Field(default="faculty", min_length=1)
    availability: list[TimeWindow] = Field(default_factory=list)
    use_institution_default_availability: bool = False

    @field_validator("client_ref", "name", "role")
    @classmethod
    def _strip_required_text(cls, value: str) -> str:
        """Reject whitespace-only draft text fields."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Draft person text fields cannot be empty or whitespace only.")
        return cleaned

    @model_validator(mode="after")
    def _reject_contradictory_availability(self) -> "DraftPersonRequest":
        """Explicit windows and the institution default are mutually exclusive."""
        if self.availability and self.use_institution_default_availability:
            raise ValueError(
                f"Draft person '{self.client_ref}' specifies explicit availability windows and "
                "also requests the institution default; choose exactly one."
            )
        return self


class DraftGroupRequest(BaseModel):
    """A NEW student group proposed within one request, identified only by `client_ref`."""

    model_config = ConfigDict(extra="forbid")

    client_ref: str = Field(min_length=1)
    name: str = Field(min_length=1)
    size: int = Field(gt=0)
    availability: list[TimeWindow] = Field(default_factory=list)
    use_institution_default_availability: bool = False

    @field_validator("client_ref", "name")
    @classmethod
    def _strip_required_text(cls, value: str) -> str:
        """Reject whitespace-only draft text fields."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Draft group text fields cannot be empty or whitespace only.")
        return cleaned

    @model_validator(mode="after")
    def _reject_contradictory_availability(self) -> "DraftGroupRequest":
        """Explicit windows and the institution default are mutually exclusive."""
        if self.availability and self.use_institution_default_availability:
            raise ValueError(
                f"Draft group '{self.client_ref}' specifies explicit availability windows and "
                "also requests the institution default; choose exactly one."
            )
        return self


class CatalogAdditionsRequest(BaseModel):
    """Draft people and student groups to introduce alongside one new activity.

    There is no `resources` field: a proposal may introduce instructors and student
    groups, never rooms or equipment.
    """

    model_config = ConfigDict(extra="forbid")

    people: list[DraftPersonRequest] = Field(default_factory=list)
    groups: list[DraftGroupRequest] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_unique_client_refs(self) -> "CatalogAdditionsRequest":
        """Reject duplicate client_refs, which would make activity references ambiguous."""
        seen: set[str] = set()
        for draft in (*self.people, *self.groups):
            if draft.client_ref in seen:
                raise ValueError(
                    f"Duplicate client_ref '{draft.client_ref}' in catalog_additions; "
                    "every draft entity needs its own unique reference."
                )
            seen.add(draft.client_ref)
        return self

    def client_refs(self) -> set[str]:
        """Return every client_ref declared in this request."""
        return {draft.client_ref for draft in (*self.people, *self.groups)}

    def person_refs(self) -> set[str]:
        """Return the client_refs of draft people only."""
        return {draft.client_ref for draft in self.people}

    def group_refs(self) -> set[str]:
        """Return the client_refs of draft groups only."""
        return {draft.client_ref for draft in self.groups}


class AddActivityRequest(BaseModel):
    """Request to schedule a brand-new activity without moving existing ones.

    Instructors and the student group are each given EITHER by an existing
    persistent ID (`person_id` / `co_person_ids` / `group_id`) or by a draft
    `client_ref` declared in `catalog_additions` (`person_ref` / `co_person_refs`
    / `group_ref`). An existing entity is always addressed by its real ID, never by
    name, so an ambiguous name can never be silently treated as a new entity.
    """

    activity_id: str | None = Field(default=None, min_length=1)
    title: str = Field(min_length=1)
    person_id: str | None = Field(default=None, min_length=1)
    person_ref: str | None = Field(default=None, min_length=1)
    co_person_ids: list[str] = Field(default_factory=list)
    co_person_refs: list[str] = Field(default_factory=list)
    group_id: str | None = Field(default=None, min_length=1)
    group_ref: str | None = Field(default=None, min_length=1)
    catalog_additions: CatalogAdditionsRequest | None = None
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

    @field_validator("co_person_refs")
    @classmethod
    def _check_co_person_refs(cls, values: list[str]) -> list[str]:
        """Normalize draft co-instructor references."""
        return _clean_co_person_ids(values)

    @model_validator(mode="after")
    def _validate_instructor_and_group_references(self) -> "AddActivityRequest":
        """Enforce exactly one source per instructor/group and resolvable draft refs."""
        if (self.person_id is None) == (self.person_ref is None):
            raise ValueError(
                "Specify exactly one of person_id (an existing instructor) or person_ref "
                "(a draft instructor declared in catalog_additions)."
            )
        if (self.group_id is None) == (self.group_ref is None):
            raise ValueError(
                "Specify exactly one of group_id (an existing student group) or group_ref "
                "(a draft student group declared in catalog_additions)."
            )
        if self.person_id is not None and self.person_id in self.co_person_ids:
            raise ValueError(
                f"co_person_ids must not repeat the primary person_id '{self.person_id}'."
            )
        if self.person_ref is not None and self.person_ref in self.co_person_refs:
            raise ValueError(
                f"co_person_refs must not repeat the primary person_ref '{self.person_ref}'."
            )

        declared_person_refs = (
            self.catalog_additions.person_refs() if self.catalog_additions else set()
        )
        declared_group_refs = (
            self.catalog_additions.group_refs() if self.catalog_additions else set()
        )
        if self.person_ref is not None and self.person_ref not in declared_person_refs:
            raise ValueError(
                f"person_ref '{self.person_ref}' is not declared in catalog_additions.people."
            )
        if self.group_ref is not None and self.group_ref not in declared_group_refs:
            raise ValueError(
                f"group_ref '{self.group_ref}' is not declared in catalog_additions.groups."
            )
        unknown_co_refs = sorted(set(self.co_person_refs) - declared_person_refs)
        if unknown_co_refs:
            raise ValueError(
                f"co_person_refs {unknown_co_refs} are not declared in catalog_additions.people."
            )

        if self.catalog_additions is not None:
            used_refs: set[str] = set(self.co_person_refs)
            if self.person_ref:
                used_refs.add(self.person_ref)
            if self.group_ref:
                used_refs.add(self.group_ref)
            orphan_refs = sorted(self.catalog_additions.client_refs() - used_refs)
            if orphan_refs:
                raise ValueError(
                    f"catalog_additions declares unused draft entities {orphan_refs}; every "
                    "draft instructor or group must be referenced by the new activity."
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


class InstitutionProfileRequest(BaseModel):
    """The institution configuration an administrator is asking ZeroClash to adopt.

    Only settings both the solver and the independent validator enforce can be
    requested here; `to_profile()` returns the validated domain model, so an
    unschedulable configuration is refused before anything is written.
    """

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    institution_type: InstitutionType
    timezone: str = Field(default="Asia/Karachi", min_length=1)
    working_days: list[DayOfWeek] = Field(min_length=1)
    day_start_slot: int = Field(default=0, ge=0, lt=SLOTS_PER_DAY)
    day_end_slot: int = Field(default=SLOTS_PER_DAY, gt=0, le=SLOTS_PER_DAY)
    default_period_slots: int = Field(default=2, gt=0, le=SLOTS_PER_DAY)
    breaks: list[BreakWindow] = Field(default_factory=list)

    @field_validator("name")
    @classmethod
    def _strip_name(cls, value: str) -> str:
        """Reject whitespace-only institution names."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Institution name cannot be empty or whitespace only.")
        return cleaned

    def to_profile(self) -> InstitutionProfile:
        """Return the validated InstitutionProfile this request describes."""
        return InstitutionProfile(
            name=self.name,
            institution_type=self.institution_type,
            timezone=self.timezone,
            working_days=list(self.working_days),
            day_start_slot=self.day_start_slot,
            day_end_slot=self.day_end_slot,
            default_period_slots=self.default_period_slots,
            breaks=list(self.breaks),
        )


class _DraftAvailabilityMixin(BaseModel):
    """Shared availability contract for every draft entity in a workspace request.

    A draft either states its own windows or explicitly opts into the institution's
    configured operating window. Saying nothing is NOT a third option that silently
    means "always available": the service raises a focused question instead.
    """

    availability: list[TimeWindow] = Field(default_factory=list)
    use_institution_default_availability: bool = False

    @model_validator(mode="after")
    def _reject_contradictory_availability(self) -> "_DraftAvailabilityMixin":
        """Explicit windows and the institution default are mutually exclusive."""
        if self.availability and self.use_institution_default_availability:
            raise ValueError(
                "A draft entity specifies explicit availability windows and also requests "
                "the institution default; choose exactly one."
            )
        return self


class WorkspaceInstructorRequest(_DraftAvailabilityMixin):
    """A new instructor in a workspace being created, identified only by `client_ref`."""

    model_config = ConfigDict(extra="forbid")

    client_ref: str = Field(min_length=1)
    name: str = Field(min_length=1)
    role: str = Field(default="faculty", min_length=1)
    max_weekly_slots: int | None = Field(default=None, gt=0)

    @field_validator("client_ref", "name", "role")
    @classmethod
    def _strip_required_text(cls, value: str) -> str:
        """Reject whitespace-only draft text fields."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Instructor client_ref, name, and role cannot be blank.")
        return cleaned


class WorkspaceGroupRequest(_DraftAvailabilityMixin):
    """A new academic section in a workspace being created, identified by `client_ref`."""

    model_config = ConfigDict(extra="forbid")

    client_ref: str = Field(min_length=1)
    name: str = Field(min_length=1)
    size: int = Field(gt=0)
    department: str = ""
    program: str = ""
    academic_level: str = ""
    section: str = ""

    @field_validator("client_ref", "name")
    @classmethod
    def _strip_required_text(cls, value: str) -> str:
        """Reject whitespace-only draft text fields."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Group client_ref and name cannot be blank.")
        return cleaned


class WorkspaceResourceRequest(BaseModel):
    """A new room or piece of equipment in a workspace being created."""

    model_config = ConfigDict(extra="forbid")

    client_ref: str = Field(min_length=1)
    name: str = Field(min_length=1)
    resource_type: ResourceType
    capacity: int = Field(gt=0)
    operating_hours: list[TimeWindow] = Field(default_factory=list)
    use_institution_default_operating_hours: bool = False

    @field_validator("client_ref", "name")
    @classmethod
    def _strip_required_text(cls, value: str) -> str:
        """Reject whitespace-only draft text fields."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Resource client_ref and name cannot be blank.")
        return cleaned

    @model_validator(mode="after")
    def _reject_contradictory_hours(self) -> "WorkspaceResourceRequest":
        """Explicit operating hours and the institution default are mutually exclusive."""
        if self.operating_hours and self.use_institution_default_operating_hours:
            raise ValueError(
                f"Resource '{self.client_ref}' specifies explicit operating hours and also "
                "requests the institution default; choose exactly one."
            )
        return self


class WorkspaceSubjectRequest(BaseModel):
    """A weekly teaching requirement in a workspace being created.

    `instructor_refs` is the administrator's explicit authorization of who may lead
    this subject. There is no inference: an empty list is rejected outright.
    `duration_slots` omitted means "use the institution's default period length".
    """

    model_config = ConfigDict(extra="forbid")

    client_ref: str = Field(min_length=1)
    subject: str = Field(min_length=1)
    group_ref: str = Field(min_length=1)
    instructor_refs: list[str] = Field(min_length=1)
    co_instructor_refs: list[str] = Field(default_factory=list)
    sessions_per_week: int = Field(default=1, gt=0, le=SLOTS_PER_DAY)
    duration_slots: int | None = Field(default=None, gt=0, le=SLOTS_PER_DAY)
    required_resource_type: ResourceType
    additional_resource_types: list[ResourceType] = Field(default_factory=list)
    preferred_days: list[DayOfWeek] = Field(default_factory=list)
    preferred_start_slots: list[int] = Field(default_factory=list)
    allow_automatic_substitution: bool = False

    @field_validator("client_ref", "subject", "group_ref")
    @classmethod
    def _strip_required_text(cls, value: str) -> str:
        """Reject whitespace-only draft text fields."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Subject client_ref, subject, and group_ref cannot be blank.")
        return cleaned

    @field_validator("instructor_refs", "co_instructor_refs")
    @classmethod
    def _clean_refs(cls, values: list[str]) -> list[str]:
        """Strip, reject blanks, and deduplicate instructor references."""
        return _clean_co_person_ids(values)

    @field_validator("preferred_start_slots")
    @classmethod
    def _check_preferred_slots(cls, slots: list[int]) -> list[int]:
        """Validate preferred start slots fall inside the fixed daily grid."""
        validated = _validate_optional_slots(slots)
        return _dedupe_preserve_order(validated if validated is not None else [])

    @model_validator(mode="after")
    def _validate_instructor_roles(self) -> "WorkspaceSubjectRequest":
        """Keep permanent co-instructors disjoint from the eligible-lead pool."""
        overlap = sorted(set(self.instructor_refs) & set(self.co_instructor_refs))
        if overlap:
            raise ValueError(
                f"Subject '{self.client_ref}': {overlap} appear as both an eligible lead "
                "instructor and a permanent co-instructor; choose one role."
            )
        return self


class CreateInstitutionWorkspaceRequest(BaseModel):
    """Request to create the academic workspace of ONE college or university.

    This writes the academic catalog and the unscheduled activity set. It writes NO
    assignments: the timetable itself is produced afterwards by the existing OR-Tools
    generation path and must pass independent validation before it can be committed.

    Every entity is addressed by a request-scoped `client_ref`; Python resolves the
    references and generates all persistent IDs, so the model never mints a database
    identifier.

    `confirm_replace_existing` must be set explicitly to overwrite a workspace that
    already holds academic data, so an existing institution cannot be lost by accident.
    """

    model_config = ConfigDict(extra="forbid")

    profile: InstitutionProfileRequest
    instructors: list[WorkspaceInstructorRequest] = Field(min_length=1)
    groups: list[WorkspaceGroupRequest] = Field(min_length=1)
    resources: list[WorkspaceResourceRequest] = Field(min_length=1)
    subjects: list[WorkspaceSubjectRequest] = Field(min_length=1)
    confirm_replace_existing: bool = False

    @model_validator(mode="after")
    def _validate_references(self) -> "CreateInstitutionWorkspaceRequest":
        """Enforce unique client_refs per kind and fully resolvable subject references."""
        for label, drafts in (
            ("instructor", self.instructors),
            ("group", self.groups),
            ("resource", self.resources),
            ("subject", self.subjects),
        ):
            seen: set[str] = set()
            for draft in drafts:
                if draft.client_ref in seen:
                    raise ValueError(
                        f"Duplicate {label} client_ref '{draft.client_ref}'; every draft "
                        "entity needs its own unique reference."
                    )
                seen.add(draft.client_ref)

        instructor_refs = {draft.client_ref for draft in self.instructors}
        group_refs = {draft.client_ref for draft in self.groups}

        for subject in self.subjects:
            if subject.group_ref not in group_refs:
                raise ValueError(
                    f"Subject '{subject.client_ref}' references group_ref "
                    f"'{subject.group_ref}', which is not declared in groups."
                )
            unknown = sorted(
                ref
                for ref in (*subject.instructor_refs, *subject.co_instructor_refs)
                if ref not in instructor_refs
            )
            if unknown:
                raise ValueError(
                    f"Subject '{subject.client_ref}' references instructor_ref(s) "
                    f"{unknown}, which are not declared in instructors."
                )

        used_group_refs = {subject.group_ref for subject in self.subjects}
        orphan_groups = sorted(group_refs - used_group_refs)
        if orphan_groups:
            raise ValueError(
                f"Group(s) {orphan_groups} have no subject requirements, so they would be "
                "created with no classes at all. Give each section its subjects, or drop it."
            )
        return self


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
