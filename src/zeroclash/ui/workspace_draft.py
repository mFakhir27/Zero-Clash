"""Editable institution-workspace draft used by the manual setup screens.

Pure Python with no Streamlit dependency. The draft is plain JSON-like data that the
forms append to; `build_workspace_request` turns it into the SAME
`CreateInstitutionWorkspaceRequest` the AI agent uses, so the manual and AI paths share
one service, one validator, and one solver. Nothing here invents data: availability is
either explicit or an explicit "use institution hours" choice.
"""

from typing import Any

from zeroclash.domain.models import (
    DAY_ORDER,
    BreakWindow,
    DayOfWeek,
    InstitutionType,
    ResourceType,
    ScheduleState,
    jummah_break_window,
)
from zeroclash.domain.requests import (
    CreateInstitutionWorkspaceRequest,
    InstitutionProfileRequest,
    WorkspaceGroupRequest,
    WorkspaceInstructorRequest,
    WorkspaceResourceRequest,
    WorkspaceSubjectRequest,
)

COLLEGE_PROGRAMS: tuple[str, ...] = ("ICS", "Pre-Engineering", "Pre-Medical", "I.Com")
COLLEGE_LEVELS: tuple[str, ...] = ("First Year", "Second Year")
UNIVERSITY_LEVELS: tuple[str, ...] = tuple(f"Semester {n}" for n in range(1, 9))
SECTION_LABELS: tuple[str, ...] = ("A", "B", "C", "D")
CUSTOM_CHOICE = "Other (type below)"
SAMPLE_COLLEGE_NAME = "Apex College"

DRAFT_COLLECTIONS: tuple[str, ...] = ("groups", "instructors", "resources", "subjects")


def empty_draft() -> dict[str, Any]:
    """Return a new, empty workspace draft."""
    return {
        "profile": None,
        "groups": [],
        "instructors": [],
        "resources": [],
        "subjects": [],
        "next_ref": 1,
    }


def _new_ref(draft: dict[str, Any], prefix: str) -> str:
    """Return a draft-local reference. These are never persisted as database IDs."""
    ref = f"{prefix}{draft['next_ref']}"
    draft["next_ref"] += 1
    return ref


def _require_unique_name(items: list[dict[str, Any]], name: str, kind: str) -> str:
    """Return the cleaned name, refusing blanks and case-insensitive duplicates."""
    cleaned = name.strip()
    if not cleaned:
        raise ValueError(f"Enter a name for the {kind}.")
    if any(item["name"].casefold() == cleaned.casefold() for item in items):
        raise ValueError(f"A {kind} named '{cleaned}' is already in the draft.")
    return cleaned


def availability_fields(
    *,
    use_institution_hours: bool,
    days: list[str],
    start_slot: int,
    end_slot: int,
) -> dict[str, Any]:
    """Translate a form's availability choice, refusing silence and contradictions."""
    if use_institution_hours:
        if days:
            raise ValueError(
                "Choose either institution standard hours or specific days, not both."
            )
        return {"availability": [], "use_default": True}
    if not days:
        raise ValueError(
            "State availability: pick specific days, or tick institution standard hours. "
            "ZeroClash never assumes availability."
        )
    if start_slot >= end_slot:
        raise ValueError("The availability start time must be before the end time.")
    return {
        "availability": [
            {"day": day, "start_slot": start_slot, "end_slot": end_slot} for day in days
        ],
        "use_default": False,
    }


def make_profile(
    *,
    name: str,
    institution_type: str,
    timezone: str,
    working_days: list[str],
    day_start_slot: int,
    day_end_slot: int,
    default_period_slots: int,
    include_jummah: bool,
    custom_break_name: str = "",
    custom_break_days: list[str] | None = None,
    custom_break_start: int = 0,
    custom_break_end: int = 0,
) -> dict[str, Any]:
    """Build and validate an institution profile from the setup form."""
    breaks: list[BreakWindow] = []
    if include_jummah and DayOfWeek.FRI.value in working_days:
        breaks.append(jummah_break_window())
    chosen_break_days = list(custom_break_days or [])
    if custom_break_name.strip() or chosen_break_days:
        if not custom_break_name.strip() or not chosen_break_days:
            raise ValueError("A custom break needs both a name and at least one day.")
        breaks.extend(
            BreakWindow(
                name=custom_break_name,
                day=DayOfWeek(day),
                start_slot=custom_break_start,
                end_slot=custom_break_end,
            )
            for day in chosen_break_days
        )
    request = InstitutionProfileRequest(
        name=name,
        institution_type=InstitutionType(institution_type),
        timezone=timezone.strip(),
        working_days=[DayOfWeek(day) for day in working_days],
        day_start_slot=day_start_slot,
        day_end_slot=day_end_slot,
        default_period_slots=default_period_slots,
        breaks=breaks,
    )
    request.to_profile()  # Validates timezone, operating window, and breaks together.
    return request.model_dump(mode="json")


def sample_college_draft() -> dict[str, Any]:
    """Return a complete synthetic six-day intermediate college draft.

    Every availability is the explicit "institution standard hours" choice. The draft
    is built through the same helpers as the forms, so it obeys the same rules.
    """
    draft = empty_draft()
    draft["profile"] = make_profile(
        name=SAMPLE_COLLEGE_NAME,
        institution_type=InstitutionType.COLLEGE.value,
        timezone="Asia/Karachi",
        working_days=[day.value for day in DAY_ORDER],
        day_start_slot=0,
        day_end_slot=14,
        default_period_slots=2,
        include_jummah=True,
    )

    def hours() -> dict[str, Any]:
        return availability_fields(
            use_institution_hours=True, days=[], start_slot=0, end_slot=14
        )

    sections = {
        key: add_group(
            draft,
            name="",
            size=size,
            department="",
            program=program,
            academic_level=level,
            section="A",
            availability=hours(),
        )
        for key, program, level, size in (
            ("ics", "ICS", "First Year", 45),
            ("eng", "Pre-Engineering", "First Year", 40),
            ("med", "Pre-Medical", "Second Year", 35),
        )
    }
    teachers = {
        key: add_instructor(draft, name=name, role=role, availability=hours())
        for key, name, role in (
            ("math", "Mr. Imran Qureshi", "faculty"),
            ("cs", "Ms. Sana Javed", "faculty"),
            ("physics", "Mr. Faisal Mehmood", "faculty"),
            ("biology", "Dr. Nadia Rehman", "visiting_faculty"),
            ("english", "Ms. Rabia Anwar", "faculty"),
        )
    }
    for name, resource_type, capacity in (
        ("Room 11", ResourceType.LECTURE_HALL, 60),
        ("Room 12", ResourceType.LECTURE_HALL, 50),
        ("Computer Lab 1", ResourceType.COMPUTER_LAB, 50),
    ):
        add_resource(
            draft,
            name=name,
            resource_type=resource_type.value,
            capacity=capacity,
            availability=hours(),
        )

    hall = ResourceType.LECTURE_HALL.value
    lab = ResourceType.COMPUTER_LAB.value
    for subject, section_keys, teacher, per_week, slots, room in (
        ("English", ("ics", "eng", "med"), "english", 3, 2, hall),
        ("Mathematics", ("ics", "eng"), "math", 4, 2, hall),
        ("Physics", ("ics", "eng", "med"), "physics", 3, 2, hall),
        ("Computer Science", ("ics",), "cs", 3, 2, hall),
        ("Computer Practical", ("ics",), "cs", 1, 4, lab),
        ("Biology", ("med",), "biology", 4, 2, hall),
    ):
        add_subject(
            draft,
            subject=subject,
            group_refs=[sections[key] for key in section_keys],
            instructor_refs=[teachers[teacher]],
            co_instructor_refs=[],
            sessions_per_week=per_week,
            duration_slots=slots,
            required_resource_type=room,
        )
    return draft


def suggest_section_name(program: str, level: str, section: str) -> str:
    """Return a readable default section name from its academic metadata."""
    base = " ".join(part for part in (program.strip(), level.strip()) if part)
    return f"{base} - {section.strip()}" if section.strip() else base


def add_group(
    draft: dict[str, Any],
    *,
    name: str,
    size: int,
    department: str,
    program: str,
    academic_level: str,
    section: str,
    availability: dict[str, Any],
) -> str:
    """Append one academic section to the draft and return its reference."""
    final_name = _require_unique_name(
        draft["groups"],
        name or suggest_section_name(program, academic_level, section),
        "section",
    )
    if size <= 0:
        raise ValueError("Student count must be greater than zero.")
    ref = _new_ref(draft, "g")
    draft["groups"].append(
        {
            "ref": ref,
            "name": final_name,
            "size": int(size),
            "department": department.strip(),
            "program": program.strip(),
            "academic_level": academic_level.strip(),
            "section": section.strip(),
            **availability,
        }
    )
    return ref


def add_instructor(
    draft: dict[str, Any],
    *,
    name: str,
    role: str,
    availability: dict[str, Any],
    max_weekly_slots: int | None = None,
) -> str:
    """Append one instructor to the draft and return its reference."""
    final_name = _require_unique_name(draft["instructors"], name, "instructor")
    ref = _new_ref(draft, "t")
    draft["instructors"].append(
        {
            "ref": ref,
            "name": final_name,
            "role": role.strip() or "faculty",
            "max_weekly_slots": max_weekly_slots,
            **availability,
        }
    )
    return ref


def add_resource(
    draft: dict[str, Any],
    *,
    name: str,
    resource_type: str,
    capacity: int,
    availability: dict[str, Any],
) -> str:
    """Append one room, lab, or equipment item to the draft."""
    final_name = _require_unique_name(draft["resources"], name, "room or equipment item")
    if capacity <= 0:
        raise ValueError("Capacity must be greater than zero.")
    ref = _new_ref(draft, "r")
    draft["resources"].append(
        {
            "ref": ref,
            "name": final_name,
            "resource_type": ResourceType(resource_type).value,
            "capacity": int(capacity),
            **availability,
        }
    )
    return ref


def add_subject(
    draft: dict[str, Any],
    *,
    subject: str,
    group_refs: list[str],
    instructor_refs: list[str],
    co_instructor_refs: list[str],
    sessions_per_week: int,
    duration_slots: int,
    required_resource_type: str,
    additional_resource_types: list[str] | None = None,
    allow_automatic_substitution: bool = False,
) -> list[str]:
    """Add one weekly subject requirement to each selected section."""
    cleaned = subject.strip()
    if not cleaned:
        raise ValueError("Enter the subject name.")
    if not group_refs:
        raise ValueError("Select at least one section for this subject.")
    if not instructor_refs:
        raise ValueError(
            "Select at least one instructor authorized to teach this subject. ZeroClash "
            "never guesses teaching qualifications."
        )
    if set(instructor_refs) & set(co_instructor_refs):
        raise ValueError(
            "A person cannot be both an authorized lead and a co-teacher of one subject."
        )
    for group_ref in group_refs:
        if any(
            item["group_ref"] == group_ref and item["subject"].casefold() == cleaned.casefold()
            for item in draft["subjects"]
        ):
            raise ValueError(f"'{cleaned}' is already defined for one of those sections.")

    created: list[str] = []
    for group_ref in group_refs:
        ref = _new_ref(draft, "s")
        created.append(ref)
        draft["subjects"].append(
            {
                "ref": ref,
                "subject": cleaned,
                "group_ref": group_ref,
                "instructor_refs": list(instructor_refs),
                "co_instructor_refs": list(co_instructor_refs),
                "sessions_per_week": int(sessions_per_week),
                "duration_slots": int(duration_slots),
                "required_resource_type": ResourceType(required_resource_type).value,
                "additional_resource_types": list(additional_resource_types or []),
                "allow_automatic_substitution": bool(allow_automatic_substitution),
            }
        )
    return created


def remove_entry(draft: dict[str, Any], collection: str, ref: str) -> None:
    """Remove one draft entry, refusing to leave subjects pointing at nothing."""
    if collection == "groups":
        if any(item["group_ref"] == ref for item in draft["subjects"]):
            raise ValueError("Remove this section's subjects first.")
    if collection == "instructors":
        if any(
            ref in item["instructor_refs"] or ref in item["co_instructor_refs"]
            for item in draft["subjects"]
        ):
            raise ValueError("This instructor is assigned to subjects; remove those first.")
    draft[collection] = [item for item in draft[collection] if item["ref"] != ref]


def missing_information(draft: dict[str, Any]) -> list[str]:
    """Return plain-language descriptions of what is still missing from the draft."""
    missing: list[str] = []
    if not draft["profile"]:
        missing.append("Save the institution profile in Institution Setup.")
    labels = {
        "groups": "at least one academic section",
        "instructors": "at least one instructor",
        "resources": "at least one room",
        "subjects": "at least one weekly subject requirement",
    }
    missing.extend(f"Add {label}." for key, label in labels.items() if not draft[key])
    with_subjects = {item["group_ref"] for item in draft["subjects"]}
    missing.extend(
        f"Add subjects for section '{group['name']}'."
        for group in draft["groups"]
        if draft["subjects"] and group["ref"] not in with_subjects
    )
    return missing


def build_workspace_request(
    draft: dict[str, Any], *, confirm_replace_existing: bool
) -> CreateInstitutionWorkspaceRequest:
    """Convert a complete draft into the shared workspace-creation request."""
    missing = missing_information(draft)
    if missing:
        raise ValueError(" ".join(missing))
    return CreateInstitutionWorkspaceRequest(
        profile=InstitutionProfileRequest.model_validate(draft["profile"]),
        instructors=[
            WorkspaceInstructorRequest(
                client_ref=item["ref"],
                name=item["name"],
                role=item["role"],
                max_weekly_slots=item.get("max_weekly_slots"),
                availability=item["availability"],
                use_institution_default_availability=item["use_default"],
            )
            for item in draft["instructors"]
        ],
        groups=[
            WorkspaceGroupRequest(
                client_ref=item["ref"],
                name=item["name"],
                size=item["size"],
                department=item["department"],
                program=item["program"],
                academic_level=item["academic_level"],
                section=item["section"],
                availability=item["availability"],
                use_institution_default_availability=item["use_default"],
            )
            for item in draft["groups"]
        ],
        resources=[
            WorkspaceResourceRequest(
                client_ref=item["ref"],
                name=item["name"],
                resource_type=item["resource_type"],
                capacity=item["capacity"],
                operating_hours=item["availability"],
                use_institution_default_operating_hours=item["use_default"],
            )
            for item in draft["resources"]
        ],
        subjects=[
            WorkspaceSubjectRequest(
                client_ref=item["ref"],
                subject=item["subject"],
                group_ref=item["group_ref"],
                instructor_refs=item["instructor_refs"],
                co_instructor_refs=item["co_instructor_refs"],
                sessions_per_week=item["sessions_per_week"],
                duration_slots=item["duration_slots"],
                required_resource_type=item["required_resource_type"],
                additional_resource_types=item["additional_resource_types"],
                allow_automatic_substitution=item.get("allow_automatic_substitution", False),
            )
            for item in draft["subjects"]
        ],
        confirm_replace_existing=confirm_replace_existing,
    )


def draft_from_state(state: ScheduleState) -> dict[str, Any]:
    """Load an existing requirement-based workspace into an editable draft.

    Raises ValueError for a workspace whose classes were not built from subject
    requirements (such as the shipped CS demo), because rebuilding it from a draft
    would silently drop those classes.
    """
    if not state.activities or any(a.subject_requirement_id is None for a in state.activities):
        raise ValueError(
            "This workspace has classes that were not created from subject requirements, "
            "so loading it into the builder would drop them. Build a new workspace instead."
        )

    def windows(items: list[Any]) -> dict[str, Any]:
        return {
            "availability": [window.model_dump(mode="json") for window in items],
            "use_default": False,
        }

    draft = empty_draft()
    profile = state.profile.model_dump(mode="json")
    profile["working_days"] = [d.value for d in DAY_ORDER if d in state.profile.working_days]
    draft["profile"] = profile
    draft["groups"] = [
        {
            "ref": g.id,
            "name": g.name,
            "size": g.size,
            "department": g.department,
            "program": g.program,
            "academic_level": g.academic_level,
            "section": g.section,
            **windows(g.availability),
        }
        for g in state.groups
    ]
    draft["instructors"] = [
        {
            "ref": p.id,
            "name": p.name,
            "role": p.role,
            "max_weekly_slots": p.max_weekly_slots,
            **windows(p.availability),
        }
        for p in state.people
    ]
    draft["resources"] = [
        {
            "ref": r.id,
            "name": r.name,
            "resource_type": r.resource_type.value,
            "capacity": r.capacity,
            **windows(r.operating_hours),
        }
        for r in state.resources
    ]
    draft["subjects"] = [
        {
            "ref": s.id,
            "subject": s.subject,
            "group_ref": s.group_id,
            "instructor_refs": list(s.instructor_ids),
            "co_instructor_refs": list(s.co_instructor_ids),
            "sessions_per_week": s.sessions_per_week,
            "duration_slots": s.duration_slots,
            "required_resource_type": s.required_resource_type.value,
            "additional_resource_types": [t.value for t in s.additional_resource_types],
            "allow_automatic_substitution": s.allow_automatic_substitution,
        }
        for s in state.subject_requirements
    ]
    return draft
