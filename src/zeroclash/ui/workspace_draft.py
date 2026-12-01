"""Editable institution-workspace draft used by the manual setup screens.

Pure Python with no Streamlit dependency. The draft is plain JSON-like data that the
forms append to; `build_workspace_request` turns it into the SAME
`CreateInstitutionWorkspaceRequest` the AI agent uses, so the manual and AI paths share
one service, one validator, and one solver. Nothing here invents data: availability is
either explicit or an explicit "use institution hours" choice.
"""

from collections.abc import Sequence
import csv
from dataclasses import dataclass
import io
import re
from typing import Any

from zeroclash.domain.models import (
    DAY_OPENS_AT_MINUTES,
    DAY_ORDER,
    SLOT_MINUTES,
    SLOTS_PER_DAY,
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


_DAY_ALIASES: dict[str, DayOfWeek] = {
    "MON": DayOfWeek.MON,
    "MONDAY": DayOfWeek.MON,
    "TUE": DayOfWeek.TUE,
    "TUES": DayOfWeek.TUE,
    "TUESDAY": DayOfWeek.TUE,
    "WED": DayOfWeek.WED,
    "WEDNESDAY": DayOfWeek.WED,
    "THU": DayOfWeek.THU,
    "THUR": DayOfWeek.THU,
    "THURS": DayOfWeek.THU,
    "THURSDAY": DayOfWeek.THU,
    "FRI": DayOfWeek.FRI,
    "FRIDAY": DayOfWeek.FRI,
    "SAT": DayOfWeek.SAT,
    "SATURDAY": DayOfWeek.SAT,
}

_RESOURCE_TYPE_ALIASES: dict[str, ResourceType] = {
    "lecture_hall": ResourceType.LECTURE_HALL,
    "lecture hall": ResourceType.LECTURE_HALL,
    "lecture": ResourceType.LECTURE_HALL,
    "hall": ResourceType.LECTURE_HALL,
    "classroom": ResourceType.LECTURE_HALL,
    "room": ResourceType.LECTURE_HALL,
    "computer_lab": ResourceType.COMPUTER_LAB,
    "computer lab": ResourceType.COMPUTER_LAB,
    "lab": ResourceType.COMPUTER_LAB,
    "seminar_room": ResourceType.SEMINAR_ROOM,
    "seminar room": ResourceType.SEMINAR_ROOM,
    "seminar": ResourceType.SEMINAR_ROOM,
    "projector": ResourceType.PROJECTOR,
    "microphone": ResourceType.MICROPHONE,
    "portable_speaker": ResourceType.PORTABLE_SPEAKER,
    "portable speaker": ResourceType.PORTABLE_SPEAKER,
    "computer_cart": ResourceType.COMPUTER_CART,
    "computer cart": ResourceType.COMPUTER_CART,
}


@dataclass(frozen=True)
class CsvImportPreview:
    """Validated preview of parsed CSV setup entities prior to loading into the draft."""

    groups: list[dict[str, Any]]
    instructors: list[dict[str, Any]]
    resources: list[dict[str, Any]]
    subjects: list[dict[str, Any]]
    total_weekly_classes: int
    total_weekly_hours: float
    errors: list[str]
    warnings: list[str]

    @property
    def sections_count(self) -> int:
        return len(self.groups)

    @property
    def instructors_count(self) -> int:
        return len(self.instructors)

    @property
    def rooms_count(self) -> int:
        return len(self.resources)

    @property
    def subjects_count(self) -> int:
        return len(self.subjects)

    @property
    def is_valid(self) -> bool:
        return not self.errors and bool(
            self.groups or self.instructors or self.resources or self.subjects
        )


def sample_bulk_import_csv() -> str:
    """Return a ready-to-use CSV template defining sections, teachers, rooms, and subjects."""
    return "\n".join(
        [
            "section,section_size,teacher,room,room_type,room_capacity,subject,weekly_hours,session_minutes,days",
            "BSCS-2A,45,Dr. Tariq,LH-101,lecture_hall,60,Programming Fundamentals,3,60,MON-FRI",
            "BSCS-2A,45,Dr. Ayesha,LH-101,lecture_hall,60,Calculus,3,60,MON-FRI",
            "BSCS-2A,45,Engr. Bilal,LAB-A,computer_lab,50,PF Lab,2,120,MON-FRI",
            "BSCS-4A,40,Ms. Sana,LH-102,lecture_hall,55,Database Systems,3,60,MON-FRI",
        ]
    )


def _normalize_csv_header(raw: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", raw.strip().lower()).strip("_")


def _cell(row: dict[str, str], *aliases: str) -> str:
    for alias in aliases:
        val = row.get(alias)
        if val is not None and val.strip():
            return val.strip()
    return ""


def _parse_int(value: str, label: str) -> int:
    try:
        parsed = int(value.strip())
    except ValueError as exc:
        raise ValueError(f"{label} must be a whole number, got '{value}'.") from exc
    if parsed <= 0:
        raise ValueError(f"{label} must be greater than zero, got {parsed}.")
    return parsed


def _parse_resource_type(raw: str) -> ResourceType:
    cleaned = raw.strip().lower().replace("-", "_")
    if cleaned in _RESOURCE_TYPE_ALIASES:
        return _RESOURCE_TYPE_ALIASES[cleaned]
    spaced = cleaned.replace("_", " ")
    if spaced in _RESOURCE_TYPE_ALIASES:
        return _RESOURCE_TYPE_ALIASES[spaced]
    return ResourceType(cleaned)


def _clock_to_slot(clock_str: str) -> int:
    m = re.fullmatch(r"(\d{1,2}):(\d{2})", clock_str.strip())
    if not m:
        raise ValueError(f"Invalid HH:MM time '{clock_str}'.")
    hours, minutes = int(m.group(1)), int(m.group(2))
    if minutes not in (0, 30):
        raise ValueError(f"Time '{clock_str}' must be on a 30-minute boundary (:00 or :30).")
    total_mins = hours * 60 + minutes
    slot = (total_mins - DAY_OPENS_AT_MINUTES) // SLOT_MINUTES
    if not (0 <= slot <= SLOTS_PER_DAY):
        raise ValueError(f"Time '{clock_str}' falls outside 08:00-18:00.")
    return slot


def _parse_day_token(token: str) -> DayOfWeek:
    key = token.strip().upper()
    if key not in _DAY_ALIASES:
        raise ValueError(f"Unknown day '{token}'. Use MON, TUE, WED, THU, FRI, SAT.")
    return _DAY_ALIASES[key]


def _parse_csv_availability(
    raw: str,
    *,
    use_institution_hours_when_omitted: bool,
    day_start_slot: int,
    day_end_slot: int,
    kind: str,
) -> dict[str, Any]:
    cleaned = raw.strip()
    if not cleaned:
        if use_institution_hours_when_omitted:
            return {"availability": [], "use_default": True}
        raise ValueError(
            f"Missing availability/days for {kind} (supply days/availability or tick "
            "'Use institution standard hours when availability column is omitted')."
        )
    if cleaned.lower() in {"standard", "institution", "institution_hours", "institution hours", "default", "all"}:
        return {"availability": [], "use_default": True}

    range_match = re.fullmatch(r"([A-Za-z]+)\s*-\s*([A-Za-z]+)", cleaned)
    if range_match:
        start_day = _parse_day_token(range_match.group(1))
        end_day = _parse_day_token(range_match.group(2))
        s_idx, e_idx = DAY_ORDER.index(start_day), DAY_ORDER.index(end_day)
        if s_idx > e_idx:
            raise ValueError(f"Day range '{cleaned}' is out of order.")
        return {
            "availability": [
                {
                    "day": DAY_ORDER[idx].value,
                    "start_slot": day_start_slot,
                    "end_slot": day_end_slot,
                }
                for idx in range(s_idx, e_idx + 1)
            ],
            "use_default": False,
        }

    windows: list[dict[str, Any]] = []
    seen_days: set[str] = set()
    for part in re.split(r"[;|,]+", cleaned):
        part = part.strip()
        if not part:
            continue
        win_match = re.fullmatch(r"([A-Za-z]+)\s+(\d{1,2}:\d{2})\s*-\s*(\d{1,2}:\d{2})", part)
        if win_match:
            day = _parse_day_token(win_match.group(1))
            s_slot = _clock_to_slot(win_match.group(2))
            e_slot = _clock_to_slot(win_match.group(3))
            if s_slot >= e_slot:
                raise ValueError(f"Availability window '{part}' start must precede end.")
            windows.append({"day": day.value, "start_slot": s_slot, "end_slot": e_slot})
        else:
            day = _parse_day_token(part)
            if day.value not in seen_days:
                seen_days.add(day.value)
                windows.append(
                    {"day": day.value, "start_slot": day_start_slot, "end_slot": day_end_slot}
                )
    if not windows:
        raise ValueError(f"Could not parse availability '{raw}'.")
    return {"availability": windows, "use_default": False}


def _resolve_weekly_schedule(
    *,
    weekly_hours_raw: str,
    sessions_raw: str,
    duration_slots_raw: str,
    session_minutes_raw: str,
    default_period_slots: int,
) -> tuple[int, int]:
    """Resolve `(sessions_per_week, duration_slots)` from weekly hours or explicit counts."""
    explicit_dur: int | None = None
    if duration_slots_raw:
        explicit_dur = _parse_int(duration_slots_raw, "duration_slots")
        if explicit_dur > SLOTS_PER_DAY:
            raise ValueError(f"duration_slots ({explicit_dur}) exceeds {SLOTS_PER_DAY}.")
    elif session_minutes_raw:
        mins = _parse_int(session_minutes_raw, "session_minutes")
        if mins % SLOT_MINUTES != 0:
            raise ValueError(f"session_minutes ({mins}) must be a multiple of 30.")
        explicit_dur = mins // SLOT_MINUTES
        if explicit_dur > SLOTS_PER_DAY:
            raise ValueError(f"session_minutes ({mins}) exceeds daily maximum.")

    if sessions_raw:
        sessions = _parse_int(sessions_raw, "sessions_per_week")
        if sessions > SLOTS_PER_DAY:
            raise ValueError(f"sessions_per_week ({sessions}) exceeds {SLOTS_PER_DAY}.")
        dur = explicit_dur if explicit_dur is not None else default_period_slots
        return sessions, dur

    if not weekly_hours_raw:
        raise ValueError("Specify weekly_hours (or sessions_per_week).")

    try:
        hours = float(weekly_hours_raw)
    except ValueError as exc:
        raise ValueError(f"weekly_hours must be numeric, got '{weekly_hours_raw}'.") from exc
    if hours <= 0:
        raise ValueError(f"weekly_hours must be positive, got {hours}.")

    total_minutes = round(hours * 60)
    if abs(hours * 60 - total_minutes) > 1e-4 or total_minutes % SLOT_MINUTES != 0:
        raise ValueError(
            f"weekly_hours ({weekly_hours_raw}) must be a multiple of 0.5 hours (30 min)."
        )
    total_slots = total_minutes // SLOT_MINUTES

    if explicit_dur is not None:
        if total_slots % explicit_dur != 0:
            raise ValueError(
                f"weekly_hours={weekly_hours_raw} ({total_minutes} min) does not divide evenly "
                f"by {explicit_dur * 30}-minute sessions."
            )
        sessions = total_slots // explicit_dur
        dur = explicit_dur
    elif total_slots % default_period_slots == 0:
        sessions = total_slots // default_period_slots
        dur = default_period_slots
    elif total_slots == 3:
        sessions, dur = 1, 3
    elif total_slots % 2 == 0:
        sessions, dur = total_slots // 2, 2
    else:
        sessions, dur = 1, total_slots

    if not (1 <= sessions <= SLOTS_PER_DAY and 1 <= dur <= SLOTS_PER_DAY):
        raise ValueError(
            f"Resolved {sessions} session(s) x {dur * 30} min is outside valid bounds."
        )
    return sessions, dur


def _split_list(raw: str) -> list[str]:
    return [part.strip() for part in re.split(r"[;|]+", raw) if part.strip()]


def parse_setup_csv(
    csv_text: str,
    *,
    use_institution_hours_when_omitted: bool = False,
    default_period_slots: int = 2,
    working_days: Sequence[str] | None = None,
    day_start_slot: int = 0,
    day_end_slot: int = SLOTS_PER_DAY,
) -> CsvImportPreview:
    """Parse and validate bulk setup CSV (curriculum rows or entity-typed rows)."""
    cleaned_text = csv_text.lstrip("\ufeff").strip()
    if not cleaned_text:
        return CsvImportPreview([], [], [], [], 0, 0.0, ["Paste or upload non-empty CSV data."], [])

    reader = csv.DictReader(io.StringIO(cleaned_text))
    if not reader.fieldnames:
        return CsvImportPreview([], [], [], [], 0, 0.0, ["CSV header row is missing."], [])

    norm_fields = [_normalize_csv_header(f or "") for f in reader.fieldnames]
    groups_map: dict[str, dict[str, Any]] = {}
    instructors_map: dict[str, dict[str, Any]] = {}
    resources_map: dict[str, dict[str, Any]] = {}
    subjects_list: list[dict[str, Any]] = []
    seen_subject_keys: set[tuple[str, str]] = set()
    errors: list[str] = []
    warnings: list[str] = []

    is_typed_csv = any(k in norm_fields for k in ("record_type", "entity_type", "kind"))
    default_days_list = list(working_days or [d.value for d in DAY_ORDER[:5]])

    def _avail_from_str(avail_str: str, label: str) -> dict[str, Any]:
        if avail_str:
            return _parse_csv_availability(
                avail_str,
                use_institution_hours_when_omitted=use_institution_hours_when_omitted,
                day_start_slot=day_start_slot,
                day_end_slot=day_end_slot,
                kind=label,
            )
        if use_institution_hours_when_omitted:
            return {"availability": [], "use_default": True}
        return _parse_csv_availability(
            ",".join(default_days_list) if working_days else "",
            use_institution_hours_when_omitted=use_institution_hours_when_omitted,
            day_start_slot=day_start_slot,
            day_end_slot=day_end_slot,
            kind=label,
        )

    for row_num, raw_row in enumerate(reader, start=2):
        row = {
            _normalize_csv_header(k or ""): (v or "").strip()
            for k, v in raw_row.items()
            if k is not None
        }
        if not any(row.values()):
            continue

        try:
            if is_typed_csv:
                kind = _cell(row, "record_type", "entity_type", "kind").lower()
                if kind in ("section", "group"):
                    name = _cell(row, "name", "section", "section_name", "group")
                    if not name:
                        raise ValueError("Section name is required.")
                    size = _parse_int(_cell(row, "size", "section_size", "students", "size_or_capacity"), "section size")
                    avail = _avail_from_str(_cell(row, "availability", "days"), f"section '{name}'")
                    key = name.casefold()
                    if key in groups_map:
                        raise ValueError(f"Duplicate section '{name}'.")
                    groups_map[key] = {
                        "name": name,
                        "size": size,
                        "department": _cell(row, "department"),
                        "program": _cell(row, "program"),
                        "academic_level": _cell(row, "academic_level", "level", "year", "semester"),
                        "section": _cell(row, "section_label"),
                        "availability": avail,
                    }
                elif kind in ("teacher", "instructor", "faculty"):
                    name = _cell(row, "name", "teacher", "instructor")
                    if not name:
                        raise ValueError("Teacher name is required.")
                    role = _cell(row, "role", "role_or_type") or "faculty"
                    max_hrs_raw = _cell(row, "max_weekly_hours", "max_hours")
                    max_slots = round(float(max_hrs_raw) * 2) if max_hrs_raw else None
                    avail = _avail_from_str(_cell(row, "availability", "days"), f"teacher '{name}'")
                    key = name.casefold()
                    if key in instructors_map:
                        raise ValueError(f"Duplicate teacher '{name}'.")
                    instructors_map[key] = {
                        "name": name,
                        "role": role,
                        "max_weekly_slots": max_slots,
                        "availability": avail,
                    }
                elif kind in ("room", "resource", "lab", "equipment"):
                    name = _cell(row, "name", "room", "room_name", "resource")
                    if not name:
                        raise ValueError("Room/resource name is required.")
                    rtype_raw = _cell(row, "room_type", "resource_type", "role_or_type", "type")
                    if not rtype_raw:
                        raise ValueError(f"Room type is required for '{name}'.")
                    rtype = _parse_resource_type(rtype_raw)
                    cap = _parse_int(_cell(row, "capacity", "room_capacity", "size", "size_or_capacity"), "room capacity")
                    avail = _avail_from_str(_cell(row, "availability", "days"), f"room '{name}'")
                    key = name.casefold()
                    if key in resources_map:
                        raise ValueError(f"Duplicate room '{name}'.")
                    resources_map[key] = {
                        "name": name,
                        "resource_type": rtype.value,
                        "capacity": cap,
                        "availability": avail,
                    }
                elif kind in ("subject", "course"):
                    subj_name = _cell(row, "subject", "course", "name", "title")
                    sec_name = _cell(row, "section", "section_name", "group")
                    teacher_names = _split_list(_cell(row, "teacher", "teachers", "instructor", "instructors"))
                    if not subj_name or not sec_name or not teacher_names:
                        raise ValueError("Subject row requires subject, section, and teacher.")
                    co_names = _split_list(_cell(row, "co_teacher", "co_teachers", "co_instructor", "co_instructors"))
                    sessions, dur = _resolve_weekly_schedule(
                        weekly_hours_raw=_cell(row, "weekly_hours", "hours_per_week", "hours"),
                        sessions_raw=_cell(row, "sessions_per_week", "sessions"),
                        duration_slots_raw=_cell(row, "duration_slots", "slots"),
                        session_minutes_raw=_cell(row, "session_minutes", "duration_minutes", "minutes"),
                        default_period_slots=default_period_slots,
                    )
                    rtype = _parse_resource_type(_cell(row, "room_type", "required_resource_type", "role_or_type") or "lecture_hall")
                    equip = [_parse_resource_type(e).value for e in _split_list(_cell(row, "equipment", "additional_resource_types"))]
                    allow_auto = _cell(row, "allow_automatic_substitution").lower() in ("true", "yes", "1")
                    sub_key = (sec_name.casefold(), subj_name.casefold())
                    if sub_key in seen_subject_keys:
                        raise ValueError(f"Duplicate subject '{subj_name}' for section '{sec_name}'.")
                    seen_subject_keys.add(sub_key)
                    subjects_list.append(
                        {
                            "subject": subj_name,
                            "section_name": sec_name,
                            "teacher_names": teacher_names,
                            "co_teacher_names": co_names,
                            "sessions_per_week": sessions,
                            "duration_slots": dur,
                            "required_resource_type": rtype.value,
                            "additional_resource_types": equip,
                            "allow_automatic_substitution": allow_auto,
                        }
                    )
                else:
                    raise ValueError(f"Unknown record_type '{kind}'. Use section, teacher, room, or subject.")
                continue

            # Curriculum CSV row (each row defines/reuses section, teacher, optional room, and subject).
            sec_name = _cell(row, "section", "section_name", "group", "group_name")
            teacher_raw = _cell(row, "teacher", "teachers", "instructor", "instructors", "faculty")
            subj_name = _cell(row, "subject", "course", "title", "course_title")
            if not sec_name:
                raise ValueError("section column value is required.")
            if not teacher_raw:
                raise ValueError("teacher column value is required.")
            if not subj_name:
                raise ValueError("subject column value is required.")

            shared_avail_str = _cell(row, "availability", "days")
            sec_avail_str = _cell(row, "section_availability") or shared_avail_str
            teach_avail_str = _cell(row, "teacher_availability", "instructor_availability") or shared_avail_str
            room_avail_str = _cell(row, "room_availability") or shared_avail_str

            sec_key = sec_name.casefold()
            size_str = _cell(row, "section_size", "size", "students", "student_count")
            if sec_key not in groups_map:
                if not size_str:
                    raise ValueError(f"section_size is required on first row for section '{sec_name}'.")
                size = _parse_int(size_str, f"section_size for '{sec_name}'")
                sec_avail = _avail_from_str(sec_avail_str, f"section '{sec_name}'")
                groups_map[sec_key] = {
                    "name": sec_name,
                    "size": size,
                    "department": _cell(row, "department"),
                    "program": _cell(row, "program"),
                    "academic_level": _cell(row, "academic_level", "level", "year", "semester"),
                    "section": _cell(row, "section_label"),
                    "availability": sec_avail,
                }
            elif size_str:
                size = _parse_int(size_str, f"section_size for '{sec_name}'")
                if groups_map[sec_key]["size"] != size:
                    raise ValueError(
                        f"Conflicting section_size for '{sec_name}': {groups_map[sec_key]['size']} vs {size}."
                    )

            teacher_names = _split_list(teacher_raw)
            co_names = _split_list(_cell(row, "co_teacher", "co_teachers", "co_instructor", "co_instructors"))
            role = _cell(row, "role", "teacher_role") or "faculty"
            for t_name in (*teacher_names, *co_names):
                t_key = t_name.casefold()
                if t_key not in instructors_map:
                    t_avail = _avail_from_str(teach_avail_str, f"teacher '{t_name}'")
                    instructors_map[t_key] = {
                        "name": t_name,
                        "role": role,
                        "max_weekly_slots": None,
                        "availability": t_avail,
                    }

            rtype_raw = _cell(row, "room_type", "required_resource_type")
            rtype = _parse_resource_type(rtype_raw or "lecture_hall")
            room_name = _cell(row, "room", "room_name", "resource")
            if room_name:
                r_key = room_name.casefold()
                cap_str = _cell(row, "room_capacity", "capacity")
                if r_key not in resources_map:
                    if not cap_str:
                        raise ValueError(f"room_capacity is required on first row for room '{room_name}'.")
                    cap = _parse_int(cap_str, f"room_capacity for '{room_name}'")
                    r_avail = _avail_from_str(room_avail_str, f"room '{room_name}'")
                    resources_map[r_key] = {
                        "name": room_name,
                        "resource_type": rtype.value,
                        "capacity": cap,
                        "availability": r_avail,
                    }
                else:
                    if cap_str:
                        cap = _parse_int(cap_str, f"room_capacity for '{room_name}'")
                        if resources_map[r_key]["capacity"] != cap:
                            raise ValueError(
                                f"Conflicting capacity for room '{room_name}': {resources_map[r_key]['capacity']} vs {cap}."
                            )
                    if rtype_raw and resources_map[r_key]["resource_type"] != rtype.value:
                        raise ValueError(
                            f"Conflicting room_type for room '{room_name}': {resources_map[r_key]['resource_type']} vs {rtype.value}."
                        )

            sessions, dur = _resolve_weekly_schedule(
                weekly_hours_raw=_cell(row, "weekly_hours", "hours_per_week", "hours"),
                sessions_raw=_cell(row, "sessions_per_week", "sessions"),
                duration_slots_raw=_cell(row, "duration_slots", "slots"),
                session_minutes_raw=_cell(row, "session_minutes", "duration_minutes", "minutes"),
                default_period_slots=default_period_slots,
            )
            equip = [_parse_resource_type(e).value for e in _split_list(_cell(row, "equipment", "additional_resource_types"))]
            allow_auto = _cell(row, "allow_automatic_substitution").lower() in ("true", "yes", "1")
            sub_key = (sec_key, subj_name.casefold())
            if sub_key in seen_subject_keys:
                raise ValueError(f"Duplicate subject '{subj_name}' for section '{sec_name}'.")
            seen_subject_keys.add(sub_key)
            subjects_list.append(
                {
                    "subject": subj_name,
                    "section_name": sec_name,
                    "teacher_names": teacher_names,
                    "co_teacher_names": co_names,
                    "sessions_per_week": sessions,
                    "duration_slots": dur,
                    "required_resource_type": rtype.value,
                    "additional_resource_types": equip,
                    "allow_automatic_substitution": allow_auto,
                }
            )
        except ValueError as exc:
            errors.append(f"Row {row_num}: {exc}")

    # Cross-check typed CSV subject references.
    for subj in subjects_list:
        if subj["section_name"].casefold() not in groups_map:
            errors.append(
                f"Subject '{subj['subject']}' references unknown section '{subj['section_name']}'."
            )
        for t_name in (*subj["teacher_names"], *subj["co_teacher_names"]):
            if t_name.casefold() not in instructors_map:
                errors.append(
                    f"Subject '{subj['subject']}' references unknown teacher '{t_name}'."
                )

    if not errors and subjects_list and not resources_map:
        errors.append("CSV defines subjects/sections/teachers but no rooms. Include room and room_capacity.")

    total_classes = sum(int(s["sessions_per_week"]) for s in subjects_list)
    total_hours = sum(int(s["sessions_per_week"]) * int(s["duration_slots"]) * 0.5 for s in subjects_list)
    if not errors and total_classes == 0:
        warnings.append("No weekly subjects/classes found in CSV.")

    return CsvImportPreview(
        groups=list(groups_map.values()),
        instructors=list(instructors_map.values()),
        resources=list(resources_map.values()),
        subjects=subjects_list,
        total_weekly_classes=total_classes,
        total_weekly_hours=total_hours,
        errors=errors,
        warnings=warnings,
    )


def load_csv_import_into_draft(
    draft: dict[str, Any],
    preview: CsvImportPreview,
    *,
    replace_existing_entries: bool = True,
) -> dict[str, Any]:
    """Apply a validated CsvImportPreview onto a setup draft and return summary counts."""
    if preview.errors:
        raise ValueError("Cannot load CSV with validation errors:\n" + "\n".join(preview.errors))

    working = empty_draft()
    working["profile"] = draft.get("profile")
    if not replace_existing_entries:
        for coll in DRAFT_COLLECTIONS:
            working[coll] = [dict(item) for item in draft.get(coll, [])]
        working["next_ref"] = int(draft.get("next_ref", 1))

    group_ref_by_name = {g["name"].casefold(): g["ref"] for g in working["groups"]}
    teacher_ref_by_name = {p["name"].casefold(): p["ref"] for p in working["instructors"]}
    resource_ref_by_name = {r["name"].casefold(): r["ref"] for r in working["resources"]}

    for g in preview.groups:
        key = g["name"].casefold()
        if key not in group_ref_by_name:
            group_ref_by_name[key] = add_group(working, **g)

    for p in preview.instructors:
        key = p["name"].casefold()
        if key not in teacher_ref_by_name:
            teacher_ref_by_name[key] = add_instructor(working, **p)

    for r in preview.resources:
        key = r["name"].casefold()
        if key not in resource_ref_by_name:
            resource_ref_by_name[key] = add_resource(working, **r)

    for s in preview.subjects:
        g_ref = group_ref_by_name[s["section_name"].casefold()]
        lead_refs = [teacher_ref_by_name[n.casefold()] for n in s["teacher_names"]]
        co_refs = [teacher_ref_by_name[n.casefold()] for n in s["co_teacher_names"]]
        add_subject(
            working,
            subject=s["subject"],
            group_refs=[g_ref],
            instructor_refs=lead_refs,
            co_instructor_refs=co_refs,
            sessions_per_week=s["sessions_per_week"],
            duration_slots=s["duration_slots"],
            required_resource_type=s["required_resource_type"],
            additional_resource_types=s["additional_resource_types"],
            allow_automatic_substitution=s["allow_automatic_substitution"],
        )

    for key in (*DRAFT_COLLECTIONS, "next_ref"):
        draft[key] = working[key]

    return {
        "sections": len(working["groups"]),
        "instructors": len(working["instructors"]),
        "resources": len(working["resources"]),
        "subjects": len(working["subjects"]),
        "weekly_classes": sum(s["sessions_per_week"] for s in working["subjects"]),
    }
