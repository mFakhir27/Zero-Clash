"""Focused tests for solver academic pacing, CSV bulk import, ICS/XLSX exports, and agent guards."""

from collections import defaultdict
import io
from pathlib import Path
from types import SimpleNamespace
import xml.etree.ElementTree as ET
import zipfile

from streamlit.testing.v1 import AppTest

from zeroclash.agent.prompts import build_system_instruction
from zeroclash.agent.runtime import ZeroClashAgentRuntime
from zeroclash.agent.tools import AgentToolExecutor
from zeroclash.config import Settings
from zeroclash.data import build_cs_department_seed
from zeroclash.domain import (
    SLOTS_PER_DAY,
    Activity,
    DayOfWeek,
    Group,
    InstitutionProfile,
    InstitutionType,
    Person,
    ProposalStatus,
    Resource,
    ResourceType,
    ScheduleState,
    TimeWindow,
)
from zeroclash.domain.requests import GenerateTimetableRequest
from zeroclash.repository import LocalJsonRepository
from zeroclash.services import SchedulerService
from zeroclash.solver import SolverOutcomeStatus, solve_schedule
from zeroclash.ui import export_timetable_ics, export_timetable_xlsx
from zeroclash.ui.workspace_draft import (
    build_workspace_request,
    empty_draft,
    load_csv_import_into_draft,
    make_profile,
    parse_setup_csv,
)

APP_PATH = str(Path(__file__).resolve().parents[1] / "src" / "zeroclash" / "ui" / "app.py")


def _max_consecutive_classes_for_group_on_day(
    assignments: list, activities_by_id: dict[str, Activity], group_id: str, day: DayOfWeek
) -> int:
    day_items = sorted(
        (
            (a.start_slot, a.end_slot)
            for a in assignments
            if activities_by_id[a.activity_id].group_id == group_id and a.day == day
        ),
        key=lambda pair: pair[0],
    )
    if not day_items:
        return 0
    best = 1
    streak = 1
    for idx in range(1, len(day_items)):
        if day_items[idx][0] == day_items[idx - 1][1]:
            streak += 1
            best = max(best, streak)
        else:
            streak = 1
    return best


# --------------------------------------------------------------------------- #
# 1. Solver Academic Pacing Preferences
# --------------------------------------------------------------------------- #


def test_solver_avoids_more_than_three_consecutive_classes_for_section_when_feasible() -> None:
    """Stage 2 prevents > 3 back-to-back classes for one section when gaps or other days exist."""
    windows = [TimeWindow(day=DayOfWeek.MON, start_slot=0, end_slot=10), TimeWindow(day=DayOfWeek.TUE, start_slot=0, end_slot=10)]
    people = [Person(id=f"p{i}", name=f"Teacher {i}", availability=windows) for i in range(5)]
    activities = [
        Activity(
            id=f"a{i}",
            title=f"Course {i}",
            person_id=f"p{i}",
            group_id="g1",
            duration_slots=2,
            required_resource_type=ResourceType.LECTURE_HALL,
            preferred_days=[DayOfWeek.MON],
        )
        for i in range(5)
    ]
    state = ScheduleState(
        revision_number=1,
        timezone="Asia/Karachi",
        people=people,
        groups=[Group(id="g1", name="BSCS-2A", size=40, availability=windows)],
        resources=[
            Resource(
                id="r1",
                name="LH-101",
                resource_type=ResourceType.LECTURE_HALL,
                capacity=60,
                operating_hours=windows,
            )
        ],
        activities=activities,
        assignments=[],
    )

    result = solve_schedule(state)
    assert result.status is SolverOutcomeStatus.OPTIMAL
    by_id = {a.id: a for a in activities}
    for day in (DayOfWeek.MON, DayOfWeek.TUE):
        assert _max_consecutive_classes_for_group_on_day(result.assignments, by_id, "g1", day) <= 3


def test_solver_softens_consecutive_rule_when_strict_feasibility_requires_it() -> None:
    """If only 4 consecutive slots exist, the soft rule yields to feasibility."""
    windows = [TimeWindow(day=DayOfWeek.MON, start_slot=0, end_slot=8)]
    people = [Person(id=f"p{i}", name=f"Teacher {i}", availability=windows) for i in range(4)]
    activities = [
        Activity(
            id=f"a{i}",
            title=f"Course {i}",
            person_id=f"p{i}",
            group_id="g1",
            duration_slots=2,
            required_resource_type=ResourceType.LECTURE_HALL,
        )
        for i in range(4)
    ]
    state = ScheduleState(
        revision_number=1,
        timezone="Asia/Karachi",
        people=people,
        groups=[Group(id="g1", name="BSCS-2A", size=40, availability=windows)],
        resources=[
            Resource(
                id="r1",
                name="LH-101",
                resource_type=ResourceType.LECTURE_HALL,
                capacity=60,
                operating_hours=windows,
            )
        ],
        activities=activities,
        assignments=[],
    )

    result = solve_schedule(state)
    assert result.status is SolverOutcomeStatus.OPTIMAL
    assert len(result.assignments) == 4


def test_solver_avoids_zero_free_periods_for_teacher_on_teaching_day_when_feasible() -> None:
    """Stage 2 leaves a teacher at least one free period on days they teach when possible."""
    windows = [
        TimeWindow(day=DayOfWeek.MON, start_slot=0, end_slot=6),
        TimeWindow(day=DayOfWeek.TUE, start_slot=0, end_slot=6),
    ]
    groups = [Group(id=f"g{i}", name=f"Sec-{i}", size=25, availability=windows) for i in range(4)]
    resources = [
        Resource(
            id=f"r{i}",
            name=f"LH-{i}",
            resource_type=ResourceType.LECTURE_HALL,
            capacity=40,
            operating_hours=windows,
        )
        for i in range(2)
    ]
    activities = [
        Activity(
            id=f"a{i}",
            title=f"Course {i}",
            person_id="p1",
            group_id=f"g{i}",
            duration_slots=2,
            required_resource_type=ResourceType.LECTURE_HALL,
            preferred_days=[DayOfWeek.MON],
        )
        for i in range(4)
    ]
    state = ScheduleState(
        revision_number=1,
        timezone="Asia/Karachi",
        people=[Person(id="p1", name="Dr. Busy", availability=windows)],
        groups=groups,
        resources=resources,
        activities=activities,
        assignments=[],
    )

    result = solve_schedule(state)
    assert result.status is SolverOutcomeStatus.OPTIMAL
    slots_by_day: dict[DayOfWeek, int] = defaultdict(int)
    for assign in result.assignments:
        slots_by_day[assign.day] += assign.end_slot - assign.start_slot
    # With 6 open slots/day and 2-slot periods, each teaching day retains >= 2 free slots.
    assert slots_by_day[DayOfWeek.MON] <= 4
    assert slots_by_day[DayOfWeek.TUE] <= 4
    assert slots_by_day[DayOfWeek.MON] + slots_by_day[DayOfWeek.TUE] == 8


def test_solver_softens_teacher_free_period_rule_when_strict_feasibility_requires_it() -> None:
    """If a teacher must fill every slot on their only available day, the solver still succeeds."""
    windows = [TimeWindow(day=DayOfWeek.MON, start_slot=0, end_slot=6)]
    groups = [Group(id=f"g{i}", name=f"Sec-{i}", size=25, availability=windows) for i in range(3)]
    activities = [
        Activity(
            id=f"a{i}",
            title=f"Course {i}",
            person_id="p1",
            group_id=f"g{i}",
            duration_slots=2,
            required_resource_type=ResourceType.LECTURE_HALL,
        )
        for i in range(3)
    ]
    state = ScheduleState(
        revision_number=1,
        timezone="Asia/Karachi",
        people=[Person(id="p1", name="Dr. Full", availability=windows)],
        groups=groups,
        resources=[
            Resource(
                id="r1",
                name="LH-1",
                resource_type=ResourceType.LECTURE_HALL,
                capacity=40,
                operating_hours=windows,
            )
        ],
        activities=activities,
        assignments=[],
    )

    result = solve_schedule(state)
    assert result.status is SolverOutcomeStatus.OPTIMAL
    assert len(result.assignments) == 3


# --------------------------------------------------------------------------- #
# 2. CSV Bulk Import (30+ classes & UI integration)
# --------------------------------------------------------------------------- #


def test_csv_bulk_import_supports_30_plus_classes_and_full_generation(tmp_path: Path) -> None:
    """CSV bulk import loads 30+ weekly classes into a draft and solves end-to-end."""
    rows = ["section,section_size,teacher,room,room_type,room_capacity,subject,weekly_hours,session_minutes,days"]
    sections = ["BSCS-2A", "BSCS-2B", "BSCS-4A", "BSCS-4B", "BSCS-6A"]
    teachers = ["Dr. Tariq", "Dr. Ayesha", "Prof. Kamran", "Engr. Bilal", "Ms. Sana", "Dr. Nadia"]
    rooms = [
        ("LH-101", "lecture_hall", 60),
        ("LH-102", "lecture_hall", 60),
        ("LH-103", "lecture_hall", 60),
        ("LAB-A", "computer_lab", 55),
    ]
    subjects = [
        ("Mathematics", 2, "lecture_hall"),
        ("Programming", 2, "lecture_hall"),
        ("Programming Lab", 2, "computer_lab"),
        ("Databases", 2, "lecture_hall"),
    ]
    t_idx = 0
    r_idx = 0
    for sec in sections:
        for subj_name, hrs, rtype in subjects:
            room_name, room_rtype, cap = (
                rooms[3] if rtype == "computer_lab" else rooms[r_idx % 3]
            )
            r_idx += 1
            teacher = teachers[t_idx % len(teachers)]
            t_idx += 1
            rows.append(
                f"{sec},45,{teacher},{room_name},{room_rtype},{cap},{subj_name},{hrs},60,MON-SAT"
            )

    csv_text = "\n".join(rows)
    preview = parse_setup_csv(csv_text)
    assert not preview.errors, preview.errors
    assert preview.sections_count == 5
    assert preview.total_weekly_classes == 40  # 5 sections * 4 subjects * 2 sessions/week >= 30

    draft = empty_draft()
    draft["profile"] = make_profile(
        name="Bulk Import University",
        institution_type=InstitutionType.UNIVERSITY.value,
        timezone="Asia/Karachi",
        working_days=[d.value for d in DayOfWeek],
        day_start_slot=0,
        day_end_slot=18,
        default_period_slots=2,
        include_jummah=True,
    )
    counts = load_csv_import_into_draft(draft, preview)
    assert counts["weekly_classes"] == 40

    req = build_workspace_request(draft, confirm_replace_existing=True)
    repo = LocalJsonRepository(tmp_path / "bulk_store.json")
    service = SchedulerService(repository=repo)
    ws = service.create_institution_workspace(req, actor="human")
    assert ws.activities_created == 40

    proposal = service.generate_full_timetable(GenerateTimetableRequest(reason="Bulk CSV gen"))
    assert proposal.validation_passed is True, proposal.validation_errors
    assert len(proposal.proposed_state.assignments) == 40


def test_csv_bulk_import_typed_format_and_validation_errors() -> None:
    """Entity-typed CSVs parse cleanly and invalid CSV rows report line-numbered errors."""
    typed_csv = "\n".join(
        [
            "record_type,name,size_or_capacity,role_or_type,section,teacher,weekly_hours,session_minutes,room_type,days",
            "section,ICS-1A,40,,,,,,,MON-FRI",
            "teacher,Ms. Hina,,faculty,,,,,,MON-FRI",
            "room,Room-1,50,lecture_hall,,,,,,MON-FRI",
            "subject,Physics,,,ICS-1A,Ms. Hina,3,60,lecture_hall,",
        ]
    )
    preview = parse_setup_csv(typed_csv)
    assert preview.is_valid
    assert preview.total_weekly_classes == 3

    bad_csv = "\n".join(
        [
            "section,section_size,teacher,room,room_type,room_capacity,subject,weekly_hours",
            "BSCS-2A,0,Dr. A,LH-1,lecture_hall,50,Calc,3",
        ]
    )
    bad_preview = parse_setup_csv(bad_csv, use_institution_hours_when_omitted=False)
    assert not bad_preview.is_valid
    assert any("Row 2" in err for err in bad_preview.errors)


def test_csv_bulk_import_ui_paste_preview_and_load_via_apptest(tmp_path: Path) -> None:
    """Administrator can paste CSV rows in Setup, preview counts, and load into setup draft."""
    store = tmp_path / "csv_ui_store.json"
    repo = LocalJsonRepository(store)
    repo.initialize_if_empty(build_cs_department_seed())
    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.session_state["zc_settings"] = Settings(
        _env_file=None, gemini_api_key="", zeroclash_local_db_path=store
    )
    at.session_state["zc_repository"] = repo
    at.session_state["zc_service"] = SchedulerService(repository=repo)
    at.run()
    assert not at.exception, at.exception

    # Default text_area remains strictly zc_copilot_text_input.
    assert [area.key for area in at.text_area] == ["zc_copilot_text_input"]

    at.radio(key="zc_csv_input_mode").set_value("Paste CSV rows").run()
    csv_payload = "\n".join(
        [
            "section,section_size,teacher,room,room_type,room_capacity,subject,weekly_hours,session_minutes",
            "ICS-1A,40,Ms. Hina,Room-1,lecture_hall,50,Math,3,60",
            "ICS-1A,40,Mr. Ali,Room-1,lecture_hall,50,English,2,60",
        ]
    )
    at.text_area(key="zc_csv_paste_input").set_value(csv_payload).run()
    assert any("5 weekly class(es)" in m.value for m in at.markdown)

    at.button(key="btn_load_csv_into_draft").click().run()
    assert not at.exception, at.exception
    draft = at.session_state["zc_workspace_draft"]
    assert len(draft["groups"]) == 1
    assert len(draft["instructors"]) == 2
    assert len(draft["resources"]) == 1
    assert len(draft["subjects"]) == 2


# --------------------------------------------------------------------------- #
# 3. Native iCal (.ics) and Excel (.xlsx) Exports
# --------------------------------------------------------------------------- #


def test_export_timetable_ics_produces_valid_rfc5545_vevents() -> None:
    """iCalendar export produces RFC 5545 VCALENDAR with one VEVENT per scheduled class."""
    state = build_cs_department_seed()
    ics = export_timetable_ics(state)

    assert "\r\n" in ics
    assert "BEGIN:VCALENDAR\r\n" in ics
    assert "VERSION:2.0\r\n" in ics
    assert "END:VCALENDAR\r\n" in ics
    assert ics.count("BEGIN:VEVENT") == len(state.assignments)
    assert ics.count("END:VEVENT") == len(state.assignments)
    assert "DTSTART;TZID=Asia/Karachi:" in ics
    assert "RRULE:FREQ=WEEKLY;BYDAY=" in ics
    assert "Programming Fundamentals (BSCS-2A)" in ics

    unscheduled = state.model_copy(deep=True, update={"assignments": []})
    empty_ics = export_timetable_ics(unscheduled)
    assert "BEGIN:VCALENDAR\r\n" in empty_ics
    assert "BEGIN:VEVENT" not in empty_ics


def test_export_timetable_xlsx_produces_valid_openxml_workbook_via_stdlib() -> None:
    """Excel export creates a genuine well-formed OOXML .xlsx ZIP archive using stdlib only."""
    state = build_cs_department_seed()
    xlsx_bytes = export_timetable_xlsx(state)
    assert xlsx_bytes[:2] == b"PK"

    with zipfile.ZipFile(io.BytesIO(xlsx_bytes), "r") as zf:
        names = set(zf.namelist())
        assert {
            "[Content_Types].xml",
            "_rels/.rels",
            "xl/workbook.xml",
            "xl/_rels/workbook.xml.rels",
            "xl/styles.xml",
            "xl/worksheets/sheet1.xml",
            "xl/worksheets/sheet2.xml",
        } <= names

        for xml_name in names:
            ET.fromstring(zf.read(xml_name))

        wb_xml = zf.read("xl/workbook.xml").decode("utf-8")
        assert "Timetable" in wb_xml
        assert "Weekly Schedule" in wb_xml

        sheet1_xml = zf.read("xl/worksheets/sheet1.xml").decode("utf-8")
        assert "Programming Fundamentals" in sheet1_xml
        assert "BSCS-2A" in sheet1_xml

        sheet2_xml = zf.read("xl/worksheets/sheet2.xml").decode("utf-8")
        assert "Jummah prayer break" in sheet2_xml


# --------------------------------------------------------------------------- #
# 4. Agent Preview, Multi-Disruption & Bulk-Delete Guards
# --------------------------------------------------------------------------- #


def _fake_interaction(interaction_id: str, steps: list[dict]):
    return SimpleNamespace(id=interaction_id, status="completed", steps=steps, output_text=None)


class _ScriptedOfflineClient:
    def __init__(self, handler) -> None:
        self.vertexai = False
        self.calls: list[dict] = []
        self._handler = handler
        self.models = SimpleNamespace(get=lambda model: {"name": model})
        self.interactions = SimpleNamespace(create=self._create)

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        return self._handler(len(self.calls), kwargs)


def test_autonomous_preview_before_saving_stages_pending_proposal(tmp_path: Path) -> None:
    """When user asks to preview/see impact before saving, autonomous mode stages PENDING."""
    repo = LocalJsonRepository(tmp_path / "preview_store.json")
    repo.initialize_if_empty(build_cs_department_seed())
    service = SchedulerService(repository=repo)
    settings = Settings(_env_file=None, gemini_api_key="test-key", agent_execution_mode="autonomous")

    def handler(idx: int, _kwargs: dict):
        if idx == 1:
            return _fake_interaction(
                "int_1",
                [
                    {
                        "type": "function_call",
                        "id": "call_upd",
                        "name": "propose_update",
                        "arguments": {
                            "activity_id": "act_bscs4a_db",
                            "preferred_days": ["WED"],
                            "allow_move_others": False,
                        },
                    }
                ],
            )
        return _fake_interaction(
            "int_2",
            [{"type": "model_output", "content": [{"type": "text", "text": "Staged preview proposal."}]}],
        )

    runtime = ZeroClashAgentRuntime(
        scheduler_service=service, settings=settings, client=_ScriptedOfflineClient(handler)
    )
    result = runtime.run_turn(
        "Update Database Systems to prefer Wednesday and show me the impact before saving."
    )

    assert result.committed_revisions == []
    assert result.requires_human_approval is True
    assert result.proposal is not None
    assert result.proposal.status == ProposalStatus.PENDING
    assert repo.get_active_schedule().revision_number == 1

    # Explicit human approval commits cleanly afterwards.
    committed = service.approve_proposal(result.proposal.proposal_id, actor="human")
    assert committed.revision_number == 2


def test_autonomous_bulk_delete_guard_blocks_immediate_wipe_and_stages_confirmation(
    tmp_path: Path,
) -> None:
    """Bulk deletion requests in autonomous mode never wipe immediately; mutations stage PENDING."""
    repo = LocalJsonRepository(tmp_path / "delete_guard.json")
    repo.initialize_if_empty(build_cs_department_seed())
    service = SchedulerService(repository=repo)
    settings = Settings(_env_file=None, gemini_api_key="test-key", agent_execution_mode="autonomous")

    def handler(idx: int, _kwargs: dict):
        if idx == 1:
            return _fake_interaction(
                "int_d1",
                [
                    {
                        "type": "function_call",
                        "id": "call_gen",
                        "name": "generate_full_timetable",
                        "arguments": {"reason": "Regenerate after clear", "replace_existing": True},
                    }
                ],
            )
        return _fake_interaction(
            "int_d2",
            [{"type": "model_output", "content": [{"type": "text", "text": "Confirmation required."}]}],
        )

    runtime = ZeroClashAgentRuntime(
        scheduler_service=service, settings=settings, client=_ScriptedOfflineClient(handler)
    )
    result = runtime.run_turn("Delete all classes and clear the timetable.")

    assert result.committed_revisions == []
    assert result.requires_human_approval is True
    assert repo.get_active_schedule().revision_number == 1
    assert len(repo.get_active_schedule().activities) == 10
    assert result.proposal is not None
    assert result.proposal.status == ProposalStatus.PENDING

    # Also confirm executor blocks direct workspace wipe when bulk_delete_guard is active.
    executor = AgentToolExecutor(scheduler_service=service, execution_mode="autonomous")
    executor.start_new_turn(
        execution_mode="autonomous",
        allow_workspace_replace_authorized=True,
        bulk_delete_guard=True,
    )
    outcome = executor.execute_tool(
        "create_institution_workspace",
        {
            "profile": InstitutionProfile().model_dump(mode="json"),
            "instructors": [
                {
                    "client_ref": "t1",
                    "name": "T1",
                    "use_institution_default_availability": True,
                }
            ],
            "groups": [
                {
                    "client_ref": "g1",
                    "name": "G1",
                    "size": 20,
                    "use_institution_default_availability": True,
                }
            ],
            "resources": [
                {
                    "client_ref": "r1",
                    "name": "R1",
                    "resource_type": "lecture_hall",
                    "capacity": 30,
                    "use_institution_default_operating_hours": True,
                }
            ],
            "subjects": [
                {
                    "client_ref": "s1",
                    "subject": "Sub1",
                    "group_ref": "g1",
                    "instructor_refs": ["t1"],
                    "required_resource_type": "lecture_hall",
                }
            ],
            "confirm_replace_existing": True,
        },
        call_id="call_ws_blocked",
    )
    assert outcome.payload["ok"] is False
    assert outcome.payload["requires_human_approval"] is True
    assert outcome.payload["authorization_required"] == "bulk_delete_confirmation"
    assert len(repo.get_active_schedule().activities) == 10


def test_prompts_cover_preview_bulk_delete_multi_teacher_and_all_sections() -> None:
    """System prompt explicitly encodes preview, bulk-delete, multi-teacher, and all-sections rules."""
    prompt = build_system_instruction(execution_mode="autonomous")
    assert "show me the impact before saving" in prompt
    assert "bulk deletion" in prompt.lower()
    assert "MULTI-TEACHER ABSENCES" in prompt
    assert "ALL SECTIONS" in prompt
    assert "unavailable_people" in prompt
    assert "unavailable_groups" in prompt
