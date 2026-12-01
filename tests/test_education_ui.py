"""Streamlit AppTest: the college/university screens drive the real backend.

Every step clicks or types into on-screen controls. The assertions read the repository,
so a control that is not connected to working backend code fails here.
"""

from pathlib import Path

import pytest
from streamlit.runtime.memory_media_file_storage import MemoryMediaFileStorage
from streamlit.testing.v1 import AppTest

from zeroclash.config import Settings
from zeroclash.data import build_cs_department_seed
from zeroclash.domain import DayOfWeek, InstitutionType, ProposalStatus
from zeroclash.repository import LocalJsonRepository
from zeroclash.services import SchedulerService
from zeroclash.ui import (
    build_timetable_grid,
    export_timetable_csv,
    export_timetable_ics,
    export_timetable_xlsx,
    run_schedule_diagnostic,
)
from zeroclash.ui import workspace_draft as wd
from zeroclash.ui.tabs import _render_card_html, _render_hero_html
from zeroclash.ui.view_models import workspace_origin_label

APP_PATH = str(Path(__file__).resolve().parents[1] / "src" / "zeroclash" / "ui" / "app.py")


def _app(tmp_path: Path) -> tuple[AppTest, LocalJsonRepository]:
    store = tmp_path / "ui_store.json"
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
    return at, repo


def _submit(at: AppTest, label: str) -> None:
    next(button for button in at.button if button.label == label).click().run()
    assert not at.exception, at.exception


def _errors(at: AppTest) -> str:
    return " | ".join(str(item.value) for item in at.error)


def _fill_profile(at: AppTest, kind: str, name: str, days: list[str]) -> None:
    at.radio(key="zc_inst_type").set_value(kind)
    at.text_input(key="zc_inst_name").set_value(name)
    at.multiselect(key="zc_inst_days").set_value(days)
    _submit(at, "Save Institution Profile")


def _add_instructor(at: AppTest, name: str) -> None:
    at.text_input(key="zc_ins_name").set_value(name)
    at.checkbox(key="zc_ins_av_std").check()
    _submit(at, "Add Instructor")


def _add_room(at: AppTest, name: str, capacity: int) -> None:
    at.text_input(key="zc_res_name").set_value(name)
    at.number_input(key="zc_res_cap").set_value(capacity)
    at.checkbox(key="zc_res_av_std").check()
    _submit(at, "Add Room or Equipment")


def _refs(at: AppTest, collection: str) -> list[str]:
    return [item["ref"] for item in at.session_state["zc_workspace_draft"][collection]]


def _build_workspace_through_ui(at: AppTest, kind: str) -> None:
    at.button(key="btn_new_draft").click().run()
    if kind == "college":
        _fill_profile(at, "college", "UI Test College", ["MON", "TUE", "WED", "THU", "SAT"])
        at.selectbox(key="zc_grp_prog").set_value("ICS")
        at.selectbox(key="zc_grp_level").set_value("First Year")
    else:
        _fill_profile(at, "university", "UI Test University", ["MON", "TUE", "WED"])
        at.text_input(key="zc_grp_dept").set_value("Computer Science")
        at.text_input(key="zc_grp_prog_text").set_value("BSCS")
        at.selectbox(key="zc_grp_level").set_value("Semester 1")
    at.selectbox(key="zc_grp_section").set_value("A")
    at.number_input(key="zc_grp_size").set_value(40)
    at.checkbox(key="zc_grp_av_std").check()
    _submit(at, "Add Section")
    assert len(_refs(at, "groups")) == 1, _errors(at)

    _add_instructor(at, "Ms. Hina Aslam")
    _add_instructor(at, "Mr. Danish Ali")
    _add_room(at, "Room 1", 50)
    teachers = _refs(at, "instructors")
    assert len(teachers) == 2, _errors(at)

    at.text_input(key="zc_sub_name").set_value("Mathematics")
    at.multiselect(key="zc_sub_groups").set_value(_refs(at, "groups"))
    at.multiselect(key="zc_sub_leads").set_value(teachers)
    _submit(at, "Add Subject Requirement")
    assert len(_refs(at, "subjects")) == 1, _errors(at)


@pytest.mark.parametrize(
    ("kind", "institution"),
    [("college", "UI Test College"), ("university", "UI Test University")],
)
def test_ui_builds_generates_and_recovers_end_to_end(
    tmp_path: Path, kind: str, institution: str
) -> None:
    at, repo = _app(tmp_path)
    _build_workspace_through_ui(at, kind)

    # Without the explicit replace confirmation the existing workspace survives.
    at.button(key="btn_create_workspace").click().run()
    assert repo.get_active_schedule().profile.name == "Computer Science Department"
    assert "Workspace NOT created" in _errors(at)

    at.checkbox(key="zc_confirm_replace_workspace").check().run()
    at.button(key="btn_create_workspace").click().run()
    assert not at.exception, at.exception
    state = repo.get_active_schedule()
    assert state.profile.name == institution
    assert state.profile.institution_type is InstitutionType(kind)
    assert len(state.activities) == 2 and state.assignments == []

    _submit(at, "Generate Complete Timetable")
    state = repo.get_active_schedule()
    assert len(state.assignments) == 2, _errors(at)
    assert {a.day for a in state.assignments} <= set(state.profile.working_days)

    # Operations: the lead is absent on the day of the first class.
    activity = state.activities[0]
    lead = activity.person_id
    placement = next(a for a in state.assignments if a.activity_id == activity.id)
    revision = state.revision_number
    at.selectbox(key="zc_incident_type").set_value("Instructor absent").run()
    at.selectbox(key="zc_incident_entity").set_value(lead)
    at.multiselect(key="zc_incident_days").set_value([placement.day.value])
    _submit(at, "Find Recovery Options")

    plan = at.session_state["zc_recovery_plan"]
    assert plan.has_options, plan.rejected_strategies
    assert repo.get_active_schedule().revision_number == revision  # nothing committed yet
    first = plan.alternatives[0]
    assert first.repair_context.strategy == "SUBSTITUTE_INSTRUCTOR"

    at.button(key=f"btn_commit_option_{first.proposal_id}").click().run()
    assert not at.exception, at.exception
    repaired = repo.get_active_schedule()
    assert repaired.revision_number == revision + 1
    assert next(a for a in repaired.activities if a.id == activity.id).person_id != lead


def _tab(at: AppTest, label: str):
    return next(tab for tab in at.tabs if tab.label == label)


def test_ui_has_four_main_sections_with_controls_in_the_right_place(tmp_path: Path) -> None:
    at, _ = _app(tmp_path)
    labels = [tab.label for tab in at.tabs]
    assert labels[0] == "Overview"
    assert [label for label in labels if label in {"Overview", "Setup", "Timetable", "Operations"}] == [
        "Overview", "Setup", "Timetable", "Operations",
    ]
    assert not {
        "Institution Setup", "AI Timetable Builder", "Timetable Workspace", "Live Operations",
    } & set(labels)

    # Exactly one AI command box, and it lives on the landing page.
    assert [area.key for area in at.text_area] == ["zc_copilot_text_input"]
    assert _tab(at, "Overview").text_area(key="zc_copilot_text_input") is not None
    assert _tab(at, "Setup").button(key="btn_create_workspace") is not None
    assert _tab(at, "Timetable").button(key="btn_run_diagnostic") is not None
    assert _tab(at, "History & Export") is not None
    assert _tab(at, "Operations").selectbox(key="zc_incident_type") is not None


def test_ui_rejects_unstated_availability_and_unauthorized_subjects(tmp_path: Path) -> None:
    at, _ = _app(tmp_path)
    at.button(key="btn_new_draft").click().run()
    at.text_input(key="zc_ins_name").set_value("Mr. No Hours")
    _submit(at, "Add Instructor")
    assert "never assumes availability" in _errors(at)
    assert _refs(at, "instructors") == []

    at.text_input(key="zc_sub_name").set_value("Physics")
    _submit(at, "Add Subject Requirement")
    assert _refs(at, "subjects") == []
    assert "Subject not added" in _errors(at)


def test_ui_does_not_claim_a_repair_when_nothing_solves(tmp_path: Path) -> None:
    at, repo = _app(tmp_path)
    lead = repo.get_active_schedule().activities[0].person_id
    at.selectbox(key="zc_incident_type").set_value("Instructor absent").run()
    at.selectbox(key="zc_incident_entity").set_value(lead)
    at.multiselect(key="zc_incident_days").set_value(["MON", "TUE", "WED", "THU", "FRI"])
    _submit(at, "Find Recovery Options")

    plan = at.session_state["zc_recovery_plan"]
    assert plan.has_options is False
    assert "NOT REPAIRED" in _errors(at)
    assert repo.get_active_schedule().revision_number == 1
    assert not any(button.label.startswith("Commit Option") for button in at.button)


def test_loading_the_demo_over_a_custom_institution_keeps_a_backup(tmp_path: Path) -> None:
    at, repo = _app(tmp_path)
    _build_workspace_through_ui(at, "college")
    at.checkbox(key="zc_confirm_replace_workspace").check().run()
    at.button(key="btn_create_workspace").click().run()
    before = len(list(tmp_path.glob("*.backup-*.json")))

    at.button(key="btn_req_reset_seed").click().run()
    at.button(key="btn_confirm_reset_seed").click().run()
    assert not at.exception, at.exception

    backups = sorted(tmp_path.glob("*.backup-*.json"))
    assert len(backups) == before + 1
    assert any("UI Test College" in b.read_text(encoding="utf-8") for b in backups)
    assert repo.get_active_schedule().profile.name == "Computer Science Department"


def test_draft_round_trip_and_demo_load_refusal() -> None:
    with pytest.raises(ValueError, match="would drop them"):
        wd.draft_from_state(build_cs_department_seed())
    with pytest.raises(ValueError, match="not both"):
        wd.availability_fields(
            use_institution_hours=True,
            days=[DayOfWeek.MON.value],
            start_slot=0,
            end_slot=4,
        )


def test_ui_extra_class_and_guest_workshop_are_scheduled(tmp_path: Path) -> None:
    at, repo = _app(tmp_path)

    at.selectbox(key="zc_incident_type").set_value("New additional class").run()
    at.text_input(key="zc_extra_title").set_value("Revision Class")
    at.selectbox(key="zc_extra_instructor").set_value("inst_kamran")
    at.selectbox(key="zc_extra_group").set_value("grp_bscs_6a")
    at.selectbox(key="zc_extra_room").set_value("seminar_room")
    _submit(at, "Schedule Without Moving Existing Classes")
    state = repo.get_active_schedule()
    assert any(a.title == "Revision Class" for a in state.activities), _errors(at)
    assert len(state.assignments) == 11

    at.selectbox(key="zc_incident_type").set_value("Guest lecture / workshop").run()
    at.text_input(key="zc_extra_title").set_value("Industry Workshop")
    at.text_input(key="zc_guest_name").set_value("Ms. Guest Speaker")
    _submit(at, "Schedule Without Moving Existing Classes")
    assert "availability is never assumed" in _errors(at)
    assert len(repo.get_active_schedule().assignments) == 11

    at.multiselect(key="zc_guest_days").set_value(["MON", "TUE", "WED"])
    at.selectbox(key="zc_extra_group").set_value("grp_bscs_6a")
    at.selectbox(key="zc_extra_room").set_value("seminar_room")
    _submit(at, "Schedule Without Moving Existing Classes")
    state = repo.get_active_schedule()
    guest = next((p for p in state.people if p.name == "Ms. Guest Speaker"), None)
    assert guest is not None, _errors(at)
    assert any(a.person_id == guest.id for a in state.activities)
    assert len(state.assignments) == 12


@pytest.mark.parametrize(
    ("incident", "equipment"),
    [("Room unavailable", False), ("Equipment unavailable", True)],
)
def test_ui_room_and_equipment_incidents_produce_verified_options(
    tmp_path: Path, incident: str, equipment: bool
) -> None:
    at, repo = _app(tmp_path)
    state = repo.get_active_schedule()
    if equipment:
        placement = next(a for a in state.assignments if a.additional_resource_ids)
        broken = placement.additional_resource_ids[0]
    else:
        placement = state.assignments[0]
        broken = placement.resource_id

    at.selectbox(key="zc_incident_type").set_value(incident).run()
    at.selectbox(key="zc_incident_entity").set_value(broken)
    at.multiselect(key="zc_incident_days").set_value([placement.day.value])
    _submit(at, "Find Recovery Options")

    plan = at.session_state["zc_recovery_plan"]
    assert placement.activity_id in plan.affected_activity_ids
    for option in plan.alternatives:
        assert option.validation_passed is True
        assert option.repair_context.authorized_substitutions == []
    if not plan.has_options:
        assert "NOT REPAIRED" in _errors(at)
    assert repo.get_active_schedule().revision_number == 1


def test_ui_conflict_incident_load_draft_and_ai_button_without_key(tmp_path: Path) -> None:
    at, repo = _app(tmp_path)

    at.selectbox(key="zc_incident_type").set_value("Existing timetable conflict").run()
    assert any("no hard conflict" in str(item.value) for item in at.success)
    target = repo.get_active_schedule().activities[0].id
    at.multiselect(key="zc_incident_conflict_ids").set_value([target])
    _submit(at, "Find Recovery Options")
    assert at.session_state["zc_recovery_plan"].affected_activity_ids == [target]

    # The demo cannot be loaded into the builder without dropping its classes.
    at.button(key="btn_load_draft").click().run()
    assert "would drop them" in _errors(at)

    # Without an API key the AI button reports the problem and changes nothing.
    at.text_area(key="zc_copilot_text_input").set_value("Create a college timetable")
    _submit(at, "Ask ZeroClash")
    assert at.session_state["zc_last_turn_result"].status == "error"
    assert repo.get_active_schedule().revision_number == 1


def test_ui_created_workspace_loads_back_into_draft_and_entries_can_be_removed(
    tmp_path: Path,
) -> None:
    at, repo = _app(tmp_path)
    _build_workspace_through_ui(at, "college")
    at.checkbox(key="zc_confirm_replace_workspace").check().run()
    at.button(key="btn_create_workspace").click().run()

    at.button(key="btn_new_draft").click().run()
    at.button(key="btn_load_draft").click().run()
    assert not at.exception, at.exception
    draft = at.session_state["zc_workspace_draft"]
    assert [g["name"] for g in draft["groups"]] == [
        g.name for g in repo.get_active_schedule().groups
    ]

    at.button(key="btn_remove_groups").click().run()
    assert "subjects first" in _errors(at)
    at.button(key="btn_remove_subjects").click().run()
    assert not at.exception, at.exception
    assert _refs(at, "subjects") == []


def test_ui_substitution_controls_are_connected(tmp_path: Path) -> None:
    at, repo = _app(tmp_path)
    _build_workspace_through_ui(at, "college")
    at.text_input(key="zc_ins_name").set_value("Ms. Limited Hours")
    at.checkbox(key="zc_ins_av_std").check()
    at.number_input(key="zc_ins_max_hours").set_value(6.0)
    _submit(at, "Add Instructor")
    at.checkbox(key="zc_confirm_replace_workspace").check().run()
    at.button(key="btn_create_workspace").click().run()
    state = repo.get_active_schedule()
    assert next(p for p in state.people if p.name == "Ms. Limited Hours").max_weekly_slots == 12
    [requirement] = state.subject_requirements
    assert requirement.allow_automatic_substitution is False

    key = f"zc_auto_sub_{state.revision_number}"
    at.multiselect(key=key).set_value([requirement.id])
    _submit(at, "Save Substitution Permissions")
    updated = repo.get_active_schedule()
    assert updated.subject_requirements[0].allow_automatic_substitution is True
    assert updated.revision_number == state.revision_number + 1


def _approval_buttons(node) -> list[str]:
    return [b.key for b in node.button if (b.key or "").startswith(("btn_approve_", "btn_reject_"))]


def _sections_showing_approval_buttons(at: AppTest) -> list[str]:
    return [
        label
        for label in ("Overview", "Setup", "Timetable", "Operations")
        if _approval_buttons(_tab(at, label))
    ]


def test_ui_held_change_shows_one_banner_above_all_sections_and_can_be_rejected(
    tmp_path: Path,
) -> None:
    at, repo = _app(tmp_path)
    at.radio(key="zc_mode_radio").set_value("approval").run()
    at.selectbox(key="zc_incident_type").set_value("New additional class").run()
    at.text_input(key="zc_extra_title").set_value("Held Class")
    at.selectbox(key="zc_extra_instructor").set_value("inst_kamran")
    at.selectbox(key="zc_extra_group").set_value("grp_bscs_6a")
    at.selectbox(key="zc_extra_room").set_value("seminar_room")
    _submit(at, "Schedule Without Moving Existing Classes")
    assert repo.get_active_schedule().revision_number == 1

    held = at.session_state["zc_pending_proposal_id"]
    assert _approval_buttons(at) == [f"btn_approve_{held}", f"btn_reject_{held}"]
    assert _sections_showing_approval_buttons(at) == []  # above the sections

    at.button(key=f"btn_reject_{held}").click().run()
    assert not at.exception, at.exception
    assert repo.get_proposal(held).status is ProposalStatus.REJECTED
    assert repo.get_active_schedule().revision_number == 1
    assert _approval_buttons(at) == []
    assert any("Rejected Proposal" in str(item.value) for item in at.info)


def test_ui_recovery_options_do_not_raise_a_global_approval_banner(tmp_path: Path) -> None:
    at, repo = _app(tmp_path)
    state = repo.get_active_schedule()
    placement = state.assignments[0]
    at.selectbox(key="zc_incident_type").set_value("Room unavailable").run()
    at.selectbox(key="zc_incident_entity").set_value(placement.resource_id).run()
    at.multiselect(key="zc_incident_days").set_value([placement.day.value])
    at.selectbox(key="zc_incident_from").set_value(placement.start_slot)
    at.selectbox(key="zc_incident_to").set_value(placement.end_slot)
    _submit(at, "Find Recovery Options")

    plan = at.session_state["zc_recovery_plan"]
    assert plan.has_options, plan.rejected_strategies
    option_ids = [option.proposal_id for option in plan.alternatives]
    commit_keys = [
        b.key for b in _tab(at, "Operations").button if b.label.startswith("Commit Option")
    ]
    assert commit_keys == [f"btn_commit_option_{pid}" for pid in option_ids]

    # The option cards are the review surface. The preview banner stays with the weekly
    # grid, where it can still be rejected, instead of sitting above every section.
    assert _sections_showing_approval_buttons(at) == ["Timetable"]
    assert len(_approval_buttons(at)) == 2
    assert not any(m.value == "**1 change**" for m in at.markdown)

    at.button(key=f"btn_commit_option_{option_ids[0]}").click().run()
    assert not at.exception, at.exception
    assert repo.get_active_schedule().revision_number == 2
    assert _approval_buttons(at) == []


def test_ui_history_export_downloads_serve_the_committed_timetable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    served: dict[str, bytes] = {}
    real_load = MemoryMediaFileStorage.load_and_get_id

    def recording_load(self, path_or_data, mimetype, kind, filename=None):
        if filename:
            served[filename] = path_or_data
        return real_load(self, path_or_data, mimetype, kind, filename)

    monkeypatch.setattr(MemoryMediaFileStorage, "load_and_get_id", recording_load)
    at, repo = _app(tmp_path)

    buttons = _tab(at, "History & Export").get("download_button")
    assert [b.proto.label for b in buttons] == [
        "Download Active Timetable CSV (Rev #1)",
        "Download Printable Timetable HTML (Rev #1)",
        "Download iCalendar (.ics) (Rev #1)",
        "Download Excel (.xlsx) (Rev #1)",
    ]
    assert all(b.proto.url for b in buttons)

    state = repo.get_active_schedule()
    csv_bytes = served["zeroclash_timetable_rev_1.csv"]
    csv_text = csv_bytes.decode("utf-8") if isinstance(csv_bytes, bytes) else csv_bytes
    assert csv_text == export_timetable_csv(state)
    assert "zeroclash_printable_rev_1.html" in served
    ics_bytes = served["zeroclash_timetable_rev_1.ics"]
    ics_text = ics_bytes.decode("utf-8") if isinstance(ics_bytes, bytes) else ics_bytes
    assert ics_text == export_timetable_ics(state)
    assert "BEGIN:VEVENT" in ics_text
    xlsx_bytes = served["zeroclash_timetable_rev_1.xlsx"]
    assert isinstance(xlsx_bytes, bytes) and xlsx_bytes[:2] == b"PK"
    assert len(xlsx_bytes) == len(export_timetable_xlsx(state))


def test_ui_reset_confirmations_stay_open_and_cancel_safely(tmp_path: Path) -> None:
    at, repo = _app(tmp_path)

    def reset_tools():
        return next(e for e in at.sidebar.expander if e.label == "Reset & demo data")

    assert reset_tools().proto.expanded is False
    for request, confirm, cancel in (
        ("btn_req_clear_catalog", "btn_confirm_clear_catalog", "btn_cancel_clear_catalog"),
        ("btn_req_reset_seed", "btn_confirm_reset_seed", "btn_cancel_reset_seed"),
    ):
        at.button(key=request).click().run()
        assert reset_tools().proto.expanded is True
        assert reset_tools().button(key=confirm) is not None
        at.button(key=cancel).click().run()
        assert not at.exception, at.exception
        assert reset_tools().proto.expanded is False
    state = repo.get_active_schedule()
    assert state.revision_number == 1 and len(state.assignments) == 10


def test_ui_demo_access_code_gate_blocks_then_unlocks(tmp_path: Path) -> None:
    store = tmp_path / "ui_store.json"
    access_code = "unit-test-gate"
    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.session_state["zc_settings"] = Settings(
        _env_file=None,
        gemini_api_key="",
        zeroclash_local_db_path=store,
        demo_access_code=access_code,
    )
    at.run()
    assert not at.exception, at.exception
    assert len(at.tabs) == 0 and len(at.text_area) == 0 and len(at.sidebar.button) == 0

    at.text_input[0].set_value("wrong")
    _submit(at, "Unlock Workspace")
    assert "Invalid demo access code" in _errors(at)
    assert len(at.tabs) == 0

    at.text_input[0].set_value(access_code)
    _submit(at, "Unlock Workspace")
    assert at.tabs[0].label == "Overview"
    assert at.text_area(key="zc_copilot_text_input") is not None


# ------------------------------------------------------------------ onboarding


def _markdown(at: AppTest) -> str:
    return "\n".join(str(item.value) for item in at.markdown)


def _hero(at: AppTest) -> str:
    return next(str(m.value) for m in at.markdown if 'class="zc-hero"' in str(m.value))


def _backups(tmp_path: Path) -> list[Path]:
    return sorted(tmp_path.glob("*.backup-*.json"))


def _assert_no_widget_default_warnings(at: AppTest) -> None:
    assert not [w.value for w in at.warning if "default value" in str(w.value)]


def test_ui_overview_create_institution_opens_step_one_with_a_blank_draft(
    tmp_path: Path,
) -> None:
    at, repo = _app(tmp_path)
    # Leave an old draft, typed values, and a ticked confirmation behind.
    at.text_input(key="zc_inst_name").set_value("Old Draft College")
    _submit(at, "Save Institution Profile")
    at.checkbox(key="zc_confirm_replace_workspace").check().run()
    at.text_input(key="zc_ins_name").set_value("Left Over")
    before = repo.get_active_schedule()

    shortcut = _tab(at, "Overview").button(key="btn_overview_create_institution")
    assert shortcut.label == "Create New Institution"
    assert shortcut.proto.type == "primary"
    shortcut.click().run()
    assert not at.exception, at.exception

    assert at.session_state["zc_main_tabs"] == "Setup"
    assert at.session_state["zc_setup_tabs"] == "1. Institution"
    assert at.session_state["zc_workspace_draft"] == wd.empty_draft()
    assert at.text_input(key="zc_inst_name").value == ""
    assert at.text_input(key="zc_ins_name").value == ""
    assert at.text_input(key="zc_inst_tz").value == "Asia/Karachi"
    assert at.checkbox(key="zc_inst_jummah").value is True
    assert at.checkbox(key="zc_confirm_replace_workspace").value is False
    assert repo.get_active_schedule() == before
    assert _backups(tmp_path) == []
    _assert_no_widget_default_warnings(at)


def test_ui_setup_starter_row_offers_three_choices_and_step_progress(
    tmp_path: Path,
) -> None:
    at, _ = _app(tmp_path)
    setup = _tab(at, "Setup")
    assert [
        setup.button(key=key).label
        for key in ("btn_new_draft", "btn_load_sample_college", "btn_load_sample_university")
    ] == [
        "Create Blank Institution (College / University)",
        "Load Sample College (6-Day Intermediate)",
        "Load Sample University (5-Day BSCS)",
    ]
    assert _markdown(at).count('class="zc-step-status">To do<') == 4
    infos = " ".join(str(item.value) for item in at.info)
    assert "Creating the new workspace replaces 'Computer Science Department'" in infos
    assert "saves a backup file" in infos
    _assert_no_widget_default_warnings(at)


def test_ui_sample_college_is_a_draft_until_confirmed_then_schedules_six_days(
    tmp_path: Path,
) -> None:
    at, repo = _app(tmp_path)
    before = repo.get_active_schedule()

    at.button(key="btn_load_sample_college").click().run()
    assert not at.exception, at.exception
    assert at.session_state["zc_main_tabs"] == "Setup"
    assert at.session_state["zc_setup_tabs"] == "4. Review & Create"
    assert at.text_input(key="zc_inst_name").value == wd.SAMPLE_COLLEGE_NAME
    assert len(at.multiselect(key="zc_inst_days").value) == 6
    assert wd.missing_information(at.session_state["zc_workspace_draft"]) == []
    assert 'class="zc-step-status">Ready<' in _markdown(at)
    assert repo.get_active_schedule() == before  # only a draft so far
    _assert_no_widget_default_warnings(at)

    at.button(key="btn_create_workspace").click().run()
    assert "Workspace NOT created" in _errors(at)
    assert repo.get_active_schedule() == before

    at.checkbox(key="zc_confirm_replace_workspace").check().run()
    at.button(key="btn_create_workspace").click().run()
    assert not at.exception, at.exception
    state = repo.get_active_schedule()
    assert state.profile.name == wd.SAMPLE_COLLEGE_NAME
    assert state.profile.institution_type is InstitutionType.COLLEGE
    assert len(state.profile.working_days) == 6
    assert len(_backups(tmp_path)) == 1
    # The next replacement needs a fresh tick.
    assert at.checkbox(key="zc_confirm_replace_workspace").value is False
    assert "Loaded Demo Workspace" in _hero(at)

    _submit(at, "Generate Complete Timetable")
    state = repo.get_active_schedule()
    assert len(state.assignments) == len(state.activities) > 0, _errors(at)
    assert run_schedule_diagnostic(state).full_schedule_valid is True


@pytest.mark.parametrize("starting_point", ["edited_demo", "own_institution"])
def test_ui_sample_university_needs_confirmation_and_always_backs_up(
    tmp_path: Path, starting_point: str
) -> None:
    at, repo = _app(tmp_path)
    if starting_point == "own_institution":
        _build_workspace_through_ui(at, "college")
        at.checkbox(key="zc_confirm_replace_workspace").check().run()
        at.button(key="btn_create_workspace").click().run()
        assert "Your Institution" in _hero(at)
    else:
        repo.reset_to_unscheduled_catalog(actor="human")
        at.run()
    before = repo.get_active_schedule()
    backups_before = set(_backups(tmp_path))

    at.button(key="btn_load_sample_university").click().run()
    assert repo.get_active_schedule() == before
    at.button(key="btn_cancel_sample_university").click().run()
    assert not at.exception, at.exception
    assert repo.get_active_schedule() == before
    assert set(_backups(tmp_path)) == backups_before

    at.button(key="btn_load_sample_university").click().run()
    at.button(key="btn_confirm_sample_university").click().run()
    assert not at.exception, at.exception
    loaded = repo.get_active_schedule()
    assert loaded.profile.name == "Computer Science Department"
    assert len(loaded.assignments) == 10
    assert at.session_state["zc_main_tabs"] == "Timetable"
    assert "Loaded Demo Workspace" in _hero(at)
    [backup] = set(_backups(tmp_path)) - backups_before  # exactly one new backup
    saved = LocalJsonRepository(backup).get_active_schedule()
    assert saved == before


def test_ui_example_chips_only_fill_the_command_box(tmp_path: Path) -> None:
    at, repo = _app(tmp_path)
    teacher_names = [p.name for p in repo.get_active_schedule().people]
    expected = {
        "btn_chip_roman_add": "add kar dein",
        "btn_chip_absence": "available nahi hain",
        "btn_chip_new_college": "Create a new intermediate college timetable",
    }
    for key, fragment in expected.items():
        _tab(at, "Overview").button(key=key).click().run()
        assert not at.exception, at.exception
        filled = at.text_area(key="zc_copilot_text_input").value
        assert fragment in filled
        if key != "btn_chip_new_college":
            assert any(name in filled for name in teacher_names)
    assert at.session_state["zc_chat_messages"] == []
    assert at.session_state["zc_agent_session"].api_calls_used == 0
    assert repo.get_active_schedule().revision_number == 1


def test_ui_hero_header_labels_the_workspace_and_escapes_its_name(tmp_path: Path) -> None:
    at, _ = _app(tmp_path)
    hero = _hero(at)
    for text in (
        "ZeroClash",
        "Autonomous Academic Timetabling &amp; Conflict Recovery",
        "Loaded Demo Workspace",
        "Computer Science Department",
        "University \u00b7 10 classes",
        "OR-Tools + Deterministic Validator",
    ):
        assert text in hero

    own = build_cs_department_seed()
    own.profile.name = "<b>Mine</b>"
    assert workspace_origin_label(own) == "Your Institution"
    rendered = _render_hero_html(own)
    assert "&lt;b&gt;Mine&lt;/b&gt;" in rendered and "<b>Mine</b>" not in rendered
    own.profile.name = wd.SAMPLE_COLLEGE_NAME
    assert workspace_origin_label(own) == "Loaded Demo Workspace"


def test_timetable_session_card_shows_title_time_and_room_instructor_line() -> None:
    columns = build_timetable_grid(build_cs_department_seed())
    card = next(c for col in columns for c in col.cards if c.kind == "session")
    markup = _render_card_html(card)
    assert f'<div class="zc-card-title">{card.title}</div>' in markup
    assert f'<span class="zc-card-time">{card.time_range}</span>' in markup
    place = markup.split('<div class="zc-card-place">')[1].split("</div>")[0]
    assert card.resource_name in place and card.person_name in place
    assert card.group_name in markup and card.badge_text in markup
