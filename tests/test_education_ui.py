"""Streamlit AppTest: the college/university screens drive the real backend.

Every step clicks or types into on-screen controls. The assertions read the repository,
so a control that is not connected to working backend code fails here.
"""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from zeroclash.config import Settings
from zeroclash.data import build_cs_department_seed
from zeroclash.domain import DayOfWeek, InstitutionType
from zeroclash.repository import LocalJsonRepository
from zeroclash.services import SchedulerService
from zeroclash.ui import workspace_draft as wd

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

    # Live Operations: the lead is absent on the day of the first class.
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
