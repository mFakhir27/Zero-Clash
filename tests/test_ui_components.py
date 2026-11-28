"""Offline unit and Streamlit AppTest integration tests for Phase 10 UI components and safeguards."""

import ast
import csv
import io
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from google.genai._gaos.google_genai import _add_output_properties_if_interaction
from google.genai._gaos.types.interactions import CreateModelInteraction, Interaction
import pytest

from zeroclash.agent import ZeroClashAgentRuntime
from zeroclash.config import Settings
from zeroclash.data import build_cs_department_seed
from zeroclash.domain import (
    AddActivityRequest,
    Assignment,
    DayOfWeek,
    EntityUnavailability,
    GenerateTimetableRequest,
    ProposalStatus,
    RepairScheduleRequest,
    ResourceType,
    TimeWindow,
    UpdateActivityRequest,
)
from zeroclash.repository import LocalJsonRepository
from zeroclash.services import SchedulerService
from zeroclash.ui import (
    QUICK_DEMO_PROMPTS,
    build_timetable_grid,
    execute_ui_operation,
    export_printable_timetable_html,
    export_timetable_csv,
    format_activity_summary_table,
    format_history_rows,
    format_trace_badges,
    recover_pending_proposal,
    run_schedule_diagnostic,
)


def _sdk_interaction(
    *,
    interaction_id: str,
    status: str,
    steps: list[dict[str, Any]],
) -> Interaction:
    parsed = Interaction.model_validate(
        {"id": interaction_id, "status": status, "steps": steps}
    )
    return _add_output_properties_if_interaction(parsed)


class _OfflineGeminiClient:
    """Offline fake Gemini Developer client validating requests without network calls."""

    def __init__(self, handler) -> None:
        self.vertexai = False
        self.calls: list[dict[str, Any]] = []
        self._handler = handler
        self.models = SimpleNamespace(get=lambda model: {"name": model})
        self.interactions = SimpleNamespace(create=self._create)

    def _create(self, **kwargs: Any) -> Interaction:
        CreateModelInteraction.model_validate(kwargs)
        self.calls.append(kwargs)
        return self._handler(len(self.calls), kwargs)


def test_ui_modules_never_import_ortools_or_firestore_and_contain_no_mockup_placeholders() -> None:
    """Verify UI package has zero ortools/firestore imports and zero mockup placeholder strings."""
    ui_dir = Path(__file__).resolve().parents[1] / "src" / "zeroclash" / "ui"
    py_files = sorted(ui_dir.glob("*.py"))
    assert len(py_files) >= 5

    forbidden_modules = ("ortools", "firestore", "google.cloud.firestore")
    forbidden_placeholders = ("Dr. Sarah Jenkins", "Fall 2025", "Export ICS / PDF")

    for py_file in py_files:
        source = py_file.read_text(encoding="utf-8")
        for placeholder in forbidden_placeholders:
            assert placeholder not in source, f"Found placeholder '{placeholder}' in {py_file.name}"

        tree = ast.parse(source, filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not any(
                        alias.name == mod or alias.name.startswith(f"{mod}.")
                        for mod in forbidden_modules
                    ), f"Forbidden import '{alias.name}' in {py_file.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not any(
                    node.module == mod or node.module.startswith(f"{mod}.")
                    for mod in forbidden_modules
                ), f"Forbidden from-import '{node.module}' in {py_file.name}"

    assert len(QUICK_DEMO_PROMPTS) == 4


def test_run_schedule_diagnostic_valid_unscheduled_and_clashing_states(tmp_path: Path) -> None:
    """Verify read-only diagnostic accurately distinguishes valid, unscheduled, and clashing schedules."""
    repo = LocalJsonRepository(tmp_path / "diag_store.json")
    seeded = repo.initialize_if_empty(build_cs_department_seed())

    # 1. Valid 10/10 seeded BSCS timetable
    diag_ok = run_schedule_diagnostic(seeded)
    assert diag_ok.full_schedule_valid is True
    assert diag_ok.hard_conflict_errors == []
    assert diag_ok.unscheduled_activity_ids == []
    assert diag_ok.scheduled_count == 10
    assert diag_ok.total_activities == 10
    assert diag_ok.status_tone == "green"
    assert diag_ok.status_label == "0 Conflicts Verified"

    # 2. Cleared unscheduled catalog (0/10 assigned -> 0 clashes, 10 unscheduled)
    unscheduled = repo.reset_to_unscheduled_catalog(actor="human")
    diag_unsched = run_schedule_diagnostic(unscheduled)
    assert diag_unsched.full_schedule_valid is False
    assert diag_unsched.hard_conflict_errors == []
    assert len(diag_unsched.unscheduled_activity_ids) == 10
    assert diag_unsched.status_tone == "amber"
    assert "10 Unscheduled" in diag_unsched.status_label

    # 3. Hard Friday Jummah break violation detected as red hard conflict
    broken = seeded.model_copy(deep=True)
    broken.assignments[0] = Assignment(
        activity_id=broken.assignments[0].activity_id,
        day=DayOfWeek.FRI,
        start_slot=9,
        end_slot=12,  # Overlaps Friday Jummah slots 10, 11
        resource_id=broken.assignments[0].resource_id,
    )
    diag_broken = run_schedule_diagnostic(broken)
    assert diag_broken.full_schedule_valid is False
    assert len(diag_broken.hard_conflict_errors) >= 1
    assert any("Jummah" in err for err in diag_broken.hard_conflict_errors)
    assert diag_broken.status_tone == "red"


def test_timetable_grid_filters_jummah_and_staged_overlay(tmp_path: Path) -> None:
    """Verify Mon-Fri timetable cards, filters, Friday Jummah break, and staged PENDING overlay."""
    repo = LocalJsonRepository(tmp_path / "grid_store.json")
    base = repo.initialize_if_empty(build_cs_department_seed())
    service = SchedulerService(repository=repo)

    cols = build_timetable_grid(base)
    assert [c.day for c in cols] == [
        DayOfWeek.MON,
        DayOfWeek.TUE,
        DayOfWeek.WED,
        DayOfWeek.THU,
        DayOfWeek.FRI,
    ]
    assert sum(c.session_count for c in cols) == 10

    fri_col = next(c for c in cols if c.day == DayOfWeek.FRI)
    jummah_cards = [c for c in fri_col.cards if c.kind == "jummah"]
    assert len(jummah_cards) == 1
    assert jummah_cards[0].time_range == "13:00 - 14:30"

    # Section filter keeps only BSCS-6A activities (3 courses) + Friday Jummah card
    cols_6a = build_timetable_grid(base, view_filter="GROUP:grp_bscs_6a")
    assert sum(c.session_count for c in cols_6a) == 3

    # Capacity filter >= 60 keeps only LH-101 (capacity 80) sessions
    cols_cap = build_timetable_grid(base, min_room_capacity=60)
    for col in cols_cap:
        for card in col.cards:
            if card.kind == "session":
                assert card.resource_name == "LH-101"

    # Create a PENDING proposal and verify staged overlay cards appear without mutating active state
    pending = service.propose_add(
        AddActivityRequest(
            title="Database Systems Lab",
            person_id="inst_kamran",
            group_id="grp_bscs_4a",
            duration_slots=3,
            required_resource_type=ResourceType.COMPUTER_LAB,
            required_days=[DayOfWeek.WED],
        )
    )
    assert pending.status == ProposalStatus.PENDING
    cols_staged = build_timetable_grid(base, pending_proposal=pending)
    wed_col = next(c for c in cols_staged if c.day == DayOfWeek.WED)
    assert wed_col.staged_count == 1
    assert any(c.kind == "staged" and c.title == "Database Systems Lab" for c in wed_col.cards)


def test_csv_and_printable_html_exports_and_escaping(tmp_path: Path) -> None:
    """Verify CSV and printable HTML exports include all BSCS data, Jummah break, and HTML escaping."""
    repo = LocalJsonRepository(tmp_path / "export_store.json")
    state = repo.initialize_if_empty(build_cs_department_seed())

    csv_text = export_timetable_csv(state)
    rows = list(csv.DictReader(io.StringIO(csv_text)))
    assert len(rows) == 10
    assert all(r["status"] == "SCHEDULED" for r in rows)
    assert any(r["additional_resource_names"] == "PROJ-01" for r in rows)

    # Unscheduled catalog exports UNSCHEDULED rows cleanly
    cleared = repo.reset_to_unscheduled_catalog(actor="human")
    unsched_rows = list(csv.DictReader(io.StringIO(export_timetable_csv(cleared))))
    assert len(unsched_rows) == 10
    assert all(r["status"] == "UNSCHEDULED" for r in unsched_rows)

    # HTML export escapes malicious titles and renders Friday Jummah lockout
    injected = state.model_copy(deep=True)
    injected.activities[0].title = "Programming <script>alert(1)</script>"
    html_doc = export_printable_timetable_html(injected)
    assert "<script>alert(1)</script>" not in html_doc
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_doc
    assert "Jummah Prayer Break" in html_doc
    assert "13:00 - 14:30" in html_doc
    assert len(format_activity_summary_table(state)) == 10
    assert len(format_history_rows(repo.list_history())) >= 1


def test_manual_operations_modes_movement_guard_approval_rejection_and_rerun_recovery(
    tmp_path: Path,
) -> None:
    """Verify Manual Operations in approval & autonomous modes, displacement guard, and rerun recovery."""
    store_path = tmp_path / "manual_ops.json"
    repo = LocalJsonRepository(store_path)
    repo.initialize_if_empty(build_cs_department_seed())
    service = SchedulerService(repository=repo)

    # 1. Human Approval mode stages ADD as PENDING without committing
    out_app = execute_ui_operation(
        service,
        service.propose_add,
        AddActivityRequest(
            title="Cloud Computing",
            person_id="inst_tariq",
            group_id="grp_bscs_6a",
            duration_slots=2,
            required_resource_type=ResourceType.LECTURE_HALL,
        ),
        execution_mode="approval",
        allow_move_others_authorized=False,
    )
    assert out_app.ok is True
    assert out_app.committed is False
    assert out_app.requires_human_approval is True
    assert out_app.proposal is not None
    prop_id_1 = out_app.proposal.proposal_id
    assert repo.get_active_schedule().revision_number == 1

    # Simulate a fresh Streamlit rerun/reload: recover PENDING proposal from persistent JSON store
    reloaded_repo = LocalJsonRepository(store_path)
    recovered = recover_pending_proposal(reloaded_repo, preferred_proposal_id=None)
    assert recovered is not None
    assert recovered.proposal_id == prop_id_1
    assert recovered.status == ProposalStatus.PENDING

    # Reject the staged proposal -> active schedule stays at rev 1, recovery now returns None
    rejected = service.reject_proposal(prop_id_1)
    assert rejected.status == ProposalStatus.REJECTED
    assert recover_pending_proposal(reloaded_repo, preferred_proposal_id=prop_id_1) is None

    # Stage a second proposal in Approval mode and explicitly Approve & Commit -> rev 2
    out_app_2 = execute_ui_operation(
        service,
        service.propose_update,
        UpdateActivityRequest(
            activity_id="act_bscs4a_db",
            preferred_resource_ids=["room_lh_101"],
        ),
        execution_mode="approval",
    )
    assert out_app_2.proposal is not None
    committed_state = service.approve_proposal(out_app_2.proposal.proposal_id, actor="human")
    assert committed_state.revision_number == 2

    # 2. Autonomous mode with displacing REPAIR and allow_move_others_authorized=False MUST hold PENDING
    displacing_repair = RepairScheduleRequest(
        reason="Sir Bilal unavailable Mon 10:30-12:30 and Wed 08:00-10:00",
        unavailable_people=[
            EntityUnavailability(
                entity_id="inst_bilal",
                windows=[
                    TimeWindow(day=DayOfWeek.MON, start_slot=5, end_slot=9),
                    TimeWindow(day=DayOfWeek.WED, start_slot=0, end_slot=4),
                ],
            )
        ],
        allow_move_others=True,
    )
    out_held = execute_ui_operation(
        service,
        service.propose_repair,
        displacing_repair,
        execution_mode="autonomous",
        allow_move_others_authorized=False,
    )
    assert out_held.ok is True
    assert out_held.committed is False
    assert out_held.requires_human_approval is True
    assert "act_bscs2a_pf" in out_held.displaced_activity_ids
    assert repo.get_active_schedule().revision_number == 2
    assert out_held.proposal is not None
    service.reject_proposal(out_held.proposal.proposal_id)

    # 3. Same displacing REPAIR in Autonomous mode WITH allow_move_others_authorized=True commits rev 3
    out_auth = execute_ui_operation(
        service,
        service.propose_repair,
        displacing_repair,
        execution_mode="autonomous",
        allow_move_others_authorized=True,
    )
    assert out_auth.ok is True
    assert out_auth.committed is True
    assert out_auth.committed_revision == 3
    assert repo.get_active_schedule().revision_number == 3


def test_full_generation_on_isolated_unassigned_catalog_overwrite_guard_and_resets(
    tmp_path: Path,
) -> None:
    """Test generation overwrite guard, isolated unassigned catalog generation, and reset safeguards."""
    repo = LocalJsonRepository(tmp_path / "gen_store.json")
    repo.initialize_if_empty(build_cs_department_seed())
    service = SchedulerService(repository=repo)

    # 1. Safeguard #4: Attempting generation over an assigned schedule without replace_existing=True fails safely
    blocked_overwrite = execute_ui_operation(
        service,
        service.generate_full_timetable,
        GenerateTimetableRequest(
            reason="Unauthorized overwrite check",
            replace_existing=False,
        ),
        execution_mode="autonomous",
    )
    assert blocked_overwrite.ok is False
    assert blocked_overwrite.committed is False
    assert "replace_existing=True" in blocked_overwrite.message
    assert repo.get_active_schedule().revision_number == 1

    # 2. Safeguard #5: Clear to isolated unassigned catalog (0/10) and run full generation -> 10/10 scheduled!
    cleared = repo.reset_to_unscheduled_catalog(actor="human")
    assert len(cleared.activities) == 10
    assert len(cleared.assignments) == 0

    gen_outcome = execute_ui_operation(
        service,
        service.generate_full_timetable,
        GenerateTimetableRequest(
            reason="Initial full BSCS generation from unassigned catalog",
            replace_existing=False,
        ),
        execution_mode="autonomous",
    )
    assert gen_outcome.ok is True
    assert gen_outcome.committed is True
    assert gen_outcome.committed_revision == 2

    generated_state = repo.get_active_schedule()
    assert len(generated_state.assignments) == 10
    assert run_schedule_diagnostic(generated_state).full_schedule_valid is True

    # 3. Stage a pending proposal, then reset_to_seed -> restores rev 1 and marks pending proposal STALE
    staged = execute_ui_operation(
        service,
        service.propose_add,
        AddActivityRequest(
            title="Compiler Lab",
            person_id="inst_kamran",
            group_id="grp_bscs_6a",
            duration_slots=3,
            required_resource_type=ResourceType.COMPUTER_LAB,
        ),
        execution_mode="approval",
    )
    assert staged.proposal is not None
    reset_state = repo.reset_to_seed(build_cs_department_seed(), actor="human")
    assert reset_state.revision_number == 1
    assert repo.get_proposal(staged.proposal.proposal_id).status == ProposalStatus.STALE


def test_streamlit_apptest_interactive_modes_confirmations_approval_and_plain_chat(
    tmp_path: Path,
) -> None:
    """Run headless Streamlit AppTest verifying real UI controls, two-step resets, modes, and plain chat."""
    from streamlit.testing.v1 import AppTest

    app_path = str(
        Path(__file__).resolve().parents[1] / "src" / "zeroclash" / "ui" / "app.py"
    )
    db_path = tmp_path / "apptest_store.json"
    repo = LocalJsonRepository(db_path)
    repo.initialize_if_empty(build_cs_department_seed())
    service = SchedulerService(repository=repo)
    settings = Settings(
        _env_file=None,
        gemini_api_key="test-offline-ui-key",
        gemini_model="gemini-3.5-flash-lite",
        zeroclash_local_db_path=db_path,
        max_gemini_calls_per_session=25,
    )

    def _scripted_ui_agent(idx: int, req: dict[str, Any]) -> Interaction:
        # Call 1: Clarification response -> UI must render assistant_message plainly without special gating
        if idx == 1:
            return _sdk_interaction(
                interaction_id="ui_int_1",
                status="completed",
                steps=[
                    {
                        "type": "model_output",
                        "content": [
                            {
                                "type": "text",
                                "text": "Which student section should receive the new seminar?",
                            }
                        ],
                    }
                ],
            )
        # Call 2-3: Real Tuesday hard-day ADD tool call + summary
        if idx == 2:
            return _sdk_interaction(
                interaction_id="ui_int_2",
                status="requires_action",
                steps=[
                    {
                        "type": "function_call",
                        "id": "ui_call_add_1",
                        "name": "propose_add",
                        "arguments": {
                            "title": "Database Systems Lab",
                            "person_id": "inst_kamran",
                            "group_id": "grp_bscs_4a",
                            "duration_slots": 3,
                            "required_resource_type": "computer_lab",
                            "required_days": ["TUE"],
                        },
                    }
                ],
            )
        payload = json.loads(req["input"][0]["result"])
        return _sdk_interaction(
            interaction_id="ui_int_3",
            status="completed",
            steps=[
                {
                    "type": "model_output",
                    "content": [
                        {
                            "type": "text",
                            "text": f"Processed Database Systems Lab (status={payload['proposal_status']}).",
                        }
                    ],
                }
            ],
        )

    offline_client = _OfflineGeminiClient(_scripted_ui_agent)
    runtime = ZeroClashAgentRuntime(
        scheduler_service=service,
        settings=settings,
        client=offline_client,
        sleep_fn=lambda _d: None,
    )

    at = AppTest.from_file(app_path, default_timeout=30)
    at.session_state["zc_settings"] = settings
    at.session_state["zc_repository"] = repo
    at.session_state["zc_service"] = service
    at.session_state["zc_runtime"] = runtime
    at.run()
    assert not at.exception

    # Verify Functional Override #1: "Authorize moving unrelated classes" defaults to False
    assert at.checkbox(key="zc_move_auth_checkbox").value is False
    assert at.radio(key="zc_mode_radio").value == "autonomous"

    # Verify Safeguard #6: Single click on Clear to Unscheduled Catalog asks for confirmation first
    at.button(key="btn_req_clear_catalog").click().run()
    assert not at.exception
    assert len(repo.get_active_schedule().assignments) == 10  # Not cleared yet!

    # Cancel aborts safely
    at.button(key="btn_cancel_clear_catalog").click().run()
    assert not at.exception
    assert len(repo.get_active_schedule().assignments) == 10

    # Confirm Clear clears assignments to 0/10
    at.button(key="btn_req_clear_catalog").click().run()
    at.button(key="btn_confirm_clear_catalog").click().run()
    assert not at.exception
    assert len(repo.get_active_schedule().assignments) == 0

    # Two-step Reset to Seed restores 10/10
    at.button(key="btn_req_reset_seed").click().run()
    assert len(repo.get_active_schedule().assignments) == 0  # Still 0 until confirmed
    at.button(key="btn_confirm_reset_seed").click().run()
    assert not at.exception
    assert len(repo.get_active_schedule().assignments) == 10

    # Plain chat rendering on clarification_needed (set form input + click submit in same run)
    at.text_input(key="zc_copilot_text_input").set_value("Add a seminar")
    copilot_submit = next(
        btn for btn in at.button if btn.label == "Execute Instruction"
    )
    copilot_submit.click().run()
    assert not at.exception
    last_turn = at.session_state["zc_last_turn_result"]
    assert last_turn is not None
    assert last_turn.status == "clarification_needed"
    assert any(
        m["content"] == "Which student section should receive the new seminar?"
        for m in at.session_state["zc_chat_messages"]
    )
    tb = format_trace_badges(last_turn)
    assert tb["execution_mode"] == "autonomous"

    # Switch to Human Approval mode -> run quick demo Tuesday DB Lab prompt -> stages PENDING proposal!
    at.radio(key="zc_mode_radio").set_value("approval").run()
    at.button(key="btn_demo_tue_hard_add").click().run()
    assert not at.exception
    assert repo.get_active_schedule().revision_number == 1
    staged_id = at.session_state["zc_pending_proposal_id"]
    assert staged_id is not None

    # Verify persistent rerun recovery on a brand-new AppTest session pointing to the same JSON store!
    at_reloaded = AppTest.from_file(app_path, default_timeout=30)
    at_reloaded.session_state["zc_settings"] = settings
    at_reloaded.run()
    assert not at_reloaded.exception
    assert at_reloaded.session_state["zc_pending_proposal_id"] == staged_id

    # Click Approve & Commit button in the staged proposal banner -> commits Rev #2!
    at_reloaded.button(key=f"btn_approve_{staged_id}").click().run()
    assert not at_reloaded.exception
    assert repo.get_active_schedule().revision_number == 2
    assert len(repo.get_active_schedule().assignments) == 11
