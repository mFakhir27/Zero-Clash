"""When may ZeroClash change a teacher without asking?

Automatic only if ALL hold: the subject explicitly permits automatic substitution, the
replacement is approved, available and clash-free, and a recorded weekly workload limit
covers the new load. Anything missing becomes a PENDING proposal for an administrator.
Human Approval mode always waits. Tools, services, solver and validator are real.
"""

from pathlib import Path

import pytest

from test_agent_education_workflow import _call, _say
from test_amal_academy_acceptance import _FakeGeminiClient
from test_disruption_recovery import _absence_of, _department
from test_education_workspace import _university_request
from zeroclash.agent.runtime import ZeroClashAgentRuntime
from zeroclash.agent.tools import AgentToolExecutor
from zeroclash.config import Settings
from zeroclash.domain.exceptions import ScheduleValidationError
from zeroclash.domain.models import OperationType, ProposalStatus
from zeroclash.repository import LocalJsonRepository
from zeroclash.services.scheduler_service import SchedulerService
from zeroclash.solver.engine import solve_schedule
from zeroclash.validator.deterministic import analyze_timetable_feasibility, validate_schedule


def _workspace(
    tmp_path: Path, *, permitted: bool, workload_limit: int | None
) -> tuple[LocalJsonRepository, SchedulerService]:
    """Dr. Nadia leads Databases; Mr. Omar is approved to cover."""
    state = _department()
    state.subject_requirements = [
        r.model_copy(update={"allow_automatic_substitution": permitted})
        if r.id == "req_db"
        else r
        for r in state.subject_requirements
    ]
    state.people = [
        p.model_copy(update={"max_weekly_slots": workload_limit}) if p.id == "inst_omar" else p
        for p in state.people
    ]
    solved = solve_schedule(state, operation=OperationType.GENERATE, timeout_seconds=20.0)
    assert solved.assignments, solved.message
    state.assignments = list(solved.assignments)
    repo = LocalJsonRepository(tmp_path / "store.json")
    repo.initialize_if_empty(state)
    return repo, SchedulerService(repository=repo, solver_timeout_seconds=20.0)


def _run_agent_recovery(
    repo: LocalJsonRepository, service: SchedulerService, mode: str = "autonomous"
):
    executor = AgentToolExecutor(scheduler_service=service, execution_mode=mode)
    executor.start_new_turn(execution_mode=mode)
    arguments = _absence_of(repo, "inst_nadia").model_dump(mode="json")
    return executor.execute_tool("propose_recovery_alternatives", arguments, call_id="c1")


def _lead(repo: LocalJsonRepository, requirement_id: str = "req_db") -> str:
    return next(
        a.person_id
        for a in repo.get_active_schedule().activities
        if a.subject_requirement_id == requirement_id
    )


def test_fully_authorized_substitution_commits_automatically_and_is_traced(
    tmp_path: Path,
) -> None:
    repo, service = _workspace(tmp_path, permitted=True, workload_limit=10)

    outcome = _run_agent_recovery(repo, service)

    assert outcome.payload["committed"] is True, outcome.payload
    assert outcome.payload["requires_human_approval"] is False
    assert _lead(repo) == "inst_omar"
    [change] = outcome.record.teacher_changes
    assert change["decision"] == "auto_committed"
    assert change["reason"].startswith("inst_nadia is absent (")
    assert "Dr. Nadia Qureshi unavailable " in change["reason"]
    assert change["from_person_id"] == "inst_nadia"
    assert change["to_person_id"] == "inst_omar"
    assert change["to_person_name"] == "Mr. Omar Sheikh"
    assert change["affected_activity_ids"] == [change["activity_id"]]
    assert change["approval_reasons"] == []


@pytest.mark.parametrize(
    ("permitted", "limit", "expected_reason"),
    [
        (False, 10, "does not grant automatic substitution"),
        (True, None, "workload cannot be confirmed"),
    ],
)
def test_missing_authorization_or_workload_waits_for_an_administrator(
    tmp_path: Path, permitted: bool, limit: int | None, expected_reason: str
) -> None:
    repo, service = _workspace(tmp_path, permitted=permitted, workload_limit=limit)

    outcome = _run_agent_recovery(repo, service)

    assert outcome.payload["committed"] is False
    assert outcome.payload["requires_human_approval"] is True
    assert outcome.payload["authorization_required"] == "substitution_authorization"
    assert repo.get_active_schedule().revision_number == 1
    assert _lead(repo) == "inst_nadia"
    [change] = outcome.record.teacher_changes
    assert change["decision"] == "approval_required"
    assert change["to_person_id"] == "inst_omar"
    assert any(expected_reason in r for r in change["approval_reasons"])
    proposal_id = outcome.payload["proposal_id"]
    assert repo.get_proposal(proposal_id).status is ProposalStatus.PENDING

    # An autonomous actor is refused at the commit point; the proposal stays pending.
    with pytest.raises(ScheduleValidationError, match="Administrator approval is required"):
        service.approve_proposal(proposal_id, actor="autonomous_agent")
    assert repo.get_proposal(proposal_id).status is ProposalStatus.PENDING

    service.approve_proposal(proposal_id, actor="human")
    assert _lead(repo) == "inst_omar"


def test_approval_mode_waits_even_when_everything_is_authorized(tmp_path: Path) -> None:
    repo, service = _workspace(tmp_path, permitted=True, workload_limit=10)

    outcome = _run_agent_recovery(repo, service, mode="approval")

    assert outcome.payload["committed"] is False
    assert outcome.payload["requires_human_approval"] is True
    assert repo.get_active_schedule().revision_number == 1
    assert outcome.record.teacher_changes[0]["decision"] == "approval_required"


def test_the_update_tool_cannot_be_used_to_get_around_the_policy(tmp_path: Path) -> None:
    repo, service = _workspace(tmp_path, permitted=False, workload_limit=10)
    activity = next(
        a for a in repo.get_active_schedule().activities if a.person_id == "inst_nadia"
    )
    executor = AgentToolExecutor(scheduler_service=service, execution_mode="autonomous")
    executor.start_new_turn(execution_mode="autonomous")

    outcome = executor.execute_tool(
        "propose_update",
        {"activity_id": activity.id, "person_id": "inst_omar"},
        call_id="c1",
    )

    assert outcome.payload["committed"] is False, outcome.payload
    assert outcome.payload["authorization_required"] == "substitution_authorization"
    assert _lead(repo) == "inst_nadia"


def test_a_recorded_workload_limit_is_hard_everywhere(tmp_path: Path) -> None:
    repo, service = _workspace(tmp_path, permitted=True, workload_limit=1)

    plan = service.propose_recovery_alternatives(_absence_of(repo, "inst_nadia"))
    assert all(o.repair_context.strategy != "SUBSTITUTE_INSTRUCTOR" for o in plan.alternatives)
    assert any("workload limit" in r for r in plan.rejected_strategies)

    state = repo.get_active_schedule()
    overloaded = state.model_copy(deep=True)
    overloaded.people = [
        p.model_copy(update={"max_weekly_slots": 1}) if p.id == "inst_nadia" else p
        for p in overloaded.people
    ]
    solved = solve_schedule(overloaded, operation=OperationType.GENERATE, timeout_seconds=10.0)
    assert solved.status.value == "INFEASIBLE"
    assert "weekly limit of 1" in solved.message
    assert any("weekly limit of 1" in b for b in analyze_timetable_feasibility(overloaded))
    checked = validate_schedule(overloaded, overloaded, OperationType.GENERATE)
    assert any("weekly limit of 1" in e for e in checked.errors)


def test_admin_grant_is_audited_and_keeps_the_timetable(tmp_path: Path) -> None:
    repo, service = _workspace(tmp_path, permitted=False, workload_limit=10)
    before = repo.get_active_schedule()
    pending = service.propose_recovery_alternatives(
        _absence_of(repo, "inst_nadia")
    ).alternatives[0]

    with pytest.raises(ScheduleValidationError, match="cannot grant itself"):
        service.set_automatic_substitution(["req_db"], actor="autonomous_agent")
    after = service.set_automatic_substitution(["req_db"], actor="human")

    assert after.revision_number == before.revision_number + 1
    assert after.assignments == before.assignments
    assert after.activities == before.activities
    assert "Database Systems (req_db)" in repo.list_history()[-1].summary
    assert repo.get_proposal(pending.proposal_id).status is ProposalStatus.STALE
    assert _run_agent_recovery(repo, service).payload["committed"] is True


def test_the_agent_cannot_grant_permission_when_creating_a_workspace(tmp_path: Path) -> None:
    repo = LocalJsonRepository(tmp_path / "store.json")
    service = SchedulerService(repository=repo)
    request = _university_request()
    request.subjects = [
        s.model_copy(update={"allow_automatic_substitution": True}) for s in request.subjects
    ]
    executor = AgentToolExecutor(scheduler_service=service, execution_mode="autonomous")
    executor.start_new_turn(execution_mode="autonomous")

    outcome = executor.execute_tool(
        "create_institution_workspace", request.model_dump(mode="json"), call_id="c1"
    )

    assert outcome.payload["ok"] is True, outcome.payload
    assert "NOT granted" in outcome.payload["automatic_substitution_note"]
    assert not any(
        r.allow_automatic_substitution
        for r in repo.get_active_schedule().subject_requirements
    )


def test_turn_trace_records_the_teacher_change(tmp_path: Path) -> None:
    repo, service = _workspace(tmp_path, permitted=True, workload_limit=10)
    arguments = _absence_of(repo, "inst_nadia").model_dump(mode="json")
    script = [
        lambda n: _call(n, "propose_recovery_alternatives", arguments),
        lambda n: _say(n, "Mr. Omar Sheikh now covers the class."),
    ]
    runtime = ZeroClashAgentRuntime(
        scheduler_service=service,
        settings=Settings(
            _env_file=None, gemini_api_key="test-fake-key", gemini_model="gemini-4-hydrogen"
        ),
        client=_FakeGeminiClient(lambda n, _req: script[n - 1](n)),
        execution_mode="autonomous",
        sleep_fn=lambda _delay: None,
    )

    result = runtime.run_turn("Dr. Nadia is absent today.")

    assert [c["decision"] for c in result.trace.teacher_changes] == ["auto_committed"]
    assert result.trace.teacher_changes[0]["to_person_id"] == "inst_omar"


@pytest.mark.parametrize("permitted", [True, False])
def test_recovery_tool_reports_exact_old_and_new_placements(
    tmp_path: Path, permitted: bool
) -> None:
    """Regression from a live run: without placements the model invented the new day."""
    repo, service = _workspace(tmp_path, permitted=permitted, workload_limit=10)

    outcome = _run_agent_recovery(repo, service)

    for option in outcome.payload["alternatives"]:
        assert option["changes"]
        proposal = repo.get_proposal(option["proposal_id"])
        placed = {a.activity_id: a for a in proposal.proposed_state.assignments}
        for change in option["changes"]:
            new = placed[change["activity_id"]]
            assert change["to"].startswith(new.day.value)
            assert change["from"] and change["teacher"] and change["section"]
