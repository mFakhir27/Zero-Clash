"""Stage G: the real agent runtime coordinating workspace creation and generation.

Only the model's output is scripted (no network, no API key). The runtime, tool
executor, services, OR-Tools solver, validator and repository are all real. These
tests do NOT show that Gemini would choose these calls from natural language.
"""

from pathlib import Path

import pytest

from test_amal_academy_acceptance import _FakeGeminiClient, _sdk_interaction
from test_education_workspace import _college_request, _university_request
from zeroclash.agent.runtime import ZeroClashAgentRuntime
from zeroclash.config import Settings
from zeroclash.data import build_cs_department_seed
from zeroclash.repository import LocalJsonRepository
from zeroclash.services.scheduler_service import SchedulerService


def _call(idx: int, name: str, arguments: dict) -> object:
    return _sdk_interaction(
        interaction_id=f"int_{idx}",
        status="requires_action",
        steps=[
            {"type": "function_call", "id": f"call_{idx}", "name": name, "arguments": arguments}
        ],
    )


def _say(idx: int, text: str) -> object:
    return _sdk_interaction(
        interaction_id=f"int_{idx}",
        status="completed",
        steps=[{"type": "model_output", "content": [{"type": "text", "text": text}]}],
    )


def _runtime(tmp_path: Path, script: list) -> tuple:
    repo = LocalJsonRepository(tmp_path / "store.json")
    repo.initialize_if_empty(build_cs_department_seed())
    service = SchedulerService(repository=repo, generation_timeout_seconds=60.0)
    client = _FakeGeminiClient(lambda n, _req: script[n - 1](n))
    runtime = ZeroClashAgentRuntime(
        scheduler_service=service,
        settings=Settings(
            _env_file=None,
            gemini_api_key="test-fake-key-do-not-leak",
            gemini_model="gemini-4-hydrogen",
            max_gemini_calls_per_session=25,
        ),
        client=client,
        execution_mode="autonomous",
        sleep_fn=lambda _delay: None,
    )
    return repo, runtime, client


@pytest.mark.parametrize(
    ("build_request", "institution", "classes"),
    [(_college_request, "Example College", 27), (_university_request, "Example University", 12)],
)
def test_agent_continues_after_early_text_until_the_timetable_exists(
    tmp_path: Path, build_request, institution: str, classes: int
) -> None:
    """The model stops after creating the workspace; Python makes it finish."""
    arguments = build_request(confirm_replace_existing=True).model_dump(mode="json")
    script = [
        lambda n: _call(n, "create_institution_workspace", arguments),
        lambda n: _say(n, "I created the workspace."),
        lambda n: _call(n, "generate_full_timetable", {"reason": "Build the timetable"}),
        lambda n: _say(n, "The timetable is generated and committed."),
    ]
    repo, runtime, client = _runtime(tmp_path, script)

    result = runtime.run_turn(
        "Set up the institution and create its weekly timetable.",
        allow_workspace_replace_authorized=True,
    )

    state = repo.get_active_schedule()
    assert state.profile.name == institution
    assert len(state.activities) == len(state.assignments) == classes
    assert result.status == "completed"
    assert result.partial_completion is False
    assert result.trace.completion_check_count == 1
    assert result.trace.incomplete_workflow_steps == []
    assert result.trace.tool_names == [
        "create_institution_workspace",
        "generate_full_timetable",
    ]
    assert result.committed_revisions == [1, 2]
    assert len(client.interactions.calls) == 4
    assert "workflow check" in str(client.interactions.calls[2]["input"])


def test_python_reports_an_unfinished_workflow_even_if_the_model_claims_success(
    tmp_path: Path,
) -> None:
    """The check is bounded: one follow-up, then an honest status from Python."""
    arguments = _college_request(confirm_replace_existing=True).model_dump(mode="json")
    script = [
        lambda n: _call(n, "create_institution_workspace", arguments),
        lambda n: _say(n, "All done."),
        lambda n: _say(n, "Your timetable is ready."),
    ]
    repo, runtime, client = _runtime(tmp_path, script)

    result = runtime.run_turn(
        "Create the college timetable.", allow_workspace_replace_authorized=True
    )

    assert repo.get_active_schedule().assignments == []
    assert len(client.interactions.calls) == 3
    assert result.partial_completion is True
    assert result.trace.completion_check_count == 1
    assert result.trace.incomplete_workflow_steps == ["generate_full_timetable"]
    assert "NO timetable has been generated" in result.assistant_message


def test_agent_turn_without_replace_authorization_changes_nothing(tmp_path: Path) -> None:
    """Without the application's authorization the existing institution survives."""
    arguments = _college_request(confirm_replace_existing=True).model_dump(mode="json")
    script = [
        lambda n: _call(n, "create_institution_workspace", arguments),
        lambda n: _say(n, "I need the administrator to authorize replacing the workspace."),
    ]
    repo, runtime, _ = _runtime(tmp_path, script)

    result = runtime.run_turn("Set up Example College.")

    assert repo.get_active_schedule().profile.name == "Computer Science Department"
    assert result.committed_revisions == []
    assert result.trace.completion_check_count == 0
