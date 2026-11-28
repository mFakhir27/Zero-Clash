"""Tests for Phase 9 Gemini Interactions API runtime, recovery, rate limiting, and readiness."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from google.genai import errors as genai_errors
from google.genai._gaos.types.interactions import CreateModelInteraction, Interaction
from google.genai._gaos.google_genai import _add_output_properties_if_interaction
from google.genai._interactions.core import error as ix_errors
from pydantic import ValidationError
import pytest

from zeroclash.agent import (
    APPROVED_TOOL_NAMES,
    AgentSessionState,
    GeminiRetryPolicy,
    GeminiSchedulerAgent,
    ZeroClashAgentRuntime,
    build_system_instruction,
    check_client_readiness,
    classify_gemini_error,
    create_gemini_client,
    is_rate_limit_429,
    is_retryable_capacity_error,
    is_service_unavailable_503,
    run_connectivity_smoke_test,
)
from zeroclash.config import Settings
from zeroclash.data import build_cs_department_seed
from zeroclash.domain import ProposalStatus
from zeroclash.repository import LocalJsonRepository
from zeroclash.services import SchedulerService


def _sdk_interaction(
    *,
    interaction_id: str,
    status: str,
    steps: list[dict[str, Any]],
) -> Interaction:
    """Build an authentic SDK Interaction object using google-genai's own schema & helpers."""
    parsed = Interaction.model_validate(
        {
            "id": interaction_id,
            "status": status,
            "steps": steps,
        }
    )
    return _add_output_properties_if_interaction(parsed)


class _ScriptedInteractionsEndpoint:
    """Fake client.interactions validating every request against CreateModelInteraction."""

    def __init__(self, handler) -> None:
        self._handler = handler
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Interaction:
        CreateModelInteraction.model_validate(kwargs)
        self.calls.append(kwargs)
        result = self._handler(len(self.calls), kwargs)
        if isinstance(result, Exception):
            raise result
        return result


class _FakeGeminiClient:
    """Controlled fake Google Gen AI Developer client cleanly avoiding network traffic."""

    def __init__(self, handler, *, vertexai: bool = False) -> None:
        self.vertexai = vertexai
        self.interactions = _ScriptedInteractionsEndpoint(handler)
        self.models = SimpleNamespace(get=lambda model: {"name": model})


def _setup_runtime(
    tmp_path: Path,
    client: Any,
    *,
    max_calls: int = 25,
    max_tool_calls: int = 8,
    max_mutations: int = 4,
    max_model_rounds: int = 10,
    execution_mode: str | None = None,
) -> tuple[LocalJsonRepository, ZeroClashAgentRuntime, AgentSessionState]:
    repo = LocalJsonRepository(tmp_path / "schedule_store.json")
    repo.initialize_if_empty(build_cs_department_seed())
    service = SchedulerService(repository=repo)
    settings = Settings(
        _env_file=None,
        gemini_api_key="test-fake-key-do-not-leak",
        gemini_model="gemini-4-hydrogen",
        max_gemini_calls_per_session=max_calls,
    )
    runtime = ZeroClashAgentRuntime(
        scheduler_service=service,
        settings=settings,
        client=client,
        execution_mode=execution_mode,  # type: ignore[arg-type]
        max_tool_calls_per_turn=max_tool_calls,
        max_mutations_per_turn=max_mutations,
        max_model_rounds_per_turn=max_model_rounds,
        sleep_fn=lambda _delay: None,
    )
    return repo, runtime, runtime.create_session()


def test_basic_no_tool_turn_and_system_instruction_content(tmp_path: Path) -> None:
    """Scenarios 17, 51 & prompt rules: Default autonomous and optional approval system instructions + clarification detection."""
    auto_prompt = build_system_instruction("Asia/Karachi")
    assert "OR-Tools" in auto_prompt
    assert "Roman Urdu" in auto_prompt
    assert "get_schedule_overview" in auto_prompt
    assert "allow_move_others=False" in auto_prompt
    assert "AUTONOMOUS" in auto_prompt

    approval_prompt = build_system_instruction("Asia/Karachi", execution_mode="approval")
    assert "NEVER commit, approve, or reject" in approval_prompt

    # Both modes must clearly distinguish mandatory ("on Tuesday") from preference ("prefer
    # Tuesday") wording and route them to required_days/preferred_days respectively, and must
    # tell the agent to clarify rather than guess when an ADD looks like an existing activity.
    for prompt in (auto_prompt, approval_prompt):
        assert "required_days" in prompt
        assert "required_start_slots" in prompt
        assert "must be Tuesday" in prompt
        assert "propose_add" in prompt and "propose_update" in prompt
        assert "duplicate" in prompt.lower() or "ambiguous" in prompt.lower()

    def _handler(idx: int, req: dict[str, Any]) -> Interaction:
        if idx == 1:
            return _sdk_interaction(
                interaction_id="int_plain",
                status="completed",
                steps=[
                    {"type": "thought", "signature": "sig_secret_plain"},
                    {
                        "type": "model_output",
                        "content": [
                            {
                                "type": "text",
                                "text": "Please tell me which section and duration you need for Database Systems?",
                            }
                        ],
                    },
                ],
            )
        raise AssertionError("Unexpected extra API call.")

    fake = _FakeGeminiClient(_handler)
    _, runtime, session = _setup_runtime(tmp_path, fake)

    result = runtime.run_turn("Add a Database Systems lecture please.", session=session)
    assert result.status == "clarification_needed"
    assert result.trace.clarification_requested is True
    assert result.latest_proposal_id is None
    assert result.proposal is None
    assert result.trace.api_request_count == 1
    assert result.trace.tool_call_count == 0
    assert "sig_secret_plain" not in result.trace.model_dump_json()
    assert "test-fake-key" not in result.trace.model_dump_json()


def test_interactions_manual_tool_loop_english_roman_urdu_and_mixed(tmp_path: Path) -> None:
    """Scenarios 18-22 & 48-50: Multi-round manual Interactions loop for English, Roman Urdu, and mixed turns."""
    def _english_add_handler(idx: int, req: dict[str, Any]) -> Interaction:
        assert "tools" in req and len(req["tools"]) == len(APPROVED_TOOL_NAMES)
        if idx == 1:
            return _sdk_interaction(
                interaction_id="int_1",
                status="requires_action",
                steps=[
                    {"type": "thought", "signature": "sig_step_1"},
                    {
                        "type": "function_call",
                        "id": "call_ov_1",
                        "name": "get_schedule_overview",
                        "arguments": {},
                    },
                ],
            )
        if idx == 2:
            assert req["previous_interaction_id"] == "int_1"
            assert req["input"][0]["type"] == "function_result"
            assert req["input"][0]["call_id"] == "call_ov_1"
            assert req["input"][0]["name"] == "get_schedule_overview"
            ov_payload = json.loads(req["input"][0]["result"])
            assert ov_payload["ok"] is True
            return _sdk_interaction(
                interaction_id="int_2",
                status="requires_action",
                steps=[
                    {
                        "type": "function_call",
                        "id": "call_add_1",
                        "name": "propose_add",
                        "arguments": {
                            "title": "Machine Learning",
                            "person_id": "inst_tariq",
                            "group_id": "grp_bscs_4a",
                            "duration_slots": 3,
                            "required_resource_type": "lecture_hall",
                            "additional_resource_types": ["projector"],
                            "preferred_days": ["TUE"],
                            "preferred_start_slots": [0, 2],
                        },
                    }
                ],
            )
        if idx == 3:
            assert req["previous_interaction_id"] == "int_2"
            add_res = json.loads(req["input"][0]["result"])
            assert add_res["proposal_status"] == "PENDING"
            pid = add_res["proposal_id"]
            return _sdk_interaction(
                interaction_id="int_3",
                status="completed",
                steps=[
                    {
                        "type": "model_output",
                        "content": [
                            {
                                "type": "text",
                                "text": f"Created PENDING proposal {pid} for Machine Learning without moving existing classes.",
                            }
                        ],
                    }
                ],
            )
        raise AssertionError("Unexpected extra call.")

    repo_en, runtime_en, sess_en = _setup_runtime(
        tmp_path / "en", _FakeGeminiClient(_english_add_handler), execution_mode="approval"
    )
    res_en = runtime_en.run_turn(
        "Add a 90-minute Machine Learning lecture for BSCS-4A on Tuesday morning with Dr. Tariq and a projector.",
        session=sess_en,
    )
    assert res_en.status == "completed"
    assert res_en.proposal is not None
    assert res_en.proposal.status == ProposalStatus.PENDING
    assert res_en.latest_proposal_id == res_en.proposal.proposal_id
    assert res_en.trace.api_request_count == 3
    assert res_en.trace.tool_call_count == 2
    assert res_en.trace.tools_requested == ["get_schedule_overview", "propose_add"]
    assert res_en.trace.solver_statuses == ["OPTIMAL"]
    assert res_en.trace.validation_outcomes == [True]
    assert repo_en.get_active_schedule().revision_number == 1

    # Roman Urdu REPAIR flow.
    def _roman_urdu_repair_handler(idx: int, req: dict[str, Any]) -> Interaction:
        if idx == 1:
            return _sdk_interaction(
                interaction_id="int_ru_1",
                status="requires_action",
                steps=[
                    {"type": "function_call", "id": "fc_ov", "name": "get_schedule_overview", "arguments": {}}
                ],
            )
        if idx == 2:
            return _sdk_interaction(
                interaction_id="int_ru_2",
                status="requires_action",
                steps=[
                    {
                        "type": "function_call",
                        "id": "fc_rep",
                        "name": "propose_repair",
                        "arguments": {
                            "reason": "Sir Bilal unavailable Wednesday",
                            "unavailable_people": [
                                {
                                    "entity_id": "inst_bilal",
                                    "windows": [{"day": "WED", "start_slot": 0, "end_slot": 9}],
                                }
                            ],
                            "allow_move_others": False,
                        },
                    }
                ],
            )
        if idx == 3:
            rep_res = json.loads(req["input"][0]["result"])
            pid = rep_res["proposal_id"]
            return _sdk_interaction(
                interaction_id="int_ru_3",
                status="completed",
                steps=[
                    {
                        "type": "model_output",
                        "content": [
                            {
                                "type": "text",
                                "text": f"Sir Bilal ki affected class ke liye PENDING proposal {pid} tayyar hai; doosri classes disturb nahi ki gayin.",
                            }
                        ],
                    }
                ],
            )
        raise AssertionError("Unexpected extra call.")

    repo_ru, runtime_ru, sess_ru = _setup_runtime(
        tmp_path / "ru", _FakeGeminiClient(_roman_urdu_repair_handler), execution_mode="approval"
    )
    res_ru = runtime_ru.run_turn(
        "Sir Bilal Wednesday ko available nahi hain. Unki affected classes reschedule kar dein, doosri classes ko disturb na karein.",
        session=sess_ru,
    )
    assert res_ru.status == "completed"
    assert res_ru.proposal is not None and res_ru.proposal.status == ProposalStatus.PENDING
    assert "act_bscs6a_cn_lab" in res_ru.proposal.affected_activity_ids
    assert repo_ru.get_active_schedule().revision_number == 1

    # Mixed English / Roman Urdu UPDATE flow.
    def _mixed_update_handler(idx: int, req: dict[str, Any]) -> Interaction:
        if idx == 1:
            return _sdk_interaction(
                interaction_id="int_mx_1",
                status="requires_action",
                steps=[
                    {
                        "type": "function_call",
                        "id": "fc_upd",
                        "name": "propose_update",
                        "arguments": {
                            "activity_id": "act_bscs4a_db",
                            "preferred_resource_ids": ["room_lh_101"],
                        },
                    }
                ],
            )
        return _sdk_interaction(
            interaction_id="int_mx_2",
            status="completed",
            steps=[{"type": "model_output", "content": [{"type": "text", "text": "Room change proposal tayyar hai, approve karein."}]}],
        )

    repo_mx, runtime_mx, sess_mx = _setup_runtime(
        tmp_path / "mx", _FakeGeminiClient(_mixed_update_handler), execution_mode="approval"
    )
    res_mx = runtime_mx.run_turn("Database Systems wali class ka room LH-101 kar dein.", session=sess_mx)
    assert res_mx.status == "completed"
    assert res_mx.proposal is not None
    assert repo_mx.get_active_schedule().revision_number == 1


def test_tool_loop_limit_failed_tools_and_unknown_tool_blocked(tmp_path: Path) -> None:
    """Scenarios 23-25: Tool-call loops halt safely; failed & unknown/forbidden tools return is_error."""
    # Infinite loop halted at max_tool_calls=2.
    fake_loop = _FakeGeminiClient(
        lambda idx, req: _sdk_interaction(
            interaction_id=f"int_{idx}",
            status="requires_action",
            steps=[
                {"type": "function_call", "id": f"fc_{idx}", "name": "get_schedule_overview", "arguments": {}}
            ],
        )
    )
    _, runtime_loop, sess_loop = _setup_runtime(tmp_path / "loop", fake_loop, max_tool_calls=2)
    loop_res = runtime_loop.run_turn("Keep checking schedule", session=sess_loop)
    assert loop_res.status == "error"
    assert loop_res.trace.tool_call_count == 2
    assert "maximum limit of 2 tool calls" in loop_res.assistant_message

    # Unknown/forbidden tool + failed tool call return structured is_error results cleanly.
    def _error_recovery_handler(idx: int, req: dict[str, Any]) -> Interaction:
        if idx == 1:
            return _sdk_interaction(
                interaction_id="int_e1",
                status="requires_action",
                steps=[
                    {
                        "type": "function_call",
                        "id": "fc_forbid",
                        "name": "approve_proposal",
                        "arguments": {"proposal_id": "prop_1"},
                    }
                ],
            )
        if idx == 2:
            assert req["input"][0]["is_error"] is True
            err_body = json.loads(req["input"][0]["result"])
            assert err_body["error_type"] == "UnknownOrForbiddenToolError"
            return _sdk_interaction(
                interaction_id="int_e2",
                status="requires_action",
                steps=[
                    {
                        "type": "function_call",
                        "id": "fc_bad_ref",
                        "name": "propose_add",
                        "arguments": {
                            "title": "NLP",
                            "person_id": "inst_nonexistent",
                            "group_id": "grp_bscs_6a",
                            "duration_slots": 3,
                            "required_resource_type": "lecture_hall",
                        },
                    }
                ],
            )
        assert req["input"][0]["is_error"] is True
        return _sdk_interaction(
            interaction_id="int_e3",
            status="completed",
            steps=[
                {
                    "type": "model_output",
                    "content": [{"type": "text", "text": "Approval requires human review, and that instructor does not exist."}],
                }
            ],
        )

    repo_err, runtime_err, sess_err = _setup_runtime(
        tmp_path / "err_tools", _FakeGeminiClient(_error_recovery_handler)
    )
    err_res = runtime_err.run_turn("Approve and add ghost instructor", session=sess_err)
    assert err_res.status == "completed"
    assert err_res.trace.tool_call_count == 2
    assert len(err_res.trace.errors) == 2
    assert repo_err.get_active_schedule().revision_number == 1


def test_expired_previous_interaction_fallback_preserves_history_and_never_repeats_tools(
    tmp_path: Path,
) -> None:
    """Scenarios 26-32: Stateful multi-turn, mid-turn & cross-turn expired recovery via store=False, no tool replay, no false fallback."""
    propose_add_exec_count = 0

    # Mid-turn expiration: Turn 1 creates proposal in stateful mode; sending function_result hits expired 404.
    # Fallback must replay full history (including thought+signature & function_result) with store=False
    # WITHOUT calling propose_add a second time!
    def _mid_turn_expire_handler(idx: int, req: dict[str, Any]) -> Interaction:
        if idx == 1:
            return _sdk_interaction(
                interaction_id="int_turn1",
                status="requires_action",
                steps=[
                    {"type": "thought", "signature": "c2lnX3Rob3VnaHRfMQ=="},
                    {
                        "type": "function_call",
                        "id": "call_add_once",
                        "name": "propose_add",
                        "arguments": {
                            "activity_id": "act_ml_stateless_test",
                            "title": "Machine Learning",
                            "person_id": "inst_tariq",
                            "group_id": "grp_bscs_4a",
                            "duration_slots": 3,
                            "required_resource_type": "lecture_hall",
                        },
                    },
                ],
            )
        if idx == 2:
            # Simulates previous_interaction_id="int_turn1" expired before sending function_result.
            assert req["previous_interaction_id"] == "int_turn1"
            raise ix_errors.NotFoundError(
                "previous_interaction_id 'int_turn1' has expired and was not found.",
                response=SimpleNamespace(status_code=404, request=None),
                body={"error": "Interaction expired"},
            )
        if idx == 3:
            # Recovery call must use store=False, NO previous_interaction_id, and full local history
            # preserving user_input, thought signature, function_call, AND function_result!
            assert req.get("store") is False
            assert "previous_interaction_id" not in req
            history = req["input"]
            assert [s["type"] for s in history] == [
                "user_input",
                "thought",
                "function_call",
                "function_result",
            ]
            assert history[1]["signature"] == "c2lnX3Rob3VnaHRfMQ=="
            assert history[3]["call_id"] == "call_add_once"
            return _sdk_interaction(
                interaction_id="int_stateless_recovered",
                status="completed",
                steps=[
                    {
                        "type": "model_output",
                        "content": [{"type": "text", "text": "Proposal created safely after stateless recovery."}],
                    }
                ],
            )
        if idx == 4:
            # Turn 2 continues in stateless store=False mode preserving all previous turns.
            assert req.get("store") is False
            assert "previous_interaction_id" not in req
            assert len(req["input"]) == 6  # turn1 (user,thought,fc,fr,model) + turn2 user
            return _sdk_interaction(
                interaction_id="int_turn2_stateless",
                status="completed",
                steps=[
                    {"type": "model_output", "content": [{"type": "text", "text": "Turn 2 stateless confirmation."}]}
                ],
            )
        raise AssertionError("Unexpected call.")

    repo, runtime, session = _setup_runtime(
        tmp_path / "expire", _FakeGeminiClient(_mid_turn_expire_handler)
    )
    orig_exec = runtime.tool_executor.execute_tool

    def _wrapped_exec(name: str, args: Any, *, call_id: str):
        nonlocal propose_add_exec_count
        if name == "propose_add":
            propose_add_exec_count += 1
        return orig_exec(name, args, call_id=call_id)

    runtime.tool_executor.execute_tool = _wrapped_exec  # type: ignore[method-assign]

    res1 = runtime.run_turn("Add ML lecture", session=session)
    assert res1.status == "completed"
    assert res1.trace.used_stateless_fallback is True
    assert res1.trace.interaction_mode == "stateless_replay"
    assert len(res1.trace.recovery_events) == 1
    assert propose_add_exec_count == 1
    assert res1.latest_proposal_id is not None
    assert session.interaction_mode == "stateless"
    assert session.api_calls_used == 3  # attempt 1 + failed attempt 2 + stateless recovery 3

    res2 = runtime.run_turn("Thanks, what happened?", session=session)
    assert res2.status == "completed"
    assert session.api_calls_used == 4

    # Generic HTTP 400 (NOT an expired interaction) must NOT switch to stateless fallback.
    def _generic_400_handler(idx: int, req: dict[str, Any]) -> Interaction:
        if idx == 1:
            return _sdk_interaction(
                interaction_id="int_ok",
                status="completed",
                steps=[{"type": "model_output", "content": [{"type": "text", "text": "Hi"}]}],
            )
        raise ix_errors.BadRequestError(
            "Invalid tool schema declaration property 'minimum'.",
            response=SimpleNamespace(status_code=400, request=None),
            body={"error": "INVALID_ARGUMENT"},
        )

    _, rt_400, sess_400 = _setup_runtime(tmp_path / "bad400", _FakeGeminiClient(_generic_400_handler))
    assert rt_400.run_turn("Hello", session=sess_400).status == "completed"
    res_400 = rt_400.run_turn("Follow up", session=sess_400)
    assert res_400.status == "error"
    assert res_400.trace.used_stateless_fallback is False
    assert sess_400.interaction_mode == "stateful"

    # Cross-turn expiration: Turn 1 completes cleanly with a proposal, Turn 2 previous_interaction_id expires,
    # stateless fallback sends full Turn 1 history + Turn 2 user input without re-executing Turn 1 tools.
    cross_add_calls = 0

    def _cross_turn_handler(idx: int, req: dict[str, Any]) -> Interaction:
        if idx == 1:
            return _sdk_interaction(
                interaction_id="int_t1_a",
                status="requires_action",
                steps=[
                    {"type": "thought", "signature": "c2lnX2Nyb3Nz"},
                    {
                        "type": "function_call",
                        "id": "fc_cross_1",
                        "name": "propose_add",
                        "arguments": {
                            "activity_id": "act_cross_turn",
                            "title": "Distributed Systems",
                            "person_id": "inst_tariq",
                            "group_id": "grp_bscs_4a",
                            "duration_slots": 3,
                            "required_resource_type": "lecture_hall",
                        },
                    },
                ],
            )
        if idx == 2:
            return _sdk_interaction(
                interaction_id="int_t1_b",
                status="completed",
                steps=[
                    {"type": "model_output", "content": [{"type": "text", "text": "Proposed Distributed Systems."}]}
                ],
            )
        if idx == 3:
            assert req["previous_interaction_id"] == "int_t1_b"
            raise ix_errors.BadRequestError(
                "previous_interaction_id not found or expired.",
                response=SimpleNamespace(status_code=400, request=None),
                body={"error": "previous_interaction_id expired"},
            )
        assert req.get("store") is False
        assert "previous_interaction_id" not in req
        assert [s["type"] for s in req["input"]] == [
            "user_input",
            "thought",
            "function_call",
            "function_result",
            "model_output",
            "user_input",
        ]
        return _sdk_interaction(
            interaction_id="int_cross_recovered",
            status="completed",
            steps=[{"type": "model_output", "content": [{"type": "text", "text": "Confirmed in stateless mode."}]}],
        )

    _, rt_cross, sess_cross = _setup_runtime(tmp_path / "cross", _FakeGeminiClient(_cross_turn_handler))
    orig_cross_exec = rt_cross.tool_executor.execute_tool

    def _count_cross_exec(name: str, args: Any, *, call_id: str):
        nonlocal cross_add_calls
        if name == "propose_add":
            cross_add_calls += 1
        return orig_cross_exec(name, args, call_id=call_id)

    rt_cross.tool_executor.execute_tool = _count_cross_exec  # type: ignore[method-assign]
    assert rt_cross.run_turn("Add Distributed Systems", session=sess_cross).status == "completed"
    res_cross2 = rt_cross.run_turn("Summarize what you proposed", session=sess_cross)
    assert res_cross2.status == "completed"
    assert res_cross2.trace.used_stateless_fallback is True
    assert cross_add_calls == 1


def test_session_rate_limiting_and_runtime_recreation_persistence(tmp_path: Path) -> None:
    """Scenarios 33-39: Counts all requests (continuations + fallback), isolates sessions, survives runtime recreation."""
    def _multi_round_or_expire(idx: int, req: dict[str, Any]) -> Interaction:
        if idx % 2 == 1:
            return _sdk_interaction(
                interaction_id=f"int_{idx}",
                status="requires_action",
                steps=[{"type": "function_call", "id": f"fc_{idx}", "name": "get_schedule_overview", "arguments": {}}],
            )
        return _sdk_interaction(
            interaction_id=f"int_{idx}",
            status="completed",
            steps=[{"type": "model_output", "content": [{"type": "text", "text": "Checked schedule."}]}],
        )

    client_a = _FakeGeminiClient(_multi_round_or_expire)
    repo, rt_a, sess_a = _setup_runtime(tmp_path / "rl", client_a, max_calls=25)
    assert sess_a.api_calls_used == 0
    assert sess_a.remaining_calls == 25

    # Run 12 two-call turns -> 24 requests used.
    for n in range(12):
        r = rt_a.run_turn(f"Check schedule turn {n}", session=sess_a)
        assert r.status == "completed"
    assert sess_a.api_calls_used == 24
    assert sess_a.remaining_calls == 1

    # Independent session B starts at 0.
    sess_b = rt_a.create_session()
    assert sess_b.api_calls_used == 0

    # Recreating runtime with same session A preserves 24/25 count.
    rt_a_recreated = GeminiSchedulerAgent(
        scheduler_service=SchedulerService(repository=repo),
        settings=rt_a.settings,
        client=client_a,
    )
    # 13th turn consumes call #25 for initial overview call, then stops BEFORE call #26 on continuation.
    r_limit = rt_a_recreated.run_turn("One more check", session=sess_a)
    assert r_limit.status == "rate_limited"
    assert r_limit.trace.interaction_mode == "blocked_rate_limit"
    assert sess_a.api_calls_used == 25
    assert sess_a.remaining_calls == 0
    calls_before_extra = len(client_a.interactions.calls)

    # Another attempt in exhausted session makes ZERO API calls.
    r_blocked = rt_a_recreated.run_turn("Blocked", session=sess_a)
    assert r_blocked.status == "rate_limited"
    assert len(client_a.interactions.calls) == calls_before_extra
    assert sess_b.api_calls_used == 0


def test_readiness_error_classification_and_client_security(tmp_path: Path) -> None:
    """Scenarios 40-47: API key errors, quota/rate-limit, unsupported model, network, malformed response, SDK check."""
    # Never uses vertexai=True.
    valid_settings = Settings(_env_file=None, gemini_api_key="AIzaDummyKeyForUnitTest", gemini_model="gemini-4-hydrogen")
    real_cfg_client = create_gemini_client(valid_settings)
    assert getattr(real_cfg_client, "vertexai", False) is False

    # Readiness checks without making live API calls.
    missing_key_report = check_client_readiness(Settings(_env_file=None, gemini_api_key=""))
    assert missing_key_report.ready is False
    assert any("GEMINI_API_KEY" in e for e in missing_key_report.errors)

    old_sdk_report = check_client_readiness(valid_settings, sdk_version_override="2.2.9")
    assert old_sdk_report.ready is False
    assert old_sdk_report.sdk_compatible is False

    ready_report = check_client_readiness(valid_settings)
    assert ready_report.ready is True
    assert ready_report.uses_vertex_ai is False
    assert ready_report.tools_valid is True

    # Missing key when running a turn without injected client fails cleanly without network calls.
    repo = LocalJsonRepository(tmp_path / "nokey" / "store.json")
    repo.initialize_if_empty(build_cs_department_seed())
    rt_no_key = ZeroClashAgentRuntime(
        scheduler_service=SchedulerService(repository=repo),
        settings=Settings(_env_file=None, gemini_api_key=""),
    )
    no_key_res = rt_no_key.run_turn("Add ML")
    assert no_key_res.status == "error"
    assert "GEMINI_API_KEY" in no_key_res.assistant_message

    # Smoke test respects custom mock & counts API requests without printing API keys.
    smoke_sess = AgentSessionState(max_api_calls=25)
    smoke_client = _FakeGeminiClient(
        lambda idx, req: _sdk_interaction(
            interaction_id="int_smoke",
            status="completed",
            steps=[{"type": "model_output", "content": [{"type": "text", "text": "OK"}]}],
        )
    )
    smoke = run_connectivity_smoke_test(valid_settings, session=smoke_sess, client=smoke_client)
    assert smoke.ok is True
    assert smoke.response_preview == "OK"
    assert smoke_sess.api_calls_used == 2

    # Error categories: auth, quota, rate limit, unsupported model, network timeout, malformed output.
    scenarios = [
        (
            ix_errors.AuthenticationError(
                "API key not valid: AIzaSecretKeyLeakTest",
                response=SimpleNamespace(status_code=401, request=None),
                body={},
            ),
            "authentication",
        ),
        (
            ix_errors.RateLimitError(
                "Resource exhausted: quota exceeded.",
                response=SimpleNamespace(status_code=429, request=None),
                body={},
            ),
            "quota",
        ),
        (
            ix_errors.RateLimitError(
                "Too many requests per minute rate limit.",
                response=SimpleNamespace(status_code=429, request=None),
                body={},
            ),
            "rate limit",
        ),
        (
            ix_errors.NotFoundError(
                "Model 'gemini-unknown-9' is not supported for interactions.",
                response=SimpleNamespace(status_code=404, request=None),
                body={},
            ),
            "GEMINI_MODEL",
        ),
        (
            TimeoutError("Connection timed out reaching generativelanguage.googleapis.com"),
            "network",
        ),
    ]
    for idx, (exc, expected_substr) in enumerate(scenarios):
        def _raise_err(_call_idx: int, _req: dict[str, Any], _e: Exception = exc) -> Interaction:
            raise _e

        _, rt_e, s_e = _setup_runtime(tmp_path / f"err_{idx}", _FakeGeminiClient(_raise_err))
        res_e = rt_e.run_turn("Add class", session=s_e)
        assert res_e.status == "error"
        assert res_e.trace.used_stateless_fallback is False
        assert s_e.interaction_mode == "stateful"
        assert expected_substr.lower() in res_e.assistant_message.lower()
        assert "AIzaSecretKeyLeakTest" not in res_e.assistant_message

    # Malformed interaction response handled cleanly.
    class _BrokenInteractionsClient:
        vertexai = False
        interactions = SimpleNamespace(create=lambda **kwargs: SimpleNamespace(status="completed", steps="bad"))

    _, rt_malformed, s_mal = _setup_runtime(tmp_path / "malformed", _BrokenInteractionsClient())
    res_mal = rt_malformed.run_turn("Hello", session=s_mal)
    assert res_mal.status == "error"
    assert "malformed" in res_mal.assistant_message.lower()


def test_unanswered_user_input_rollback_and_live_runner_refuses_missing_key(
    tmp_path: Path,
) -> None:
    """Verify failed initial turn rolls back unanswered user_input and live runner requires key."""
    from zeroclash.agent.__main__ import LIVE_ACCEPTANCE_PROMPTS, run_live_acceptance_prompts

    assert len(LIVE_ACCEPTANCE_PROMPTS) == 2

    def _fail_first(_idx: int, _req: dict[str, Any]) -> Interaction:
        raise TimeoutError("Temporary timeout")

    _, rt, sess = _setup_runtime(tmp_path / "rollback", _FakeGeminiClient(_fail_first))
    res = rt.run_turn("Add OS lab", session=sess)
    assert res.status == "error"
    assert sess.history_steps == []
    assert sess.api_calls_used == 1

    # Explicit live runner safely exits non-zero without making API calls when key is missing.
    assert run_live_acceptance_prompts(Settings(_env_file=None, gemini_api_key="")) == 1


def _make_503_ix_error(message: str = "model experiencing high demand.") -> ix_errors.InternalServerError:
    return ix_errors.InternalServerError(
        f"Error code: 503 - {{'error': {{'code': 503, 'status': 'service_unavailable', 'message': '{message}'}}}}",
        response=SimpleNamespace(status_code=503, request=None),
        body={"error": {"code": 503, "status": "service_unavailable", "message": message}},
    )


def test_gemini_503_retry_followed_by_success_in_runtime_and_smoke_test(
    tmp_path: Path,
) -> None:
    """HTTP 503 triggers bounded jittered exponential backoff and recovers cleanly."""
    repo = LocalJsonRepository(tmp_path / "runtime_503_ok.json")
    repo.initialize_if_empty(build_cs_department_seed())
    service = SchedulerService(repository=repo)
    settings = Settings(
        _env_file=None,
        gemini_api_key="AIzaFakeTestKey503Success",
        gemini_model="gemini-4-hydrogen",
        max_gemini_calls_per_session=25,
    )

    def _flaky_503_then_ok(idx: int, _req: dict[str, Any]) -> Interaction:
        if idx in (1, 2):
            raise _make_503_ix_error()
        return _sdk_interaction(
            interaction_id="int_recovered_503",
            status="completed",
            steps=[{"type": "model_output", "content": [{"type": "text", "text": "Recovered cleanly."}]}],
        )

    sleeps: list[float] = []
    client = _FakeGeminiClient(_flaky_503_then_ok)
    policy = GeminiRetryPolicy(
        max_attempts=3,
        initial_delay_seconds=1.0,
        backoff_multiplier=2.0,
        max_delay_seconds=3.0,
        jitter_ratio=0.25,
    )
    runtime = ZeroClashAgentRuntime(
        scheduler_service=service,
        settings=settings,
        client=client,
        retry_policy=policy,
        sleep_fn=sleeps.append,
        rng_fn=lambda lo, hi: (lo + hi) / 2.0,
    )
    sess = runtime.create_session()
    res = runtime.run_turn("Which room is free on Monday?", session=sess)

    assert res.status == "completed"
    assert res.assistant_message == "Recovered cleanly."
    assert len(client.interactions.calls) == 3
    assert len(sleeps) == 2
    assert 0.75 <= sleeps[0] <= 1.25
    assert 1.5 <= sleeps[1] <= 2.5
    assert sleeps[1] > sleeps[0]
    assert all(0.0 <= s <= policy.max_delay_seconds for s in sleeps)
    assert res.trace.api_request_count == 3
    assert sess.api_calls_used == 3
    assert res.trace.retry_count == 2
    assert len(res.trace.retry_events) == 2
    assert all("503" in ev for ev in res.trace.retry_events)
    assert res.trace.errors == []
    assert res.proposal is None
    assert repo.get_active_schedule().revision_number == 1
    assert len(repo.list_history()) == 1

    # Verify jitter bounds & randomness plus max_delay cap.
    low_delays = [
        policy.compute_backoff_delay(attempt_number=n, rng_fn=lambda lo, _hi: lo)
        for n in (1, 2, 3)
    ]
    high_delays = [
        policy.compute_backoff_delay(attempt_number=n, rng_fn=lambda _lo, hi: hi)
        for n in (1, 2, 3)
    ]
    assert low_delays == [pytest.approx(1.0), pytest.approx(2.0), pytest.approx(3.0)]
    assert high_delays == [pytest.approx(1.25), pytest.approx(2.5), pytest.approx(3.0)]
    assert all(lo < hi for lo, hi in zip(low_delays[:2], high_delays[:2], strict=True))
    assert max(high_delays) <= policy.max_delay_seconds

    # Smoke test: models.get OK (1 call) + interactions.create fails once 503 then succeeds (2 calls).
    smoke_client = _FakeGeminiClient(
        lambda idx, _req: (
            _make_503_ix_error()
            if idx == 1
            else _sdk_interaction(
                interaction_id="int_smoke_503",
                status="completed",
                steps=[{"type": "model_output", "content": [{"type": "text", "text": "OK"}]}],
            )
        )
    )
    smoke_sleeps: list[float] = []
    smoke_sess = AgentSessionState(max_api_calls=25)
    smoke = run_connectivity_smoke_test(
        settings,
        session=smoke_sess,
        client=smoke_client,
        retry_policy=policy,
        sleep_fn=smoke_sleeps.append,
        rng_fn=lambda lo, hi: (lo + hi) / 2.0,
    )
    assert smoke.ok is True
    assert smoke.response_preview == "OK"
    assert smoke.attempts_made == 3
    assert smoke.retry_count == 1
    assert len(smoke.retry_events) == 1
    assert smoke.api_calls_used == 3
    assert smoke_sess.api_calls_used == 3
    assert len(smoke_sleeps) == 1


def test_gemini_503_repeated_exhausts_max_attempts_and_records_trace_errors(
    tmp_path: Path,
) -> None:
    """Repeated 503 stops after max 4 attempts (retries at 2s, 5s, 10s), logs trace events, and never exposes API keys."""
    with pytest.raises(ValidationError):
        GeminiRetryPolicy(max_attempts=5)
    with pytest.raises(ValidationError):
        GeminiRetryPolicy(max_attempts=0)

    repo = LocalJsonRepository(tmp_path / "runtime_503_fail.json")
    repo.initialize_if_empty(build_cs_department_seed())
    service = SchedulerService(repository=repo)
    settings = Settings(
        _env_file=None,
        gemini_api_key="AIzaFakeTestKey503Exhausted",
        gemini_model="gemini-4-hydrogen",
        max_gemini_calls_per_session=25,
    )

    def _always_503(_idx: int, _req: dict[str, Any]) -> Interaction:
        raise _make_503_ix_error("model experiencing high demand for key=AIzaLeakedSecret123")

    sleeps: list[float] = []
    client = _FakeGeminiClient(_always_503)
    runtime = ZeroClashAgentRuntime(
        scheduler_service=service,
        settings=settings,
        client=client,
        sleep_fn=sleeps.append,
        rng_fn=lambda lo, _hi: lo,
    )
    sess = runtime.create_session()
    res = runtime.run_turn("Add OS lab on Tuesday morning", session=sess)

    assert len(client.interactions.calls) == 4
    assert sleeps == [pytest.approx(2.0), pytest.approx(5.0), pytest.approx(10.0)]
    assert res.status == "error"
    assert "503" in res.assistant_message
    assert "high demand" in res.assistant_message.lower()
    assert "AIza" not in res.assistant_message
    assert res.trace.api_request_count == 4
    assert sess.api_calls_used == 4
    assert res.trace.retry_count == 3
    assert len(res.trace.retry_events) == 3
    assert len(res.trace.errors) == 1
    assert "AIza" not in res.trace.errors[0]
    assert res.trace.succeeded_model_name is None
    assert sess.history_steps == []

    # Smoke test: SDK ServerError(503) on models.get retries up to 4 attempts (3 jittered sleeps) and returns service_unavailable.
    model_get_calls = 0

    def _models_get_503(*, model: str) -> dict[str, str]:
        nonlocal model_get_calls
        model_get_calls += 1
        raise genai_errors.ServerError(
            503,
            {
                "error": {
                    "code": 503,
                    "status": "UNAVAILABLE",
                    "message": "model experiencing high demand.",
                }
            },
        )

    smoke_client = _FakeGeminiClient(_always_503)
    smoke_client.models = SimpleNamespace(get=_models_get_503)
    smoke_sess = AgentSessionState(max_api_calls=25)
    smoke_sleeps: list[float] = []
    smoke = run_connectivity_smoke_test(
        settings,
        session=smoke_sess,
        client=smoke_client,
        sleep_fn=smoke_sleeps.append,
        rng_fn=lambda _lo, hi: hi,
    )
    assert smoke.ok is False
    assert smoke.error_category == "service_unavailable"
    assert smoke.attempts_made == 4
    assert smoke.retry_count == 3
    assert len(smoke.retry_events) == 3
    assert model_get_calls == 4
    assert smoke_client.interactions.calls == []
    assert smoke_sleeps == [pytest.approx(2.5), pytest.approx(6.25), pytest.approx(12.5)]
    assert smoke_sess.api_calls_used == 4


def test_gemini_no_retry_for_non_503_errors(tmp_path: Path) -> None:
    """Auth errors, quota exhaustion, malformed 4xx, unsupported model, and 500 never retry."""
    assert is_service_unavailable_503(_make_503_ix_error()) is True
    assert (
        is_service_unavailable_503(
            genai_errors.ServerError(
                503, {"error": {"code": 503, "status": "UNAVAILABLE", "message": "high demand"}}
            )
        )
        is True
    )
    assert (
        classify_gemini_error(_make_503_ix_error()).category == "service_unavailable"
    )

    non_retryable: list[tuple[Exception, str]] = [
        (
            ix_errors.AuthenticationError(
                "API key not valid.",
                response=SimpleNamespace(status_code=401, request=None),
                body={},
            ),
            "authentication",
        ),
        (
            ix_errors.RateLimitError(
                "Resource exhausted: quota exceeded.",
                response=SimpleNamespace(status_code=429, request=None),
                body={},
            ),
            "quota",
        ),
        (
            ix_errors.BadRequestError(
                "Invalid JSON argument in request.",
                response=SimpleNamespace(status_code=400, request=None),
                body={},
            ),
            "api request failed",
        ),
        (
            ix_errors.NotFoundError(
                "Model 'gemini-bad-model' is not found.",
                response=SimpleNamespace(status_code=404, request=None),
                body={},
            ),
            "gemini_model",
        ),
        (
            ix_errors.InternalServerError(
                "Generic 500 internal error.",
                response=SimpleNamespace(status_code=500, request=None),
                body={},
            ),
            "api request failed",
        ),
    ]

    for idx, (exc, expected_msg_part) in enumerate(non_retryable):
        assert is_service_unavailable_503(exc) is False
        repo = LocalJsonRepository(tmp_path / f"no_retry_{idx}.json")
        repo.initialize_if_empty(build_cs_department_seed())
        service = SchedulerService(repository=repo)
        settings = Settings(
            _env_file=None,
            gemini_api_key="test-fake-key",
            gemini_model="gemini-4-hydrogen",
            max_gemini_calls_per_session=25,
        )
        sleeps: list[float] = []

        def _raise_once(_call_idx: int, _req: dict[str, Any], _err: Exception = exc) -> Interaction:
            raise _err

        client = _FakeGeminiClient(_raise_once)
        runtime = ZeroClashAgentRuntime(
            scheduler_service=service,
            settings=settings,
            client=client,
            sleep_fn=sleeps.append,
        )
        sess = runtime.create_session()
        res = runtime.run_turn("Add OS lab", session=sess)

        assert res.status == "error"
        assert expected_msg_part in res.assistant_message.lower()
        assert len(client.interactions.calls) == 1
        assert sleeps == []
        assert res.trace.retry_count == 0
        assert res.trace.retry_events == []
        assert res.trace.api_request_count == 1
        assert sess.api_calls_used == 1


def test_gemini_503_retries_count_against_session_limit_and_stateless_recovery(
    tmp_path: Path,
) -> None:
    """Every 503 retry counts toward MAX_GEMINI_CALLS_PER_SESSION and stops cleanly at the cap."""
    repo = LocalJsonRepository(tmp_path / "limit_503.json")
    repo.initialize_if_empty(build_cs_department_seed())
    service = SchedulerService(repository=repo)
    settings = Settings(
        _env_file=None,
        gemini_api_key="test-fake-key",
        gemini_model="gemini-4-hydrogen",
        max_gemini_calls_per_session=2,
    )

    sleeps: list[float] = []
    client = _FakeGeminiClient(lambda _idx, _req: (_ for _ in ()).throw(_make_503_ix_error()))
    runtime = ZeroClashAgentRuntime(
        scheduler_service=service,
        settings=settings,
        client=client,
        retry_policy=GeminiRetryPolicy(max_attempts=3),
        sleep_fn=sleeps.append,
        rng_fn=lambda lo, _hi: lo,
    )
    sess = runtime.create_session()
    res = runtime.run_turn("Hello", session=sess)

    assert res.status == "rate_limited"
    assert len(client.interactions.calls) == 2
    assert sess.api_calls_used == 2
    assert res.trace.api_request_count == 2
    assert res.trace.retry_count >= 1

    # Smoke test session cap stops 503 retries cleanly at cap without overshooting.
    smoke_sess = AgentSessionState(max_api_calls=2)
    smoke_sleeps: list[float] = []
    smoke_client = _FakeGeminiClient(lambda _idx, _req: (_ for _ in ()).throw(_make_503_ix_error()))
    smoke_client.models = SimpleNamespace(
        get=lambda **_kw: (_ for _ in ()).throw(
            genai_errors.ServerError(503, {"error": {"code": 503, "status": "UNAVAILABLE"}})
        )
    )
    smoke = run_connectivity_smoke_test(
        settings,
        session=smoke_sess,
        client=smoke_client,
        sleep_fn=smoke_sleeps.append,
        rng_fn=lambda lo, _hi: lo,
    )
    assert smoke.ok is False
    assert smoke.error_category == "rate_limit"
    assert smoke_sess.api_calls_used == 2
    assert smoke.attempts_made == 2
    assert smoke_client.interactions.calls == []

    # Stateless fallback after expired_interaction also handles transient 503 cleanly.
    settings_25 = Settings(
        _env_file=None,
        gemini_api_key="test-fake-key",
        gemini_model="gemini-4-hydrogen",
        max_gemini_calls_per_session=25,
    )

    def _expired_then_503_then_ok(idx: int, req: dict[str, Any]) -> Interaction:
        if idx == 1:
            assert req.get("previous_interaction_id") == "int_expired_prev"
            raise ix_errors.NotFoundError(
                "previous_interaction_id has expired.",
                response=SimpleNamespace(status_code=404, request=None),
                body={},
            )
        if idx == 2:
            assert req.get("store") is False
            raise _make_503_ix_error()
        assert req.get("store") is False
        return _sdk_interaction(
            interaction_id="int_stateless_after_503",
            status="completed",
            steps=[{"type": "model_output", "content": [{"type": "text", "text": "Fallback OK"}]}],
        )

    fb_sleeps: list[float] = []
    fb_client = _FakeGeminiClient(_expired_then_503_then_ok)
    fb_runtime = ZeroClashAgentRuntime(
        scheduler_service=service,
        settings=settings_25,
        client=fb_client,
        sleep_fn=fb_sleeps.append,
        rng_fn=lambda lo, hi: (lo + hi) / 2.0,
    )
    fb_sess = fb_runtime.create_session()
    fb_sess.last_interaction_id = "int_expired_prev"
    fb_sess.append_step({"type": "user_input", "content": [{"type": "text", "text": "Prev turn"}]})
    fb_sess.append_step({"type": "model_output", "content": [{"type": "text", "text": "Prev ans"}]})

    fb_res = fb_runtime.run_turn("Continue schedule check", session=fb_sess)
    assert fb_res.status == "completed"
    assert fb_res.assistant_message == "Fallback OK"
    assert fb_res.trace.used_stateless_fallback is True
    assert fb_sess.interaction_mode == "stateless"
    assert fb_res.trace.retry_count == 1
    assert fb_res.trace.api_request_count == 3
    assert fb_sess.api_calls_used == 3
    assert len(fb_sleeps) == 1


def test_create_gemini_client_disables_sdk_internal_retries_and_uses_developer_api() -> None:
    """Live SDK client uses Developer API only, preserves model name, and sets max_retries=0."""
    settings = Settings(
        _env_file=None,
        gemini_api_key="AIzaDummyUnitCheckKey12345",
    )
    assert settings.gemini_model == "gemini-4-hydrogen"
    assert settings.gemini_fallback_model == ""
    client = create_gemini_client(settings)
    assert client.vertexai is False
    assert client.interactions.sdk_configuration.retry_config.max_retries == 0


def test_default_backoff_delays_2s_5s_10s_with_jitter_on_503_and_429(
    tmp_path: Path,
) -> None:
    """Default policy retries HTTP 503 and HTTP 429 rate-limit spikes at ~2s, ~5s, ~10s, while never retrying quota exhaustion."""
    policy = GeminiRetryPolicy()
    assert policy.max_attempts == 4
    assert policy.backoff_delays_seconds == (2.0, 5.0, 10.0)
    assert policy.max_delay_seconds == 15.0

    min_delays = [policy.compute_backoff_delay(n, rng_fn=lambda lo, _hi: lo) for n in (1, 2, 3)]
    mid_delays = [
        policy.compute_backoff_delay(n, rng_fn=lambda lo, hi: (lo + hi) / 2.0) for n in (1, 2, 3)
    ]
    max_delays = [policy.compute_backoff_delay(n, rng_fn=lambda _lo, hi: hi) for n in (1, 2, 3)]
    assert min_delays == [pytest.approx(2.0), pytest.approx(5.0), pytest.approx(10.0)]
    assert max_delays == [pytest.approx(2.5), pytest.approx(6.25), pytest.approx(12.5)]
    assert all(lo < mid < hi for lo, mid, hi in zip(min_delays, mid_delays, max_delays, strict=True))

    rpm_429 = ix_errors.RateLimitError(
        "RESOURCE_EXHAUSTED: Quota exceeded for metric 'requests per minute'. Please retry in 2s.",
        response=SimpleNamespace(status_code=429, request=None),
        body={},
    )
    assert is_rate_limit_429(rpm_429) is True
    assert is_retryable_capacity_error(rpm_429) is True

    quota_err = ix_errors.RateLimitError(
        "Resource exhausted: quota exceeded.",
        response=SimpleNamespace(status_code=429, request=None),
        body={},
    )
    assert is_rate_limit_429(quota_err) is False
    assert is_retryable_capacity_error(quota_err) is False

    repo = LocalJsonRepository(tmp_path / "retry_429_ok.json")
    repo.initialize_if_empty(build_cs_department_seed())
    service = SchedulerService(repository=repo)
    settings = Settings(
        _env_file=None,
        gemini_api_key="test-fake-key",
        gemini_model="gemini-4-hydrogen",
        max_gemini_calls_per_session=25,
    )

    def _three_429_then_ok(idx: int, req: dict[str, Any]) -> Interaction:
        assert req["model"] == "gemini-4-hydrogen"
        if idx <= 3:
            raise rpm_429
        return _sdk_interaction(
            interaction_id="int_429_recovered",
            status="completed",
            steps=[{"type": "model_output", "content": [{"type": "text", "text": "Recovered after 429."}]}],
        )

    sleeps: list[float] = []
    client = _FakeGeminiClient(_three_429_then_ok)
    runtime = ZeroClashAgentRuntime(
        scheduler_service=service,
        settings=settings,
        client=client,
        sleep_fn=sleeps.append,
        rng_fn=lambda lo, hi: (lo + hi) / 2.0,
    )
    sess = runtime.create_session()
    res = runtime.run_turn("List available labs", session=sess)

    assert res.status == "completed"
    assert res.assistant_message == "Recovered after 429."
    assert len(client.interactions.calls) == 4
    assert sleeps == [pytest.approx(2.25), pytest.approx(5.625), pytest.approx(11.25)]
    assert res.trace.api_request_count == 4
    assert res.trace.retry_count == 3
    assert len(res.trace.retry_events) == 3
    assert all("429" in ev for ev in res.trace.retry_events)
    assert res.trace.primary_model_name == "gemini-4-hydrogen"
    assert res.trace.succeeded_model_name == "gemini-4-hydrogen"
    assert res.trace.model_name == "gemini-4-hydrogen"
    assert res.trace.used_fallback_model is False


def test_quota_exhausted_classified_accurately_and_falls_back_fast(tmp_path: Path) -> None:
    """Exhausted daily/free-tier quota is classified as quota_exhausted (not rate_limit or
    service_unavailable), skips wasteful backoff retries on the primary model, and falls back
    immediately to GEMINI_FALLBACK_MODEL instead of being stuck retrying a quota that will not
    free up within the backoff window."""
    # 1. Classification: a realistic Gemini free-tier daily exhaustion message appends the same
    # "Please retry in Xs" wording used for transient per-minute throttling. It must still be
    # classified as quota_exhausted (via the "quota"/"resource_exhausted" signal), never rate_limit
    # or service_unavailable, and it must never retry.
    daily_exhaustion_exc = genai_errors.ClientError(
        429,
        {
            "error": {
                "code": 429,
                "status": "RESOURCE_EXHAUSTED",
                "message": (
                    "You exceeded your current quota, please check your plan and billing "
                    "details. * Quota exceeded for metric: generate_content_free_tier_requests, "
                    "limit: 50. Please retry in 23.87s."
                ),
            }
        },
    )
    classified = classify_gemini_error(daily_exhaustion_exc)
    assert classified.category == "quota_exhausted"
    assert is_service_unavailable_503(daily_exhaustion_exc) is False
    assert is_rate_limit_429(daily_exhaustion_exc) is False
    assert is_retryable_capacity_error(daily_exhaustion_exc) is False

    # A genuinely transient per-minute 429 that also happens to say "Please retry in" must still
    # classify as rate_limit (retryable), proving the reorder did not break that existing case.
    per_minute_exc = ix_errors.RateLimitError(
        "RESOURCE_EXHAUSTED: Quota exceeded for metric 'requests per minute'. Please retry in 2s.",
        response=SimpleNamespace(status_code=429, request=None),
        body={},
    )
    assert classify_gemini_error(per_minute_exc).category == "rate_limit"
    assert is_retryable_capacity_error(per_minute_exc) is True

    # 2. Runtime behavior: primary model fails once with the daily-exhaustion error (no retries,
    # no sleeps) and immediately falls back to the configured fallback model, which succeeds.
    repo = LocalJsonRepository(tmp_path / "quota_exhausted_fallback.json")
    repo.initialize_if_empty(build_cs_department_seed())
    service = SchedulerService(repository=repo)
    settings = Settings(
        _env_file=None,
        gemini_api_key="test-fake-key",
        gemini_model="gemini-4-hydrogen",
        gemini_fallback_model="gemini-3.8-flash",
        max_gemini_calls_per_session=25,
    )

    def _primary_quota_exhausted_fallback_ok(_idx: int, req: dict[str, Any]) -> Interaction:
        if req["model"] == "gemini-4-hydrogen":
            raise daily_exhaustion_exc
        assert req["model"] == "gemini-3.8-flash"
        return _sdk_interaction(
            interaction_id="int_quota_fb_ok",
            status="completed",
            steps=[{"type": "model_output", "content": [{"type": "text", "text": "Handled by fallback."}]}],
        )

    sleeps: list[float] = []
    client = _FakeGeminiClient(_primary_quota_exhausted_fallback_ok)
    runtime = ZeroClashAgentRuntime(
        scheduler_service=service,
        settings=settings,
        client=client,
        sleep_fn=sleeps.append,
        rng_fn=lambda lo, _hi: lo,
    )
    sess = runtime.create_session()
    res = runtime.run_turn("List available labs", session=sess)

    assert res.status == "completed"
    assert res.assistant_message == "Handled by fallback."
    # Exactly 2 calls total: ONE failed attempt on the primary model (no backoff retries against
    # an exhausted daily quota) followed by ONE successful fallback attempt.
    assert [c["model"] for c in client.interactions.calls] == [
        "gemini-4-hydrogen",
        "gemini-3.8-flash",
    ]
    assert sleeps == []
    assert res.trace.retry_count == 0
    assert res.trace.api_request_count == 2
    assert sess.api_calls_used == 2
    assert res.trace.primary_model_name == "gemini-4-hydrogen"
    assert res.trace.fallback_model_name == "gemini-3.8-flash"
    assert res.trace.succeeded_model_name == "gemini-3.8-flash"
    assert res.trace.used_fallback_model is True
    assert any("quota_exhausted" in ev for ev in res.trace.recovery_events)


def test_fallback_model_triggered_after_503_and_429_exhaustion_and_recorded_in_trace(
    tmp_path: Path,
) -> None:
    """When gemini-4-hydrogen fails 4x with 503/429 and gemini-3.8-flash is fallback, 1 fallback attempt runs and trace records it."""
    # Case 1: Primary gemini-4-hydrogen hits 503 4x -> fallback gemini-3.8-flash succeeds cleanly on attempt 1.
    repo1 = LocalJsonRepository(tmp_path / "fb_503.json")
    repo1.initialize_if_empty(build_cs_department_seed())
    service1 = SchedulerService(repository=repo1)
    settings1 = Settings(
        _env_file=None,
        gemini_api_key="test-fake-key",
        gemini_model="gemini-4-hydrogen",
        gemini_fallback_model="gemini-3.8-flash",
        max_gemini_calls_per_session=25,
    )

    def _primary_503_fallback_ok(_idx: int, req: dict[str, Any]) -> Interaction:
        if req["model"] == "gemini-4-hydrogen":
            raise _make_503_ix_error()
        assert req["model"] == "gemini-3.8-flash"
        return _sdk_interaction(
            interaction_id="int_fb_503_ok",
            status="completed",
            steps=[{"type": "model_output", "content": [{"type": "text", "text": "Handled by fallback."}]}],
        )

    sleeps1: list[float] = []
    client1 = _FakeGeminiClient(_primary_503_fallback_ok)
    rt1 = ZeroClashAgentRuntime(
        scheduler_service=service1,
        settings=settings1,
        client=client1,
        sleep_fn=sleeps1.append,
        rng_fn=lambda lo, _hi: lo,
    )
    sess1 = rt1.create_session()
    res1 = rt1.run_turn("Which slots are open on Friday?", session=sess1)

    assert res1.status == "completed"
    assert res1.assistant_message == "Handled by fallback."
    assert [c["model"] for c in client1.interactions.calls] == [
        "gemini-4-hydrogen",
        "gemini-4-hydrogen",
        "gemini-4-hydrogen",
        "gemini-4-hydrogen",
        "gemini-3.8-flash",
    ]
    assert sleeps1 == [pytest.approx(2.0), pytest.approx(5.0), pytest.approx(10.0)]
    assert res1.trace.api_request_count == 5
    assert sess1.api_calls_used == 5
    assert res1.trace.retry_count == 3
    assert res1.trace.primary_model_name == "gemini-4-hydrogen"
    assert res1.trace.fallback_model_name == "gemini-3.8-flash"
    assert res1.trace.succeeded_model_name == "gemini-3.8-flash"
    assert res1.trace.model_name == "gemini-3.8-flash"
    assert res1.trace.used_fallback_model is True
    assert any("gemini-3.8-flash" in ev for ev in res1.trace.recovery_events)

    # Case 2: Multi-step tool turn: Hydrogen succeeds step 1 with thought signature, fails step 2 with 429 x4 -> Flash finishes once!
    repo2 = LocalJsonRepository(tmp_path / "fb_429_tools.json")
    repo2.initialize_if_empty(build_cs_department_seed())
    service2 = SchedulerService(repository=repo2)

    def _step1_ok_step2_primary_429_fallback_ok(_idx: int, req: dict[str, Any]) -> Interaction:
        if req["model"] == "gemini-4-hydrogen" and isinstance(req.get("input"), str):
            return _sdk_interaction(
                interaction_id="int_primary_step1",
                status="requires_action",
                steps=[
                    {
                        "type": "thought",
                        "signature": "sig_h2_overview",
                        "summary": [{"type": "text", "text": "Fetching schedule overview."}],
                    },
                    {
                        "type": "function_call",
                        "id": "call_fb_overview",
                        "name": "get_schedule_overview",
                        "arguments": {},
                    },
                ],
            )
        if req["model"] == "gemini-4-hydrogen":
            assert req.get("previous_interaction_id") == "int_primary_step1"
            raise genai_errors.ClientError(
                429,
                {
                    "error": {
                        "code": 429,
                        "status": "RESOURCE_EXHAUSTED",
                        "message": "Too many requests per minute.",
                    }
                },
            )
        assert req["model"] == "gemini-3.8-flash"
        assert "previous_interaction_id" not in req
        assert isinstance(req["input"], list)
        assert any(
            step.get("type") == "thought" and step.get("signature") == "sig_h2_overview"
            for step in req["input"]
        )
        assert any(step.get("type") == "function_result" for step in req["input"])
        return _sdk_interaction(
            interaction_id="int_fb_step2",
            status="completed",
            steps=[{"type": "model_output", "content": [{"type": "text", "text": "Overview via fallback."}]}],
        )

    sleeps2: list[float] = []
    client2 = _FakeGeminiClient(_step1_ok_step2_primary_429_fallback_ok)
    rt2 = ZeroClashAgentRuntime(
        scheduler_service=service2,
        settings=settings1,
        client=client2,
        sleep_fn=sleeps2.append,
        rng_fn=lambda lo, _hi: lo,
    )
    sess2 = rt2.create_session()
    res2 = rt2.run_turn("Summarize current schedule", session=sess2)

    assert res2.status == "completed"
    assert res2.assistant_message == "Overview via fallback."
    assert res2.trace.tool_call_count == 1
    assert res2.trace.tool_names == ["get_schedule_overview"]
    assert res2.trace.primary_model_name == "gemini-4-hydrogen"
    assert res2.trace.succeeded_model_name == "gemini-3.8-flash"
    assert res2.trace.model_name == "gemini-3.8-flash"
    assert res2.trace.used_fallback_model is True
    assert res2.trace.api_request_count == 6
    assert sess2.api_calls_used == 6

    # Case 3: Both primary (4 attempts) and fallback (1 initial attempt) fail 503 -> 5 requests total, clear error.
    sleeps3: list[float] = []
    client3 = _FakeGeminiClient(lambda _idx, _req: (_ for _ in ()).throw(_make_503_ix_error()))
    rt3 = ZeroClashAgentRuntime(
        scheduler_service=service1,
        settings=settings1,
        client=client3,
        sleep_fn=sleeps3.append,
        rng_fn=lambda lo, _hi: lo,
    )
    sess3 = rt3.create_session()
    res3 = rt3.run_turn("Hello", session=sess3)

    assert res3.status == "error"
    assert "gemini-4-hydrogen" in res3.assistant_message
    assert "gemini-3.8-flash" in res3.assistant_message
    assert [c["model"] for c in client3.interactions.calls] == [
        "gemini-4-hydrogen",
        "gemini-4-hydrogen",
        "gemini-4-hydrogen",
        "gemini-4-hydrogen",
        "gemini-3.8-flash",
    ]
    assert sleeps3 == [pytest.approx(2.0), pytest.approx(5.0), pytest.approx(10.0)]
    assert res3.trace.succeeded_model_name is None
    assert res3.trace.used_fallback_model is False
    assert res3.trace.api_request_count == 5
    assert sess3.api_calls_used == 5
    assert sess3.history_steps == []

    # Case 4: Smoke test fallback works cleanly with 1 fallback attempt after primary retry exhaustion.
    smoke_sleeps: list[float] = []
    smoke_client = _FakeGeminiClient(_primary_503_fallback_ok)
    smoke_sess = AgentSessionState(max_api_calls=25)
    smoke = run_connectivity_smoke_test(
        settings1,
        session=smoke_sess,
        client=smoke_client,
        sleep_fn=smoke_sleeps.append,
        rng_fn=lambda lo, _hi: lo,
    )
    assert smoke.ok is True
    assert smoke.primary_model_name == "gemini-4-hydrogen"
    assert smoke.succeeded_model_name == "gemini-3.8-flash"
    assert smoke.model_name == "gemini-3.8-flash"
    assert smoke.used_fallback_model is True
    assert smoke.attempts_made == 6
    assert smoke.retry_count == 3

    # Case 5: Invalid credentials never retry or trigger fallback (identical failure on any model).
    non_fallback_errors = [
        ix_errors.AuthenticationError(
            "Invalid API key.",
            response=SimpleNamespace(status_code=401, request=None),
            body={},
        ),
    ]
    for err in non_fallback_errors:
        client5 = _FakeGeminiClient(lambda _idx, _req, _e=err: (_ for _ in ()).throw(_e))
        rt5 = ZeroClashAgentRuntime(
            scheduler_service=service1,
            settings=settings1,
            client=client5,
            sleep_fn=lambda _d: None,
        )
        res5 = rt5.run_turn("Hello")
        assert res5.status == "error"
        assert len(client5.interactions.calls) == 1
        assert client5.interactions.calls[0]["model"] == "gemini-4-hydrogen"
        assert res5.trace.retry_count == 0
        assert res5.trace.used_fallback_model is False
        assert res5.trace.succeeded_model_name is None

    # Case 6: Exhausted quotas (billing-level or per-model RESOURCE_EXHAUSTED) never retry
    # against the primary model (no wasted backoff), and DO fall back immediately -- see
    # test_quota_exhausted_classified_accurately_and_falls_back_fast for the dedicated coverage.
    quota_errors = [
        ix_errors.RateLimitError(
            "Resource exhausted: billing quota exceeded.",
            response=SimpleNamespace(status_code=429, request=None),
            body={},
        ),
        ix_errors.RateLimitError(
            "Resource exhausted: quota exceeded.",
            response=SimpleNamespace(status_code=429, request=None),
            body={},
        ),
    ]
    for err in quota_errors:

        def _primary_quota_exhausted_then_fallback_ok(_idx: int, req: dict[str, Any], _e=err) -> Interaction:
            if req["model"] == "gemini-4-hydrogen":
                raise _e
            assert req["model"] == "gemini-3.8-flash"
            return _sdk_interaction(
                interaction_id="int_case6_fb_ok",
                status="completed",
                steps=[{"type": "model_output", "content": [{"type": "text", "text": "Handled by fallback."}]}],
            )

        client6 = _FakeGeminiClient(_primary_quota_exhausted_then_fallback_ok)
        rt6 = ZeroClashAgentRuntime(
            scheduler_service=service1,
            settings=settings1,
            client=client6,
            sleep_fn=lambda _d: None,
        )
        res6 = rt6.run_turn("Hello")
        assert res6.status == "completed"
        assert [c["model"] for c in client6.interactions.calls] == [
            "gemini-4-hydrogen",
            "gemini-3.8-flash",
        ]
        assert res6.trace.retry_count == 0
        assert res6.trace.used_fallback_model is True
        assert res6.trace.succeeded_model_name == "gemini-3.8-flash"


def test_hydrogen_interactions_tool_calling_thought_signatures_and_safe_model_switch(
    tmp_path: Path,
) -> None:
    """Verify gemini-4-hydrogen tool calling, thought signatures, continuation, and non-duplicating model switch."""
    repo = LocalJsonRepository(tmp_path / "hydrogen_compat.json")
    baseline = repo.initialize_if_empty(build_cs_department_seed())
    service = SchedulerService(repository=repo)
    settings = Settings(
        _env_file=None,
        gemini_api_key="test-fake-key",
        gemini_model="gemini-4-hydrogen",
        gemini_fallback_model="gemini-3.8-flash",
        max_gemini_calls_per_session=25,
    )

    add_calls_seen = 0

    def _hydrogen_then_flash_handler(idx: int, req: dict[str, Any]) -> Interaction:
        nonlocal add_calls_seen
        # Turn 1 Step 1 (Hydrogen): return thought signature + propose_add tool call
        if idx == 1:
            assert req["model"] == "gemini-4-hydrogen"
            assert req["input"] == "Add Software Architecture lecture for BSCS-4A on Friday morning."
            return _sdk_interaction(
                interaction_id="int_h2_1",
                status="requires_action",
                steps=[
                    {
                        "type": "thought",
                        "signature": "sig_h2_plan_add",
                        "summary": [{"type": "text", "text": "Creating proposal via propose_add."}],
                    },
                    {
                        "type": "function_call",
                        "id": "call_h2_add",
                        "name": "propose_add",
                        "arguments": {
                            "title": "Software Architecture",
                            "person_id": "inst_tariq",
                            "group_id": "grp_bscs_4a",
                            "duration_slots": 2,
                            "required_resource_type": "lecture_hall",
                            "preferred_days": ["FRI"],
                            "preferred_start_slots": [0, 2],
                        },
                    },
                ],
            )
        # Turn 1 Step 2 (Hydrogen continuation): carries function_result + previous_interaction_id
        if idx == 2:
            assert req["model"] == "gemini-4-hydrogen"
            assert req.get("previous_interaction_id") == "int_h2_1"
            assert isinstance(req["input"], list)
            assert req["input"][0]["type"] == "function_result"
            result_payload = json.loads(req["input"][0]["result"])
            assert result_payload["ok"] is True
            add_calls_seen += 1
            return _sdk_interaction(
                interaction_id="int_h2_2",
                status="completed",
                steps=[
                    {
                        "type": "model_output",
                        "content": [
                            {
                                "type": "text",
                                "text": f"Proposal {result_payload['proposal_id']} is pending approval.",
                            }
                        ],
                    }
                ],
            )
        # Turn 2 Attempts 1..4 (Hydrogen): hit 503 capacity error (verifying previous_interaction_id='int_h2_2')
        if req["model"] == "gemini-4-hydrogen":
            assert req.get("previous_interaction_id") == "int_h2_2"
            raise _make_503_ix_error()
        # Turn 2 Fallback (Flash): replays local history WITH thought signature, NO cross-model previous_interaction_id!
        assert req["model"] == "gemini-3.8-flash"
        assert "previous_interaction_id" not in req
        assert isinstance(req["input"], list)
        assert any(
            step.get("type") == "thought" and step.get("signature") == "sig_h2_plan_add"
            for step in req["input"]
        )
        assert any(
            step.get("type") == "function_call" and step.get("name") == "propose_add"
            for step in req["input"]
        )
        assert any(
            step.get("type") == "function_result" and step.get("name") == "propose_add"
            for step in req["input"]
        )
        return _sdk_interaction(
            interaction_id="int_flash_t2",
            status="completed",
            steps=[
                {
                    "type": "model_output",
                    "content": [{"type": "text", "text": "Your Software Architecture proposal is still pending review."}],
                }
            ],
        )

    sleeps: list[float] = []
    client = _FakeGeminiClient(_hydrogen_then_flash_handler)
    runtime = ZeroClashAgentRuntime(
        scheduler_service=service,
        settings=settings,
        client=client,
        execution_mode="approval",
        sleep_fn=sleeps.append,
        rng_fn=lambda lo, _hi: lo,
    )
    sess = runtime.create_session()

    res1 = runtime.run_turn(
        "Add Software Architecture lecture for BSCS-4A on Friday morning.",
        session=sess,
    )
    assert res1.status == "completed"
    assert res1.proposal is not None
    assert res1.latest_proposal_id == res1.proposal.proposal_id
    assert res1.proposal.status == ProposalStatus.PENDING
    assert res1.trace.primary_model_name == "gemini-4-hydrogen"
    assert res1.trace.succeeded_model_name == "gemini-4-hydrogen"
    assert res1.trace.model_name == "gemini-4-hydrogen"
    assert res1.trace.used_fallback_model is False
    assert add_calls_seen == 1
    assert repo.get_active_schedule() == baseline

    res2 = runtime.run_turn("Did that proposal get committed yet?", session=sess)
    assert res2.status == "completed"
    assert res2.trace.primary_model_name == "gemini-4-hydrogen"
    assert res2.trace.succeeded_model_name == "gemini-3.8-flash"
    assert res2.trace.model_name == "gemini-3.8-flash"
    assert res2.trace.used_fallback_model is True
    assert res2.trace.tool_call_count == 0
    assert add_calls_seen == 1
    assert repo.get_active_schedule() == baseline
    assert sess.last_interaction_model == "gemini-3.8-flash"


def test_audit_smoke_test_and_runtime_request_accounting_and_fallback_semantics(
    tmp_path: Path,
) -> None:
    """Audit guarantees: standalone smoke request accounting, 4+1 cap, honest fallback failure, and non-fallback guards."""
    settings = Settings(
        _env_file=None,
        gemini_api_key="test-fake-key",
        gemini_model="gemini-4-hydrogen",
        gemini_fallback_model="gemini-3.8-flash",
        max_gemini_calls_per_session=25,
    )

    # 1. Standalone smoke test (session=None) where Hydrogen fails 4x 503 and Flash fallback fails 1x 503.
    # Proves: 1 metadata call + 4 Hydrogen generation calls + 1 Flash generation call = 6 total requests,
    # zero hidden 6th generation call, nonzero api_calls_used, honest failure fields & error summary.
    meta_calls_1: list[str] = []

    def _meta_get_ok_1(*, model: str) -> dict[str, str]:
        meta_calls_1.append(model)
        return {"name": model}

    client_both_fail = _FakeGeminiClient(
        lambda _idx, _req: (_ for _ in ()).throw(_make_503_ix_error())
    )
    client_both_fail.models = SimpleNamespace(get=_meta_get_ok_1)
    sleeps_both_fail: list[float] = []

    smoke_both_fail = run_connectivity_smoke_test(
        settings,
        session=None,
        client=client_both_fail,
        sleep_fn=sleeps_both_fail.append,
        rng_fn=lambda lo, _hi: lo,
    )
    assert smoke_both_fail.ok is False
    assert meta_calls_1 == ["gemini-4-hydrogen"]
    assert [c["model"] for c in client_both_fail.interactions.calls] == [
        "gemini-4-hydrogen",
        "gemini-4-hydrogen",
        "gemini-4-hydrogen",
        "gemini-4-hydrogen",
        "gemini-3.8-flash",
    ]
    assert sleeps_both_fail == [pytest.approx(2.0), pytest.approx(5.0), pytest.approx(10.0)]
    assert smoke_both_fail.primary_model_name == "gemini-4-hydrogen"
    assert smoke_both_fail.fallback_model_name == "gemini-3.8-flash"
    assert smoke_both_fail.attempted_models == ["gemini-4-hydrogen", "gemini-3.8-flash"]
    assert smoke_both_fail.succeeded_model_name is None
    assert smoke_both_fail.used_fallback_model is False
    assert smoke_both_fail.model_name == "gemini-4-hydrogen"
    assert smoke_both_fail.metadata_request_count == 1
    assert smoke_both_fail.interactions_request_count == 5
    assert smoke_both_fail.attempts_made == 6
    assert smoke_both_fail.api_calls_used == 6
    assert smoke_both_fail.session_calls_used is None
    assert smoke_both_fail.retry_count == 3
    assert smoke_both_fail.error_category == "service_unavailable"
    assert smoke_both_fail.final_error_category == "service_unavailable"
    assert smoke_both_fail.error is not None
    assert "gemini-4-hydrogen" in smoke_both_fail.error
    assert "gemini-3.8-flash" in smoke_both_fail.error
    assert "also failed" in smoke_both_fail.error.lower()

    # 2. Standalone smoke test (session=None) where Hydrogen fails 4x 503 and Flash succeeds on its 1st attempt.
    meta_calls_2: list[str] = []

    def _primary_fail_flash_ok(_idx: int, req: dict[str, Any]) -> Interaction:
        if req["model"] == "gemini-4-hydrogen":
            raise _make_503_ix_error()
        return _sdk_interaction(
            interaction_id="int_smoke_flash_ok",
            status="completed",
            steps=[{"type": "model_output", "content": [{"type": "text", "text": "OK"}]}],
        )

    client_fb_ok = _FakeGeminiClient(_primary_fail_flash_ok)
    client_fb_ok.models = SimpleNamespace(
        get=lambda *, model: (meta_calls_2.append(model) or {"name": model})
    )
    sleeps_fb_ok: list[float] = []

    smoke_fb_ok = run_connectivity_smoke_test(
        settings,
        session=None,
        client=client_fb_ok,
        sleep_fn=sleeps_fb_ok.append,
        rng_fn=lambda lo, _hi: lo,
    )
    assert smoke_fb_ok.ok is True
    assert meta_calls_2 == ["gemini-4-hydrogen"]
    assert [c["model"] for c in client_fb_ok.interactions.calls] == [
        "gemini-4-hydrogen",
        "gemini-4-hydrogen",
        "gemini-4-hydrogen",
        "gemini-4-hydrogen",
        "gemini-3.8-flash",
    ]
    assert smoke_fb_ok.primary_model_name == "gemini-4-hydrogen"
    assert smoke_fb_ok.fallback_model_name == "gemini-3.8-flash"
    assert smoke_fb_ok.attempted_models == ["gemini-4-hydrogen", "gemini-3.8-flash"]
    assert smoke_fb_ok.succeeded_model_name == "gemini-3.8-flash"
    assert smoke_fb_ok.model_name == "gemini-3.8-flash"
    assert smoke_fb_ok.used_fallback_model is True
    assert smoke_fb_ok.final_error_category is None
    assert smoke_fb_ok.metadata_request_count == 1
    assert smoke_fb_ok.interactions_request_count == 5
    assert smoke_fb_ok.attempts_made == 6
    assert smoke_fb_ok.api_calls_used == 6
    assert smoke_fb_ok.session_calls_used is None

    # 3. Smoke test a genuinely non-fallback error (401 auth): Flash is never requested, since an
    # invalid/expired API key fails identically on every model. (Exhausted quota, by contrast, IS
    # fallback-eligible — see test_quota_exhausted_classified_accurately_and_falls_back_fast.)
    non_fallback_cases = [
        (
            ix_errors.AuthenticationError(
                "API key not valid.",
                response=SimpleNamespace(status_code=401, request=None),
                body={},
            ),
            "auth_error",
        ),
    ]
    for exc, expected_category in non_fallback_cases:
        c_no_fb = _FakeGeminiClient(lambda _idx, _req, _e=exc: (_ for _ in ()).throw(_e))
        s_no_fb = run_connectivity_smoke_test(
            settings,
            session=None,
            client=c_no_fb,
            sleep_fn=lambda _d: None,
        )
        assert s_no_fb.ok is False
        assert s_no_fb.error_category == expected_category
        assert s_no_fb.final_error_category == expected_category
        assert [c["model"] for c in c_no_fb.interactions.calls] == ["gemini-4-hydrogen"]
        assert s_no_fb.attempted_models == ["gemini-4-hydrogen"]
        assert s_no_fb.metadata_request_count == 1
        assert s_no_fb.interactions_request_count == 1
        assert s_no_fb.attempts_made == 2
        assert s_no_fb.api_calls_used == 2
        assert s_no_fb.retry_count == 0
        assert s_no_fb.used_fallback_model is False
        assert s_no_fb.succeeded_model_name is None

    # 4. Runtime multi-step + fallback accounting separates API calls, metadata calls, session budget, and tools.
    repo = LocalJsonRepository(tmp_path / "audit_runtime.json")
    repo.initialize_if_empty(build_cs_department_seed())
    service = SchedulerService(repository=repo)

    def _runtime_step1_tool_step2_fail_both(idx: int, req: dict[str, Any]) -> Interaction:
        if idx == 1:
            assert req["model"] == "gemini-4-hydrogen"
            return _sdk_interaction(
                interaction_id="int_audit_s1",
                status="requires_action",
                steps=[
                    {
                        "type": "function_call",
                        "id": "call_audit_ov",
                        "name": "get_schedule_overview",
                        "arguments": {},
                    }
                ],
            )
        raise _make_503_ix_error()

    rt_client = _FakeGeminiClient(_runtime_step1_tool_step2_fail_both)
    rt = ZeroClashAgentRuntime(
        scheduler_service=service,
        settings=settings,
        client=rt_client,
        sleep_fn=lambda _d: None,
        rng_fn=lambda lo, _hi: lo,
    )
    rt_sess = rt.create_session()
    rt_res = rt.run_turn("Show schedule", session=rt_sess)

    assert rt_res.status == "error"
    assert [c["model"] for c in rt_client.interactions.calls] == [
        "gemini-4-hydrogen",
        "gemini-4-hydrogen",
        "gemini-4-hydrogen",
        "gemini-4-hydrogen",
        "gemini-4-hydrogen",
        "gemini-3.8-flash",
    ]
    assert rt_res.trace.tool_call_count == 1
    assert rt_res.trace.metadata_request_count == 0
    assert rt_res.trace.interactions_request_count == 6
    assert rt_res.trace.api_request_count == 6
    assert rt_res.trace.session_calls_used == 6
    assert rt_sess.api_calls_used == 6
    assert rt_res.trace.primary_model_name == "gemini-4-hydrogen"
    assert rt_res.trace.fallback_model_name == "gemini-3.8-flash"
    assert rt_res.trace.attempted_models == ["gemini-4-hydrogen", "gemini-3.8-flash"]
    assert rt_res.trace.succeeded_model_name is None
    assert rt_res.trace.used_fallback_model is False
    assert rt_res.trace.model_name == "gemini-4-hydrogen"
    assert rt_res.trace.final_error_category == "service_unavailable"
    assert "gemini-4-hydrogen" in rt_res.assistant_message
    assert "gemini-3.8-flash" in rt_res.assistant_message


def test_live_acceptance_harness_safety_isolation_pending_and_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify --acceptance runner uses isolated temp seed stores, leaves persistent store untouched, keeps ADD/REPAIR PENDING, never commits, and cleans up."""
    from zeroclash.agent.__main__ import LIVE_ACCEPTANCE_PROMPTS, run_live_acceptance_prompts

    persistent_path = tmp_path / "persistent" / "schedule_store.json"
    persistent_repo = LocalJsonRepository(persistent_path)
    persistent_repo.initialize_if_empty(build_cs_department_seed())
    persistent_bytes_before = persistent_path.read_text(encoding="utf-8")

    # Configure custom local DB path pointing at persistent_path to prove acceptance ignores it.
    secret_key = "AIzaAcceptanceAuditSecretKeyDoNotLeak99"
    settings = Settings(
        _env_file=None,
        gemini_api_key=secret_key,
        gemini_model="gemini-4-hydrogen",
        gemini_fallback_model="gemini-3.8-flash",
        zeroclash_storage="local",
        zeroclash_local_db_path=persistent_path,
        max_gemini_calls_per_session=25,
    )

    prompt1, prompt2 = LIVE_ACCEPTANCE_PROMPTS

    def _scripted_acceptance(idx: int, req: dict[str, Any]) -> Interaction:
        # 1. Smoke test connectivity check
        if idx == 1:
            assert req.get("input") == "Reply with exactly: OK"
            return _sdk_interaction(
                interaction_id="int_acc_smoke",
                status="completed",
                steps=[{"type": "model_output", "content": [{"type": "text", "text": "OK"}]}],
            )
        # 2-4. Prompt 1 (ADD) -> overview -> propose_add -> completion
        if idx == 2:
            assert req.get("input") == prompt1
            return _sdk_interaction(
                interaction_id="int_acc_p1_1",
                status="requires_action",
                steps=[
                    {"type": "function_call", "id": "acc_ov_1", "name": "get_schedule_overview", "arguments": {}}
                ],
            )
        if idx == 3:
            return _sdk_interaction(
                interaction_id="int_acc_p1_2",
                status="requires_action",
                steps=[
                    {
                        "type": "function_call",
                        "id": "acc_add_1",
                        "name": "propose_add",
                        "arguments": {
                            "title": "Database Systems Lab",
                            "person_id": "inst_tariq",
                            "group_id": "grp_bscs_4a",
                            "duration_slots": 2,
                            "required_resource_type": "lecture_hall",
                            "preferred_days": ["TUE"],
                            "preferred_start_slots": [0, 2],
                        },
                    }
                ],
            )
        if idx == 4:
            add_payload = json.loads(req["input"][0]["result"])
            assert add_payload["proposal_status"] == "PENDING"
            return _sdk_interaction(
                interaction_id="int_acc_p1_3",
                status="completed",
                steps=[
                    {
                        "type": "model_output",
                        "content": [
                            {
                                "type": "text",
                                "text": f"Created PENDING ADD proposal {add_payload['proposal_id']}.",
                            }
                        ],
                    }
                ],
            )
        # 5-7. Prompt 2 (Roman Urdu REPAIR) -> overview -> propose_repair -> completion
        if idx == 5:
            assert req.get("input") == prompt2
            return _sdk_interaction(
                interaction_id="int_acc_p2_1",
                status="requires_action",
                steps=[
                    {"type": "function_call", "id": "acc_ov_2", "name": "get_schedule_overview", "arguments": {}}
                ],
            )
        if idx == 6:
            return _sdk_interaction(
                interaction_id="int_acc_p2_2",
                status="requires_action",
                steps=[
                    {
                        "type": "function_call",
                        "id": "acc_rep_1",
                        "name": "propose_repair",
                        "arguments": {
                            "reason": "Sir Bilal unavailable Wednesday",
                            "unavailable_people": [
                                {
                                    "entity_id": "inst_bilal",
                                    "windows": [{"day": "WED", "start_slot": 0, "end_slot": 9}],
                                }
                            ],
                            "allow_move_others": False,
                        },
                    }
                ],
            )
        if idx == 7:
            rep_payload = json.loads(req["input"][0]["result"])
            assert rep_payload["proposal_status"] == "PENDING"
            return _sdk_interaction(
                interaction_id="int_acc_p2_3",
                status="completed",
                steps=[
                    {
                        "type": "model_output",
                        "content": [
                            {
                                "type": "text",
                                "text": f"Created PENDING REPAIR proposal {rep_payload['proposal_id']}.",
                            }
                        ],
                    }
                ],
            )
        raise AssertionError(f"Unexpected acceptance call #{idx}")

    fake_client = _FakeGeminiClient(_scripted_acceptance)
    monkeypatch.setattr("zeroclash.agent.client.create_gemini_client", lambda _cfg, **kw: fake_client)
    monkeypatch.setattr("zeroclash.agent.runtime.create_gemini_client", lambda _cfg, **kw: fake_client)

    temp_store_paths: list[Path] = []
    forbidden_repo_ops: list[str] = []
    saved_proposals_by_store: list[tuple[Path, str, ProposalStatus]] = []
    observed_active_snapshots: list[tuple[Path, int, bool, int]] = []
    seed_baseline = build_cs_department_seed()

    class _AuditSpyRepository(LocalJsonRepository):
        def __init__(self, file_path: Path | str) -> None:
            super().__init__(file_path)
            temp_store_paths.append(self.file_path)

        def save_proposal(self, proposal):
            saved = super().save_proposal(proposal)
            saved_proposals_by_store.append((self.file_path, saved.proposal_id, saved.status))
            return saved

        def commit_proposal(self, proposal_id: str, actor: str = "human"):
            forbidden_repo_ops.append(f"commit:{proposal_id}:{actor}")
            return super().commit_proposal(proposal_id, actor=actor)

        def reject_proposal(self, proposal_id: str):
            forbidden_repo_ops.append(f"reject:{proposal_id}")
            return super().reject_proposal(proposal_id)

        def reset_to_seed(self, seed_state, actor: str = "human"):
            forbidden_repo_ops.append(f"reset:{actor}")
            return super().reset_to_seed(seed_state, actor=actor)

    class _AuditSpyService(SchedulerService):
        def approve_proposal(self, proposal_id: str, actor: str = "human"):
            forbidden_repo_ops.append(f"approve:{proposal_id}:{actor}")
            return super().approve_proposal(proposal_id, actor=actor)

        def reject_proposal(self, proposal_id: str):
            forbidden_repo_ops.append(f"service_reject:{proposal_id}")
            return super().reject_proposal(proposal_id)

    class _AuditSpyRuntime(ZeroClashAgentRuntime):
        def run_turn(self, user_message: str, session=None):
            res = super().run_turn(user_message, session=session)
            repo = self.scheduler_service.repository
            active = repo.get_active_schedule()
            matches_seed_structure = (
                active.activities == seed_baseline.activities
                and active.assignments == seed_baseline.assignments
            )
            observed_active_snapshots.append(
                (repo.file_path, active.revision_number, matches_seed_structure, len(repo.list_history()))
            )
            if res.latest_proposal_id is not None:
                stored_prop = repo.get_proposal(res.latest_proposal_id)
                assert stored_prop.status == ProposalStatus.PENDING
            return res

    monkeypatch.setattr("zeroclash.agent.__main__.LocalJsonRepository", _AuditSpyRepository)
    monkeypatch.setattr("zeroclash.agent.__main__.SchedulerService", _AuditSpyService)
    monkeypatch.setattr("zeroclash.agent.__main__.ZeroClashAgentRuntime", _AuditSpyRuntime)

    exit_code = run_live_acceptance_prompts(settings, execution_mode="approval")
    stdout = capsys.readouterr().out

    assert exit_code == 0
    # 1 & 2 & 3: Persistent store completely untouched.
    assert persistent_path.read_text(encoding="utf-8") == persistent_bytes_before
    assert len(temp_store_paths) == 2
    assert all(p.resolve() != persistent_path.resolve() for p in temp_store_paths)

    # 4, 5, 6: No approve, reject, commit, or reset calls ever executed.
    assert forbidden_repo_ops == []

    # 7: API key never exposed in CLI output.
    assert secret_key not in stdout
    assert "AIza" not in stdout

    # 8 & 9: Both ADD and REPAIR proposals remained PENDING, active schedule & revision unchanged.
    assert len(saved_proposals_by_store) == 2
    assert all(status == ProposalStatus.PENDING for _p, _pid, status in saved_proposals_by_store)
    assert len(observed_active_snapshots) == 2
    for _p, rev_num, matches_seed, history_len in observed_active_snapshots:
        assert rev_num == 1
        assert matches_seed is True
        assert history_len == 1

    assert '"active_revision_unchanged": true' in stdout
    assert '"active_schedule_uncommitted": true' in stdout

    # 10: Temporary acceptance directories and files cleaned up cleanly after exit.
    for temp_file in temp_store_paths:
        assert not temp_file.exists()
        assert not temp_file.parent.exists()


def test_autonomous_default_mode_add_update_repair_and_optional_approval_switch(
    tmp_path: Path,
) -> None:
    """Default runtime is autonomous: ADD, UPDATE, and REPAIR auto-commit sequentially; approval mode leaves PENDING."""
    from zeroclash.domain import OperationType
    from zeroclash.validator import validate_schedule

    def _scripted_autonomous(idx: int, req: dict[str, Any]) -> Interaction:
        # Turn 1: Autonomous ADD
        if idx == 1:
            return _sdk_interaction(
                interaction_id="int_a1",
                status="requires_action",
                steps=[
                    {
                        "type": "function_call",
                        "id": "call_auto_add",
                        "name": "propose_add",
                        "arguments": {
                            "activity_id": "act_ml_auto",
                            "title": "Machine Learning",
                            "person_id": "inst_tariq",
                            "group_id": "grp_bscs_4a",
                            "duration_slots": 3,
                            "required_resource_type": "lecture_hall",
                            "preferred_days": ["TUE"],
                            "preferred_start_slots": [2],
                        },
                    }
                ],
            )
        if idx == 2:
            payload = json.loads(req["input"][0]["result"])
            assert payload["ok"] is True
            assert payload["committed"] is True
            assert payload["committed_revision"] == 2
            assert payload["proposal_status"] == "APPROVED"
            return _sdk_interaction(
                interaction_id="int_a2",
                status="completed",
                steps=[{"type": "model_output", "content": [{"type": "text", "text": "Machine Learning added and committed at revision 2."}]}],
            )
        # Turn 2: Autonomous UPDATE
        if idx == 3:
            return _sdk_interaction(
                interaction_id="int_u1",
                status="requires_action",
                steps=[
                    {
                        "type": "function_call",
                        "id": "call_auto_upd",
                        "name": "propose_update",
                        "arguments": {
                            "activity_id": "act_bscs4a_db",
                            "preferred_resource_ids": ["room_lh_101"],
                        },
                    }
                ],
            )
        if idx == 4:
            payload = json.loads(req["input"][0]["result"])
            assert payload["committed"] is True
            assert payload["committed_revision"] == 3
            return _sdk_interaction(
                interaction_id="int_u2",
                status="completed",
                steps=[{"type": "model_output", "content": [{"type": "text", "text": "Database Systems updated and committed at revision 3."}]}],
            )
        # Turn 3: Autonomous REPAIR
        if idx == 5:
            return _sdk_interaction(
                interaction_id="int_r1",
                status="requires_action",
                steps=[
                    {
                        "type": "function_call",
                        "id": "call_auto_rep",
                        "name": "propose_repair",
                        "arguments": {
                            "reason": "Sir Bilal unavailable Wednesday",
                            "unavailable_people": [
                                {
                                    "entity_id": "inst_bilal",
                                    "windows": [{"day": "WED", "start_slot": 0, "end_slot": 9}],
                                }
                            ],
                            "allow_move_others": False,
                        },
                    }
                ],
            )
        if idx == 6:
            payload = json.loads(req["input"][0]["result"])
            assert payload["committed"] is True
            assert payload["committed_revision"] == 4
            return _sdk_interaction(
                interaction_id="int_r2",
                status="completed",
                steps=[{"type": "model_output", "content": [{"type": "text", "text": "Sir Bilal class repaired and committed at revision 4."}]}],
            )
        # Turn 4: Optional approval-mode override leaves proposal PENDING at revision 4
        if idx == 7:
            return _sdk_interaction(
                interaction_id="int_app1",
                status="requires_action",
                steps=[
                    {
                        "type": "function_call",
                        "id": "call_app_add",
                        "name": "propose_add",
                        "arguments": {
                            "activity_id": "act_sec_approval",
                            "title": "Information Security",
                            "person_id": "inst_ayesha",
                            "group_id": "grp_bscs_6a",
                            "duration_slots": 2,
                            "required_resource_type": "lecture_hall",
                        },
                    }
                ],
            )
        if idx == 8:
            payload = json.loads(req["input"][0]["result"])
            assert payload["committed"] is False
            assert payload["requires_human_approval"] is True
            assert payload["proposal_status"] == "PENDING"
            return _sdk_interaction(
                interaction_id="int_app2",
                status="completed",
                steps=[{"type": "model_output", "content": [{"type": "text", "text": "Information Security proposal is PENDING human approval."}]}],
            )
        raise AssertionError(f"Unexpected call #{idx}")

    repo, runtime, sess = _setup_runtime(tmp_path, _FakeGeminiClient(_scripted_autonomous))
    assert runtime.execution_mode == "autonomous"

    r1 = runtime.run_turn("Add Machine Learning for BSCS-4A.", session=sess)
    assert r1.status == "completed"
    assert r1.execution_mode == "autonomous"
    assert r1.committed_revisions == [2]
    assert r1.proposal is not None and r1.proposal.status == ProposalStatus.APPROVED
    assert r1.trace.auto_committed is True

    r2 = runtime.run_turn("Move Database Systems to LH-101.", session=sess)
    assert r2.committed_revisions == [3]

    state_before_rep = repo.get_active_schedule()
    r3 = runtime.run_turn("Sir Bilal Wednesday ko available nahi hain, repair kar dein.", session=sess)
    assert r3.committed_revisions == [4]
    final_auto = repo.get_active_schedule()
    assert final_auto.revision_number == 4
    assert validate_schedule(
        baseline_state=state_before_rep,
        candidate_state=final_auto,
        operation=OperationType.REPAIR,
        affected_activity_ids=["act_bscs6a_cn_lab"],
    ).passed

    r4 = runtime.run_turn(
        "Add Information Security for BSCS-6A.",
        session=sess,
        execution_mode="approval",
    )
    assert r4.execution_mode == "approval"
    assert r4.committed_revisions == []
    assert r4.requires_human_approval is True
    assert r4.proposal is not None and r4.proposal.status == ProposalStatus.PENDING
    assert repo.get_active_schedule().revision_number == 4


def test_autonomous_multi_step_demo_scenario_and_self_correction_recovery(
    tmp_path: Path,
) -> None:
    """Single autonomous turn executes overview -> REPAIR -> failed ADD -> self-corrected ADD (rev 1 -> 3)."""

    def _compound_handler(idx: int, req: dict[str, Any]) -> Interaction:
        if idx == 1:
            return _sdk_interaction(
                interaction_id="int_ms_1",
                status="requires_action",
                steps=[
                    {"type": "function_call", "id": "ms_ov", "name": "get_schedule_overview", "arguments": {}}
                ],
            )
        if idx == 2:
            # Step 1: REPAIR Wednesday disruption
            return _sdk_interaction(
                interaction_id="int_ms_2",
                status="requires_action",
                steps=[
                    {
                        "type": "function_call",
                        "id": "ms_rep",
                        "name": "propose_repair",
                        "arguments": {
                            "reason": "Sir Bilal unavailable Wednesday",
                            "unavailable_people": [
                                {
                                    "entity_id": "inst_bilal",
                                    "windows": [{"day": "WED", "start_slot": 0, "end_slot": 9}],
                                }
                            ],
                            "allow_move_others": False,
                        },
                    }
                ],
            )
        if idx == 3:
            rep_payload = json.loads(req["input"][0]["result"])
            assert rep_payload["committed"] is True
            assert rep_payload["committed_revision"] == 2
            # Step 2a: Intentional failure (invalid instructor ID -> self-corrects on next round!)
            return _sdk_interaction(
                interaction_id="int_ms_3",
                status="requires_action",
                steps=[
                    {
                        "type": "function_call",
                        "id": "ms_add_bad",
                        "name": "propose_add",
                        "arguments": {
                            "title": "Data Analytics",
                            "person_id": "inst_wrong",
                            "group_id": "grp_bscs_4a",
                            "duration_slots": 3,
                            "required_resource_type": "lecture_hall",
                            "additional_resource_types": ["projector"],
                        },
                    }
                ],
            )
        if idx == 4:
            err_payload = json.loads(req["input"][0]["result"])
            assert req["input"][0]["is_error"] is True
            assert err_payload["error_type"] == "EntityNotFoundError"
            # Step 2b: Self-corrected ADD with valid instructor ID against committed rev 2
            return _sdk_interaction(
                interaction_id="int_ms_4",
                status="requires_action",
                steps=[
                    {
                        "type": "function_call",
                        "id": "ms_add_ok",
                        "name": "propose_add",
                        "arguments": {
                            "activity_id": "act_data_analytics",
                            "title": "Data Analytics",
                            "person_id": "inst_tariq",
                            "group_id": "grp_bscs_4a",
                            "duration_slots": 3,
                            "required_resource_type": "lecture_hall",
                            "additional_resource_types": ["projector"],
                            "preferred_days": ["THU"],
                        },
                    }
                ],
            )
        if idx == 5:
            add_payload = json.loads(req["input"][0]["result"])
            assert add_payload["committed"] is True
            assert add_payload["committed_revision"] == 3
            return _sdk_interaction(
                interaction_id="int_ms_5",
                status="completed",
                steps=[
                    {
                        "type": "model_output",
                        "content": [
                            {
                                "type": "text",
                                "text": (
                                    "Both goals completed autonomously: Sir Bilal's lab repaired (rev 2) "
                                    "and Data Analytics added with projector on Thursday (rev 3)."
                                ),
                            }
                        ],
                    }
                ],
            )
        raise AssertionError(f"Unexpected call #{idx}")

    repo, runtime, sess = _setup_runtime(tmp_path, _FakeGeminiClient(_compound_handler))
    res = runtime.run_turn(
        "Sir Bilal Wednesday ko available nahi hain—unki lab reschedule karein without moving others, "
        "aur BSCS-4A ke liye Thursday ko Data Analytics ki 90-min class add kar dein with projector.",
        session=sess,
    )
    assert res.status == "completed"
    assert res.partial_completion is False
    assert res.committed_revisions == [2, 3]
    assert len(res.committed_proposal_ids) == 2
    assert res.trace.mutation_count == 2
    assert res.trace.model_round_count == 5
    assert repo.get_active_schedule().revision_number == 3
    activity_ids = {a.id for a in repo.get_active_schedule().activities}
    assert "act_data_analytics" in activity_ids
    history = repo.list_history()
    assert [h.revision_number for h in history] == [1, 2, 3]
    assert history[1].actor == "autonomous_agent"
    assert history[2].actor == "autonomous_agent"


def test_autonomous_idempotency_stateless_recovery_fallback_and_duplicate_calls(
    tmp_path: Path,
) -> None:
    """Duplicate call_id or same-turn identical args never re-commit across 503 fallback and stateless recovery."""
    repo = LocalJsonRepository(tmp_path / "idem.json")
    repo.initialize_if_empty(build_cs_department_seed())
    service = SchedulerService(repository=repo)
    settings = Settings(
        _env_file=None,
        gemini_api_key="test-fake-key",
        gemini_model="gemini-4-hydrogen",
        gemini_fallback_model="gemini-3.8-flash",
        max_gemini_calls_per_session=25,
    )

    add_args = {
        "title": "Cloud Computing",
        "person_id": "inst_tariq",
        "group_id": "grp_bscs_4a",
        "duration_slots": 3,
        "required_resource_type": "lecture_hall",
    }

    def _recovery_and_dup_handler(idx: int, req: dict[str, Any]) -> Interaction:
        if idx == 1:
            return _sdk_interaction(
                interaction_id="int_idem_1",
                status="requires_action",
                steps=[
                    {"type": "thought", "signature": "sig_idem_1"},
                    {"type": "function_call", "id": "call_cc_1", "name": "propose_add", "arguments": add_args},
                ],
            )
        if idx == 2:
            # Expired interaction right after call_cc_1 already committed rev 1 -> 2.
            raise ix_errors.NotFoundError(
                "previous_interaction_id expired.",
                response=SimpleNamespace(status_code=404, request=None),
                body={},
            )
        if idx == 3:
            # Stateless replay on primary hits 503 -> falls back to Flash!
            assert req.get("store") is False
            raise _make_503_ix_error()
        if idx == 4:
            # Flash receives stateless replay and mistakenly emits a duplicate call with same args & new id.
            assert req["model"] == "gemini-3.8-flash"
            return _sdk_interaction(
                interaction_id="int_idem_fb",
                status="requires_action",
                steps=[
                    {"type": "function_call", "id": "call_cc_dup_args", "name": "propose_add", "arguments": add_args}
                ],
            )
        if idx == 5:
            assert req.get("store") is False
            dup_res = json.loads(req["input"][-1]["result"])
            assert dup_res["idempotent_replay"] is True
            assert dup_res["committed_revision"] == 2
            return _sdk_interaction(
                interaction_id="int_idem_done",
                status="completed",
                steps=[{"type": "model_output", "content": [{"type": "text", "text": "Cloud Computing committed once at revision 2."}]}],
            )
        raise AssertionError(f"Unexpected call #{idx}")

    rt1 = ZeroClashAgentRuntime(
        scheduler_service=service,
        settings=settings,
        client=_FakeGeminiClient(_recovery_and_dup_handler),
        retry_policy=GeminiRetryPolicy(max_attempts=1),
        sleep_fn=lambda _d: None,
    )
    sess = rt1.create_session()
    res1 = rt1.run_turn("Add Cloud Computing for BSCS-4A.", session=sess)

    assert res1.status == "completed"
    assert res1.trace.used_stateless_fallback is True
    assert res1.trace.used_fallback_model is True
    assert res1.trace.idempotent_replay_count == 1
    assert res1.committed_revisions == [2]
    assert repo.get_active_schedule().revision_number == 2
    assert len([a for a in repo.get_active_schedule().activities if a.title == "Cloud Computing"]) == 1

    # Runtime recreation reusing same AgentSessionState + duplicate call_id 'call_cc_1' ALSO idempotent!
    def _replay_same_call_id_handler(idx: int, req: dict[str, Any]) -> Interaction:
        if idx == 1:
            return _sdk_interaction(
                interaction_id="int_recreate_1",
                status="requires_action",
                steps=[
                    {"type": "function_call", "id": "call_cc_1", "name": "propose_add", "arguments": add_args}
                ],
            )
        replayed = json.loads(req["input"][-1]["result"])
        assert replayed["idempotent_replay"] is True
        return _sdk_interaction(
            interaction_id="int_recreate_2",
            status="completed",
            steps=[{"type": "model_output", "content": [{"type": "text", "text": "Already executed."}]}],
        )

    rt2 = ZeroClashAgentRuntime(
        scheduler_service=service,
        settings=settings,
        client=_FakeGeminiClient(_replay_same_call_id_handler),
        sleep_fn=lambda _d: None,
    )
    res2 = rt2.run_turn("Retry check", session=sess)
    assert res2.status == "completed"
    assert res2.trace.idempotent_replay_count == 1
    assert repo.get_active_schedule().revision_number == 2


def test_autonomous_movement_authorization_and_stale_commit_recovery(
    tmp_path: Path,
) -> None:
    """Unauthorized unrelated movement stays PENDING; stale commit error refreshes & retries cleanly."""
    displace_args = {
        "reason": "Sir Bilal unavailable Mon 10:30-12:30 and Wed 08:00-10:00",
        "unavailable_people": [
            {
                "entity_id": "inst_bilal",
                "windows": [
                    {"day": "MON", "start_slot": 5, "end_slot": 9},
                    {"day": "WED", "start_slot": 0, "end_slot": 4},
                ],
            }
        ],
        "allow_move_others": True,
    }

    def _unauth_move_handler(idx: int, req: dict[str, Any]) -> Interaction:
        if idx == 1:
            return _sdk_interaction(
                interaction_id="int_mv_1",
                status="requires_action",
                steps=[
                    {"type": "function_call", "id": "call_mv_rep", "name": "propose_repair", "arguments": displace_args}
                ],
            )
        payload = json.loads(req["input"][0]["result"])
        assert payload["committed"] is False
        assert payload["requires_human_approval"] is True
        assert payload["proposal_status"] == "PENDING"
        assert "act_bscs2a_pf" in payload["displaced_unrelated_activity_ids"]
        return _sdk_interaction(
            interaction_id="int_mv_2",
            status="completed",
            steps=[{"type": "model_output", "content": [{"type": "text", "text": "Kept PENDING for human approval because Programming Fundamentals would move."}]}],
        )

    repo1, rt1, sess1 = _setup_runtime(tmp_path / "mv_unauth", _FakeGeminiClient(_unauth_move_handler))
    res_held = rt1.run_turn("Repair Sir Bilal schedule.", session=sess1)
    assert res_held.status == "completed"
    assert res_held.requires_human_approval is True
    assert res_held.committed_revisions == []
    assert res_held.proposal is not None and res_held.proposal.status == ProposalStatus.PENDING
    assert repo1.get_active_schedule().revision_number == 1

    # With explicit allow_move_others_authorized=True, same operation commits cleanly.
    def _auth_move_handler(idx: int, req: dict[str, Any]) -> Interaction:
        if idx == 1:
            return _sdk_interaction(
                interaction_id="int_mva_1",
                status="requires_action",
                steps=[
                    {"type": "function_call", "id": "call_mva_rep", "name": "propose_repair", "arguments": displace_args}
                ],
            )
        payload = json.loads(req["input"][0]["result"])
        assert payload["committed"] is True
        assert payload["committed_revision"] == 2
        return _sdk_interaction(
            interaction_id="int_mva_2",
            status="completed",
            steps=[{"type": "model_output", "content": [{"type": "text", "text": "Authorized displacement committed at rev 2."}]}],
        )

    repo2, rt2, sess2 = _setup_runtime(tmp_path / "mv_auth", _FakeGeminiClient(_auth_move_handler))
    res_auth = rt2.run_turn(
        "Repair Sir Bilal schedule (move others authorized).",
        session=sess2,
        allow_move_others_authorized=True,
    )
    assert res_auth.committed_revisions == [2]
    assert repo2.get_active_schedule().revision_number == 2

    # Stale revision conflict between propose_add and approve_proposal -> refresh overview & retry -> rev 3!
    stale_repo = LocalJsonRepository(tmp_path / "stale_rec" / "schedule_store.json")
    stale_repo.initialize_if_empty(build_cs_department_seed())
    stale_service = SchedulerService(repository=stale_repo)

    # Inject one external concurrent commit during the very first propose_add's approve_proposal check.
    orig_approve = stale_service.approve_proposal
    injected_race = False

    def _raced_approve(proposal_id: str, actor: str = "human"):
        nonlocal injected_race
        if not injected_race:
            injected_race = True
            # Concurrent external commit bumps active revision 1 -> 2 before agent's approve commits.
            ext_prop = stale_service.propose_update(
                __import__("zeroclash.domain", fromlist=["UpdateActivityRequest"]).UpdateActivityRequest(
                    activity_id="act_bscs4a_db",
                    title="Database Systems (External)",
                )
            )
            orig_approve(ext_prop.proposal_id, actor="external_admin")
        return orig_approve(proposal_id, actor=actor)

    stale_service.approve_proposal = _raced_approve  # type: ignore[method-assign]

    def _stale_recovery_handler(idx: int, req: dict[str, Any]) -> Interaction:
        add_payload_args = {
            "activity_id": "act_ml_raced",
            "title": "Machine Learning",
            "person_id": "inst_tariq",
            "group_id": "grp_bscs_4a",
            "duration_slots": 3,
            "required_resource_type": "lecture_hall",
        }
        if idx == 1:
            return _sdk_interaction(
                interaction_id="int_st_1",
                status="requires_action",
                steps=[{"type": "function_call", "id": "call_st_1", "name": "propose_add", "arguments": add_payload_args}],
            )
        if idx == 2:
            r1_res = json.loads(req["input"][0]["result"])
            assert r1_res["ok"] is False
            assert r1_res["committed"] is False
            assert r1_res["error_type"] == "StaleProposalError"
            return _sdk_interaction(
                interaction_id="int_st_2",
                status="requires_action",
                steps=[{"type": "function_call", "id": "call_st_ov", "name": "get_schedule_overview", "arguments": {}}],
            )
        if idx == 3:
            ov = json.loads(req["input"][0]["result"])
            assert ov["revision_number"] == 2
            return _sdk_interaction(
                interaction_id="int_st_3",
                status="requires_action",
                steps=[{"type": "function_call", "id": "call_st_2", "name": "propose_add", "arguments": add_payload_args}],
            )
        if idx == 4:
            r2_res = json.loads(req["input"][0]["result"])
            assert r2_res["committed"] is True
            assert r2_res["committed_revision"] == 3
            return _sdk_interaction(
                interaction_id="int_st_4",
                status="completed",
                steps=[{"type": "model_output", "content": [{"type": "text", "text": "Refreshed after concurrent edit and committed at rev 3."}]}],
            )
        raise AssertionError(f"Unexpected call #{idx}")

    stale_settings = Settings(
        _env_file=None,
        gemini_api_key="test-fake-key",
        gemini_model="gemini-4-hydrogen",
    )
    stale_rt = ZeroClashAgentRuntime(
        scheduler_service=stale_service,
        settings=stale_settings,
        client=_FakeGeminiClient(_stale_recovery_handler),
        sleep_fn=lambda _d: None,
    )
    stale_res = stale_rt.run_turn("Add Machine Learning for BSCS-4A.")
    assert stale_res.status == "completed"
    assert stale_res.committed_revisions == [3]
    assert len(stale_res.trace.commit_errors) == 1
    assert stale_repo.get_active_schedule().revision_number == 3


def test_autonomous_partial_completion_commit_failure_and_round_limits(
    tmp_path: Path,
) -> None:
    """Partial completion preserves committed rev, reports failure separately, and rolls back dangling turn steps on abort."""
    # Case 1: Step 1 commits (rev 1->2), Step 2 fails INFEASIBLE -> partial_completion=True.
    def _partial_infeasible_handler(idx: int, req: dict[str, Any]) -> Interaction:
        if idx == 1:
            return _sdk_interaction(
                interaction_id="int_pc_1",
                status="requires_action",
                steps=[
                    {
                        "type": "function_call",
                        "id": "pc_add_1",
                        "name": "propose_add",
                        "arguments": {
                            "activity_id": "act_pc_ok",
                            "title": "Theory of Automata",
                            "person_id": "inst_ayesha",
                            "group_id": "grp_bscs_4a",
                            "duration_slots": 2,
                            "required_resource_type": "lecture_hall",
                        },
                    }
                ],
            )
        if idx == 2:
            # Impossible duration during Friday Jummah / exceeding visiting faculty availability -> INFEASIBLE
            return _sdk_interaction(
                interaction_id="int_pc_2",
                status="requires_action",
                steps=[
                    {
                        "type": "function_call",
                        "id": "pc_add_fail",
                        "name": "propose_add",
                        "arguments": {
                            "title": "Impossible Seminar",
                            "person_id": "inst_bilal",
                            "group_id": "grp_bscs_2a",
                            "duration_slots": 12,
                            "required_resource_type": "lecture_hall",
                        },
                    }
                ],
            )
        fail_res = json.loads(req["input"][0]["result"])
        assert fail_res["ok"] is False
        assert fail_res["committed"] is False
        assert fail_res["solver_status"] == "INFEASIBLE"
        return _sdk_interaction(
            interaction_id="int_pc_3",
            status="completed",
            steps=[
                {
                    "type": "model_output",
                    "content": [
                        {
                            "type": "text",
                            "text": "Theory of Automata committed at revision 2, but Impossible Seminar could not be scheduled (INFEASIBLE).",
                        }
                    ],
                }
            ],
        )

    repo_pc, rt_pc, sess_pc = _setup_runtime(tmp_path / "pc", _FakeGeminiClient(_partial_infeasible_handler))
    res_pc = rt_pc.run_turn("Add Theory of Automata and a 6-hour Impossible Seminar with Sir Bilal.", session=sess_pc)
    assert res_pc.status == "completed"
    assert res_pc.partial_completion is True
    assert res_pc.committed_revisions == [2]
    assert repo_pc.get_active_schedule().revision_number == 2

    # Case 2: Commit failure via ScheduleValidationError -> committed_revisions=[] and commit_errors recorded.
    repo_cf = LocalJsonRepository(tmp_path / "cf" / "schedule_store.json")
    repo_cf.initialize_if_empty(build_cs_department_seed())
    svc_cf = SchedulerService(repository=repo_cf)
    from zeroclash.domain import ScheduleValidationError

    def _failing_approve(_proposal_id: str, actor: str = "human"):
        raise ScheduleValidationError(["Simulated independent commit re-validation failure."])

    svc_cf.approve_proposal = _failing_approve  # type: ignore[method-assign]
    rt_cf = ZeroClashAgentRuntime(
        scheduler_service=svc_cf,
        settings=Settings(_env_file=None, gemini_api_key="test-key", gemini_model="gemini-4-hydrogen"),
        client=_FakeGeminiClient(
            lambda idx, req: _sdk_interaction(
                interaction_id=f"int_cf_{idx}",
                status="requires_action" if idx == 1 else "completed",
                steps=(
                    [
                        {
                            "type": "function_call",
                            "id": "cf_add",
                            "name": "propose_add",
                            "arguments": {
                                "title": "Ethics",
                                "person_id": "inst_tariq",
                                "group_id": "grp_bscs_6a",
                                "duration_slots": 2,
                                "required_resource_type": "lecture_hall",
                            },
                        }
                    ]
                    if idx == 1
                    else [{"type": "model_output", "content": [{"type": "text", "text": "Commit failed validation."}]}]
                ),
            )
        ),
        sleep_fn=lambda _d: None,
    )
    res_cf = rt_cf.run_turn("Add Ethics for BSCS-6A.")
    assert res_cf.committed_revisions == []
    assert len(res_cf.trace.commit_errors) == 1
    assert repo_cf.get_active_schedule().revision_number == 1

    # Case 3: Model round limit aborts mid-turn AFTER step 1 committed -> partial_completion=True,
    # rev 2 preserved, dangling turn history rolled back, idempotency preserved.
    def _round_limit_handler(idx: int, req: dict[str, Any]) -> Interaction:
        if idx == 1:
            return _sdk_interaction(
                interaction_id="int_rl_1",
                status="requires_action",
                steps=[
                    {
                        "type": "function_call",
                        "id": "rl_add_1",
                        "name": "propose_add",
                        "arguments": {
                            "activity_id": "act_rl_committed",
                            "title": "Software Engineering",
                            "person_id": "inst_ayesha",
                            "group_id": "grp_bscs_4a",
                            "duration_slots": 2,
                            "required_resource_type": "lecture_hall",
                        },
                    }
                ],
            )
        return _sdk_interaction(
            interaction_id=f"int_rl_{idx}",
            status="requires_action",
            steps=[{"type": "function_call", "id": f"rl_ov_{idx}", "name": "get_schedule_overview", "arguments": {}}],
        )

    repo_rl, rt_rl, sess_rl = _setup_runtime(
        tmp_path / "rl_rounds",
        _FakeGeminiClient(_round_limit_handler),
        max_model_rounds=2,
    )
    res_rl = rt_rl.run_turn("Add Software Engineering then keep inspecting.", session=sess_rl)
    assert res_rl.status == "error"
    assert res_rl.trace.final_error_category == "model_round_limit"
    assert res_rl.partial_completion is True
    assert res_rl.committed_revisions == [2]
    assert repo_rl.get_active_schedule().revision_number == 2
    assert sess_rl.history_steps == []  # Dangling turn steps rolled back cleanly!
    assert "rl_add_1" in sess_rl.executed_tool_calls  # Idempotency preserved!


def test_live_acceptance_harness_autonomous_default_isolated_and_clean(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Default --acceptance runs autonomously inside isolated temp stores, leaves persistent store untouched, and cleans up."""
    from zeroclash.agent.__main__ import LIVE_ACCEPTANCE_PROMPTS, run_live_acceptance_prompts

    persistent_path = tmp_path / "persistent" / "schedule_store.json"
    persistent_repo = LocalJsonRepository(persistent_path)
    persistent_repo.initialize_if_empty(build_cs_department_seed())
    persistent_bytes_before = persistent_path.read_text(encoding="utf-8")

    settings = Settings(
        _env_file=None,
        gemini_api_key="AIzaAcceptanceAutoKeyDoNotLeak",
        gemini_model="gemini-4-hydrogen",
        gemini_fallback_model="gemini-3.8-flash",
        zeroclash_local_db_path=persistent_path,
    )
    prompt1, prompt2 = LIVE_ACCEPTANCE_PROMPTS

    def _scripted_auto_acceptance(idx: int, req: dict[str, Any]) -> Interaction:
        if idx == 1:
            return _sdk_interaction(
                interaction_id="acc_auto_smoke",
                status="completed",
                steps=[{"type": "model_output", "content": [{"type": "text", "text": "OK"}]}],
            )
        if idx == 2:
            assert req.get("input") == prompt1
            return _sdk_interaction(
                interaction_id="acc_auto_1",
                status="requires_action",
                steps=[
                    {
                        "type": "function_call",
                        "id": "acc_auto_add",
                        "name": "propose_add",
                        "arguments": {
                            "title": "Database Systems Lab",
                            "person_id": "inst_tariq",
                            "group_id": "grp_bscs_4a",
                            "duration_slots": 2,
                            "required_resource_type": "lecture_hall",
                            "preferred_days": ["TUE"],
                        },
                    }
                ],
            )
        if idx == 3:
            res = json.loads(req["input"][0]["result"])
            assert res["committed"] is True
            assert res["committed_revision"] == 2
            return _sdk_interaction(
                interaction_id="acc_auto_2",
                status="completed",
                steps=[{"type": "model_output", "content": [{"type": "text", "text": "Added and committed."}]}],
            )
        if idx == 4:
            assert req.get("input") == prompt2
            return _sdk_interaction(
                interaction_id="acc_auto_3",
                status="requires_action",
                steps=[
                    {
                        "type": "function_call",
                        "id": "acc_auto_rep",
                        "name": "propose_repair",
                        "arguments": {
                            "reason": "Sir Bilal unavailable Wednesday",
                            "unavailable_people": [
                                {
                                    "entity_id": "inst_bilal",
                                    "windows": [{"day": "WED", "start_slot": 0, "end_slot": 9}],
                                }
                            ],
                            "allow_move_others": False,
                        },
                    }
                ],
            )
        if idx == 5:
            res = json.loads(req["input"][0]["result"])
            assert res["committed"] is True
            assert res["committed_revision"] == 2
            return _sdk_interaction(
                interaction_id="acc_auto_4",
                status="completed",
                steps=[{"type": "model_output", "content": [{"type": "text", "text": "Repaired and committed."}]}],
            )
        raise AssertionError(f"Unexpected call #{idx}")

    fake_client = _FakeGeminiClient(_scripted_auto_acceptance)
    monkeypatch.setattr("zeroclash.agent.client.create_gemini_client", lambda _cfg, **kw: fake_client)
    monkeypatch.setattr("zeroclash.agent.runtime.create_gemini_client", lambda _cfg, **kw: fake_client)

    temp_paths: list[Path] = []
    orig_repo_cls = LocalJsonRepository

    class _TrackTempRepo(orig_repo_cls):
        def __init__(self, file_path: Path | str) -> None:
            super().__init__(file_path)
            temp_paths.append(self.file_path)

    monkeypatch.setattr("zeroclash.agent.__main__.LocalJsonRepository", _TrackTempRepo)
    exit_code = run_live_acceptance_prompts(settings)
    stdout = capsys.readouterr().out

    assert exit_code == 0
    assert persistent_path.read_text(encoding="utf-8") == persistent_bytes_before
    assert "AIza" not in stdout
    assert '"execution_mode": "autonomous"' in stdout
    assert '"active_revision_after": 2' in stdout
    assert len(temp_paths) == 2
    for tp in temp_paths:
        assert not tp.exists()
        assert not tp.parent.exists()
