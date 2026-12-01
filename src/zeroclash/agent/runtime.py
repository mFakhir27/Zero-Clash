"""Manual Interactions API orchestration loop, stateful continuation, and stateless recovery."""

from collections.abc import Callable
import json
import random
import re
import time
from typing import Any

from zeroclash.agent.client import (
    AgentConfigurationError,
    GeminiClassifiedError,
    GeminiRetryPolicy,
    GeminiRetryableCallError,
    check_client_readiness,
    classify_gemini_error,
    create_gemini_client,
    execute_with_retry,
    redact_sensitive_text,
)
from zeroclash.agent.prompts import build_system_instruction
from zeroclash.agent.session import AgentRateLimitExceededError, AgentSessionState
from zeroclash.agent.tools import AgentToolExecutor, build_tool_declarations
from zeroclash.agent.trace import AgentExecutionTrace, AgentTurnResult
from zeroclash.config import AgentExecutionMode, Settings, get_settings
from zeroclash.domain.models import DEFAULT_INSTITUTION_TIMEZONE, ScheduleProposal
from zeroclash.services.scheduler_service import SchedulerService


def _serialize_sdk_step(step: Any) -> dict[str, Any]:
    """Convert an SDK step or mock step into a canonical StepParam dict for local history."""
    if isinstance(step, dict):
        copied = dict(step)
        if copied.get("type") == "function_call" and "arguments" not in copied and "args" in copied:
            copied["arguments"] = copied.pop("args")
        return copied

    if hasattr(step, "model_dump"):
        dumped = step.model_dump(mode="json", exclude_none=True)
        if isinstance(dumped, dict):
            return dumped

    step_type = getattr(step, "type", None)
    if step_type == "function_call":
        raw_args = getattr(step, "arguments", None)
        if raw_args is None and hasattr(step, "args"):
            raw_args = getattr(step, "args")
        return {
            "type": "function_call",
            "id": str(getattr(step, "id", "")),
            "name": str(getattr(step, "name", "")),
            "arguments": raw_args if isinstance(raw_args, dict) else {},
        }
    if step_type == "thought":
        thought_dict: dict[str, Any] = {"type": "thought"}
        sig = getattr(step, "signature", None)
        if sig is not None:
            thought_dict["signature"] = sig
        summary = getattr(step, "summary", None)
        if summary is not None:
            thought_dict["summary"] = summary
        return thought_dict
    if step_type == "model_output":
        content = getattr(step, "content", None)
        return {
            "type": "model_output",
            "content": [
                c.model_dump(mode="json", exclude_none=True)
                if hasattr(c, "model_dump")
                else dict(c)
                if isinstance(c, dict)
                else {"type": "text", "text": str(getattr(c, "text", c))}
                for c in (content or [])
            ],
        }
    return {"type": str(step_type or "unknown")}


def _extract_output_text(interaction: Any) -> str:
    """Extract concatenated user-facing model response text cleanly."""
    output_text = getattr(interaction, "output_text", None)
    if isinstance(output_text, str) and output_text.strip():
        return output_text.strip()

    chunks: list[str] = []
    steps = getattr(interaction, "steps", None) or []
    for step in steps:
        step_type = step.get("type") if isinstance(step, dict) else getattr(step, "type", None)
        if step_type != "model_output":
            continue
        content = step.get("content") if isinstance(step, dict) else getattr(step, "content", None)
        for item in content or []:
            item_type = item.get("type") if isinstance(item, dict) else getattr(item, "type", None)
            if item_type == "text":
                txt = item.get("text") if isinstance(item, dict) else getattr(item, "text", None)
                if isinstance(txt, str) and txt.strip():
                    chunks.append(txt.strip())
    return "\n".join(chunks).strip()


def _extract_function_calls(interaction: Any) -> list[tuple[str, str, Any]]:
    """Return list of `(call_id, tool_name, raw_arguments)` for function_call steps."""
    calls: list[tuple[str, str, Any]] = []
    steps = getattr(interaction, "steps", None) or []
    for step in steps:
        step_type = step.get("type") if isinstance(step, dict) else getattr(step, "type", None)
        if step_type != "function_call":
            continue
        if isinstance(step, dict):
            call_id = step.get("id") or step.get("call_id") or ""
            name = step.get("name") or ""
            args = step.get("arguments", step.get("args"))
        else:
            call_id = getattr(step, "id", None) or getattr(step, "call_id", None) or ""
            name = getattr(step, "name", "") or ""
            has_arguments = hasattr(step, "arguments")
            args = getattr(step, "arguments") if has_arguments else getattr(step, "args", None)
        calls.append((str(call_id), str(name), args))
    return calls


# Bounded: Python asks the model to finish an incomplete supported workflow at most once.
MAX_COMPLETION_CHECKS = 1
_GENERATION_PENDING_FOLLOW_UP = (
    "[Automated ZeroClash workflow check, not a new user request] You created an "
    "institution workspace in this turn, but it contains no timetable yet and "
    "generate_full_timetable has not been called. If the user's request asked for a "
    "timetable, call generate_full_timetable now. If they asked only to set up the "
    "institution, say clearly that no timetable has been generated."
)

_PREVIEW_BEFORE_SAVING_RE = re.compile(
    r"(?:"
    r"\bbefore\s+(?:saving|committing|commit)\b"
    r"|\b(?:show|see|check|review|preview)\s+(?:me\s+)?(?:the\s+)?impact\b"
    r"|\bpreview\s+(?:only|first|this|the\s+change|the\s+changes|the\s+impact|before)\b"
    r"|\bas\s+a\s+preview\b"
    r"|\bdon['’]?t\s+(?:save|commit)\s+(?:yet|it\s+yet)\b"
    r"|\bdo\s+not\s+(?:save|commit)\s+(?:yet|it\s+yet)\b"
    r"|\bwithout\s+(?:saving|committing)\b"
    r"|\b(?:stage|hold|wait)\s+(?:it\s+)?for\s+(?:approval|review)\b"
    r"|\blet\s+me\s+(?:review|approve)\s+first\b"
    r"|\bdry[\s-]+run\b"
    r"|\b(?:save|commit)\s+karne\s+se\s+pehle\b"
    r"|\bpehle\s+(?:impact\s+)?(?:dikha|preview)\b"
    r"|\babhi\s+save\s+na\b"
    r")",
    re.IGNORECASE,
)

_BULK_DELETE_INTENT_RE = re.compile(
    r"(?:"
    r"\b(?:delete|remove|clear|wipe|erase|drop|khatam)\s+(?:all|every|the\s+entire|saari|sari|tamam)\s+"
    r"(?:classes|activities|courses|sessions|timetable|schedule|lectures|labs)\b"
    r"|\b(?:clear|wipe|empty|erase|delete)\s+(?:the\s+)?(?:entire|whole|full)\s+(?:timetable|schedule|catalog)\b"
    r"|\bwipe\s+(?:the\s+)?(?:timetable|schedule)\b"
    r")",
    re.IGNORECASE,
)


def _user_requested_preview_before_saving(user_message: str) -> bool:
    """Return True when the user explicitly asks to preview or review impact before saving."""
    return bool(_PREVIEW_BEFORE_SAVING_RE.search(user_message))


def _user_requested_bulk_delete(user_message: str) -> bool:
    """Return True when the user asks to delete or wipe all classes/activities."""
    return bool(_BULK_DELETE_INTENT_RE.search(user_message))


class ZeroClashAgentRuntime:
    """Orchestrates bilingual Gemini Interactions API calls with autonomous or approval execution."""

    def __init__(
        self,
        *,
        scheduler_service: SchedulerService,
        settings: Settings | None = None,
        client: Any | None = None,
        execution_mode: AgentExecutionMode | None = None,
        max_tool_calls_per_turn: int = 8,
        max_mutations_per_turn: int = 4,
        max_model_rounds_per_turn: int = 10,
        request_timeout_seconds: float = 30.0,
        retry_policy: GeminiRetryPolicy | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        rng_fn: Callable[[float, float], float] = random.uniform,
    ) -> None:
        if max_tool_calls_per_turn < 1:
            raise ValueError("max_tool_calls_per_turn must be at least 1.")
        if max_mutations_per_turn < 1:
            raise ValueError("max_mutations_per_turn must be at least 1.")
        if max_model_rounds_per_turn < 1:
            raise ValueError("max_model_rounds_per_turn must be at least 1.")
        self.scheduler_service = scheduler_service
        self.settings = settings or get_settings()
        self._injected_client = client
        self.execution_mode: AgentExecutionMode = (
            execution_mode if execution_mode is not None else self.settings.agent_execution_mode
        )
        self.max_tool_calls_per_turn = max_tool_calls_per_turn
        self.max_mutations_per_turn = max_mutations_per_turn
        self.max_model_rounds_per_turn = max_model_rounds_per_turn
        self.request_timeout_seconds = request_timeout_seconds
        self.retry_policy = retry_policy or GeminiRetryPolicy()
        self._sleep_fn = sleep_fn
        self._rng_fn = rng_fn
        self.tool_declarations = build_tool_declarations()
        self.tool_executor = AgentToolExecutor(
            scheduler_service=scheduler_service,
            execution_mode=self.execution_mode,
            max_mutations_per_turn=max_mutations_per_turn,
        )

        try:
            timezone = scheduler_service.repository.get_active_schedule().timezone
        except Exception:
            timezone = DEFAULT_INSTITUTION_TIMEZONE
        self._timezone = timezone
        self.system_instruction = build_system_instruction(
            timezone=timezone,
            execution_mode=self.execution_mode,
        )

    def create_session(self) -> AgentSessionState:
        """Create a fresh isolated AgentSessionState bounded by configured MAX_GEMINI_CALLS_PER_SESSION."""
        return AgentSessionState(max_api_calls=self.settings.max_gemini_calls_per_session)

    def _resolve_client(self) -> Any:
        """Return injected test client or lazily instantiate API-key-only Gemini Developer client."""
        if self._injected_client is not None:
            if getattr(self._injected_client, "vertexai", False):
                raise AgentConfigurationError(
                    "Vertex AI client configuration is prohibited; use Gemini Developer API key auth only."
                )
            return self._injected_client
        readiness = check_client_readiness(self.settings, tools=self.tool_declarations)
        if not readiness.ready:
            raise AgentConfigurationError("; ".join(readiness.errors))
        return create_gemini_client(self.settings)

    def run_turn(
        self,
        user_message: str,
        session: AgentSessionState | None = None,
        *,
        execution_mode: AgentExecutionMode | None = None,
        allow_move_others_authorized: bool = False,
        allow_workspace_replace_authorized: bool = False,
        preview_only: bool | None = None,
    ) -> AgentTurnResult:
        """Run one complete user turn through the Gemini Interactions API and approved tools."""
        turn_start = time.perf_counter()
        active_session = session if session is not None else self.create_session()
        effective_mode: AgentExecutionMode = (
            execution_mode if execution_mode is not None else self.execution_mode
        )
        try:
            current_timezone = self.tool_executor.scheduler_service.repository.get_active_schedule().timezone
        except Exception:
            current_timezone = self._timezone
        turn_system_instruction = (
            self.system_instruction
            if effective_mode == self.execution_mode and current_timezone == self._timezone
            else build_system_instruction(
                timezone=current_timezone,
                execution_mode=effective_mode,
            )
        )
        primary_model = self.settings.gemini_model
        fallback_model = self.settings.gemini_fallback_model.strip()
        trace = AgentExecutionTrace(
            model_name=primary_model,
            primary_model_name=primary_model,
            fallback_model_name=fallback_model or None,
            execution_mode=effective_mode,
            interaction_mode=(
                "stateless_replay" if active_session.interaction_mode == "stateless" else "stateful"
            ),
        )

        if not isinstance(user_message, str) or not user_message.strip():
            trace.clarification_requested = True
            trace.session_calls_used = active_session.api_calls_used
            trace.total_duration_ms = (time.perf_counter() - turn_start) * 1000.0
            return AgentTurnResult(
                status="clarification_needed",
                execution_mode=effective_mode,
                assistant_message=(
                    "Please enter your scheduling request or disruption details "
                    "(in English or Roman Urdu)."
                ),
                trace=trace,
            )

        try:
            active_client = self._resolve_client()
        except AgentConfigurationError as exc:
            msg = redact_sensitive_text(str(exc))
            trace.errors.append(msg)
            trace.final_error_category = "configuration"
            trace.session_calls_used = active_session.api_calls_used
            trace.interaction_mode = "error"
            trace.total_duration_ms = (time.perf_counter() - turn_start) * 1000.0
            return AgentTurnResult(
                status="error",
                execution_mode=effective_mode,
                assistant_message=msg,
                trace=trace,
            )

        effective_preview_only = (
            bool(preview_only)
            if preview_only is not None
            else _user_requested_preview_before_saving(user_message)
        )
        effective_bulk_delete = _user_requested_bulk_delete(user_message)

        self.tool_executor.start_new_turn(
            execution_mode=effective_mode,
            allow_move_others_authorized=allow_move_others_authorized,
            session=active_session,
            allow_workspace_replace_authorized=allow_workspace_replace_authorized,
            preview_only=effective_preview_only,
            bulk_delete_guard=effective_bulk_delete,
        )
        turn_history_start = len(active_session.history_steps)
        turn_start_interaction_id = active_session.last_interaction_id
        turn_start_interaction_model = active_session.last_interaction_model
        active_session.append_step(
            {"type": "user_input", "content": [{"type": "text", "text": user_message}]}
        )

        created_proposal: ScheduleProposal | None = None
        committed_proposals: list[ScheduleProposal] = []
        requires_human_approval = False
        unrecovered_mutation_failure = False
        pending_function_results: list[dict[str, Any]] | None = None
        # Python-tracked workflow postcondition: a workspace created in this turn is not
        # a timetable until generation has at least been attempted.
        awaiting_generation = False
        follow_up_input: str | None = None

        def _abort_turn(
            *,
            status: str,
            message: str,
            mode: str,
            error_entry: str | None = None,
            error_category: str | None = None,
        ) -> AgentTurnResult:
            # Roll back incomplete turn steps so future turns never see dangling tool chains.
            if len(active_session.history_steps) > turn_history_start:
                del active_session.history_steps[turn_history_start:]
            if active_session.interaction_mode == "stateful":
                active_session.last_interaction_id = turn_start_interaction_id
                active_session.last_interaction_model = turn_start_interaction_model

            is_partial = bool(trace.committed_revisions)
            if awaiting_generation:
                trace.incomplete_workflow_steps.append("generate_full_timetable")
            final_msg = message
            if is_partial and "committed" not in final_msg.lower():
                rev_summary = ", ".join(str(r) for r in trace.committed_revisions)
                final_msg = (
                    f"{final_msg} Partial completion: earlier change(s) already committed at "
                    f"revision(s) [{rev_summary}]."
                )

            if error_entry:
                trace.errors.append(error_entry)
            trace.partial_completion = is_partial
            trace.final_error_category = error_category
            trace.succeeded_model_name = None
            trace.used_fallback_model = False
            trace.model_name = primary_model
            trace.session_calls_used = active_session.api_calls_used
            trace.interaction_mode = mode  # type: ignore[assignment]
            trace.total_duration_ms = (time.perf_counter() - turn_start) * 1000.0
            return AgentTurnResult(
                status=status,  # type: ignore[arg-type]
                execution_mode=effective_mode,
                assistant_message=final_msg,
                latest_proposal_id=created_proposal.proposal_id if created_proposal else None,
                proposal=created_proposal,
                committed_proposal_ids=list(trace.committed_proposal_ids),
                committed_revisions=list(trace.committed_revisions),
                requires_human_approval=requires_human_approval,
                partial_completion=is_partial,
                trace=trace,
            )

        def _record_retry_telemetry(
            attempts_made: int,
            retry_events: list[str],
            *,
            attempted_model: str,
        ) -> None:
            if attempts_made > 0:
                trace.api_request_count += attempts_made
                trace.interactions_request_count += attempts_made
                if attempted_model not in trace.attempted_models:
                    trace.attempted_models.append(attempted_model)
            trace.session_calls_used = active_session.api_calls_used
            if retry_events:
                trace.retry_count += len(retry_events)
                trace.retry_events.extend(retry_events)
                trace.recovery_events.extend(retry_events)

        def _rate_limited_abort(message: str) -> AgentTurnResult:
            full_msg = message
            if created_proposal is not None:
                full_msg += f" Pending proposal '{created_proposal.proposal_id}' is ready for review."
            return _abort_turn(
                status="rate_limited",
                message=full_msg,
                mode="blocked_rate_limit",
                error_entry=full_msg,
                error_category="rate_limit",
            )

        def _format_capacity_error(
            classified_err: GeminiClassifiedError,
            attempts_made: int,
        ) -> str:
            if classified_err.category == "service_unavailable" and attempts_made > 1:
                return (
                    "Gemini API is temporarily experiencing high demand "
                    f"(HTTP 503 service unavailable) after {attempts_made} attempts. "
                    "Please wait briefly and try again."
                )
            if classified_err.category == "rate_limit" and attempts_made > 1:
                return (
                    f"Gemini API rate limit was reached (HTTP 429) after {attempts_made} attempts. "
                    "Please wait briefly before retrying."
                )
            return redact_sensitive_text(classified_err.user_message)

        def _build_request_kwargs(
            target_model: str,
            *,
            force_stateless: bool,
        ) -> tuple[dict[str, Any], bool, bool]:
            base_kwargs: dict[str, Any] = {
                "model": target_model,
                "system_instruction": turn_system_instruction,
                "tools": self.tool_declarations,
                "timeout": self.request_timeout_seconds,
            }
            if force_stateless or active_session.interaction_mode != "stateful":
                return (
                    {
                        **base_kwargs,
                        "input": [dict(step) for step in active_session.history_steps],
                        "store": False,
                    },
                    False,
                    False,
                )

            if active_session.last_interaction_id is not None:
                if active_session.last_interaction_model in (None, target_model):
                    payload = (
                        pending_function_results
                        if pending_function_results is not None
                        else (follow_up_input or user_message)
                    )
                    return (
                        {
                            **base_kwargs,
                            "input": payload,
                            "previous_interaction_id": active_session.last_interaction_id,
                        },
                        True,
                        True,
                    )
                # Switching models in-session: replay local history rather than passing another model's ID.
                return (
                    {
                        **base_kwargs,
                        "input": [dict(step) for step in active_session.history_steps],
                    },
                    False,
                    True,
                )

            payload = (
                pending_function_results
                if pending_function_results is not None
                else (follow_up_input or user_message)
            )
            return ({**base_kwargs, "input": payload}, False, True)

        def _invoke_with_resilience(
            target_model: str,
            *,
            force_stateless: bool,
        ) -> tuple[Any, str, bool] | AgentTurnResult:
            if not active_session.can_make_request():
                if force_stateless:
                    return _rate_limited_abort(
                        f"Session reached the {active_session.max_api_calls}-request limit "
                        "before completing stateless recovery."
                    )
                return _rate_limited_abort(
                    f"Session reached the maximum limit of {active_session.max_api_calls} "
                    "Gemini API requests. Start a new session or continue using the structured forms."
                )

            req_kwargs, used_prev_id, store_resp = _build_request_kwargs(
                target_model,
                force_stateless=force_stateless,
            )
            try:
                outcome = execute_with_retry(
                    lambda kwargs=req_kwargs: active_client.interactions.create(**kwargs),
                    session=active_session,
                    retry_policy=self.retry_policy,
                    sleep_fn=self._sleep_fn,
                    rng_fn=self._rng_fn,
                    model_name=target_model,
                )
                _record_retry_telemetry(
                    outcome.attempts_made,
                    outcome.retry_events,
                    attempted_model=target_model,
                )
                return (outcome.result, target_model, store_resp)
            except GeminiRetryableCallError as retry_err:
                _record_retry_telemetry(
                    retry_err.attempts_made,
                    retry_err.retry_events,
                    attempted_model=target_model,
                )
                exc = retry_err.original_error
                if isinstance(exc, AgentRateLimitExceededError):
                    rate_msg = redact_sensitive_text(str(exc))
                    if retry_err.retry_events:
                        suffix = " during stateless recovery." if force_stateless else "."
                        rate_msg = (
                            f"Session reached the maximum limit of {active_session.max_api_calls} "
                            f"Gemini API requests after {len(retry_err.retry_events)} retry attempt(s)"
                            f"{suffix}"
                        )
                    return _rate_limited_abort(rate_msg)

                classified = classify_gemini_error(
                    exc,
                    used_previous_interaction_id=used_prev_id,
                )
                if classified.category == "expired_interaction" and not force_stateless:
                    active_session.switch_to_stateless()
                    trace.used_stateless_fallback = True
                    trace.interaction_mode = "stateless_replay"
                    trace.recovery_events.append(
                        "Detected expired/missing previous_interaction_id; replaying full local "
                        "history in stateless store=False mode without re-executing tools."
                    )
                    return _invoke_with_resilience(target_model, force_stateless=True)

                can_try_fallback = (
                    classified.category in ("service_unavailable", "rate_limit", "quota_exhausted")
                    and bool(fallback_model)
                    and target_model != fallback_model
                )
                if not can_try_fallback:
                    err_msg = _format_capacity_error(classified, retry_err.attempts_made)
                    if force_stateless:
                        err_msg = f"Stateless recovery after expired interaction failed: {err_msg}"
                    return _abort_turn(
                        status="error",
                        message=err_msg,
                        mode="error",
                        error_entry=err_msg,
                        error_category=classified.category,
                    )

                trace.recovery_events.append(
                    f"Primary model '{target_model}' failed with {classified.category} after "
                    f"{retry_err.attempts_made} attempt(s); retrying once with fallback model "
                    f"'{fallback_model}'."
                )
                if not active_session.can_make_request():
                    return _rate_limited_abort(
                        f"Session reached the {active_session.max_api_calls}-request limit "
                        f"before retrying with fallback model '{fallback_model}'."
                    )

                fb_kwargs, fb_used_prev_id, fb_store = _build_request_kwargs(
                    fallback_model,
                    force_stateless=force_stateless,
                )
                try:
                    fb_outcome = execute_with_retry(
                        lambda kwargs=fb_kwargs: active_client.interactions.create(**kwargs),
                        session=active_session,
                        retry_policy=GeminiRetryPolicy(max_attempts=1),
                        sleep_fn=self._sleep_fn,
                        rng_fn=self._rng_fn,
                        model_name=fallback_model,
                    )
                    _record_retry_telemetry(
                        fb_outcome.attempts_made,
                        fb_outcome.retry_events,
                        attempted_model=fallback_model,
                    )
                    trace.recovery_events.append(f"Fallback model '{fallback_model}' succeeded.")
                    return (fb_outcome.result, fallback_model, fb_store)
                except GeminiRetryableCallError as fb_err:
                    _record_retry_telemetry(
                        fb_err.attempts_made,
                        fb_err.retry_events,
                        attempted_model=fallback_model,
                    )
                    fb_exc = fb_err.original_error
                    if isinstance(fb_exc, AgentRateLimitExceededError):
                        return _rate_limited_abort(
                            f"Session reached the {active_session.max_api_calls}-request limit "
                            f"while retrying with fallback model '{fallback_model}'."
                        )
                    fb_cls = classify_gemini_error(
                        fb_exc,
                        used_previous_interaction_id=fb_used_prev_id,
                    )
                    trace.recovery_events.append(
                        f"Fallback model '{fallback_model}' failed with {fb_cls.category}."
                    )
                    fb_msg = _format_capacity_error(fb_cls, fb_err.attempts_made)
                    combined = (
                        f"Primary model '{target_model}' failed ({classified.category}) after "
                        f"{retry_err.attempts_made} attempt(s); fallback model '{fallback_model}' "
                        f"was attempted ({fb_err.attempts_made} request(s)) and also failed "
                        f"({fb_cls.category}): {fb_msg}"
                    )
                    if force_stateless:
                        combined = f"Stateless recovery after expired interaction failed: {combined}"
                    return _abort_turn(
                        status="error",
                        message=combined,
                        mode="error",
                        error_entry=combined,
                        error_category=fb_cls.category,
                    )

        current_turn_model = primary_model
        while True:
            if trace.model_round_count >= self.max_model_rounds_per_turn:
                round_msg = (
                    f"Stopped after reaching the maximum limit of {self.max_model_rounds_per_turn} "
                    "model reasoning rounds in a single turn."
                )
                return _abort_turn(
                    status="error",
                    message=round_msg,
                    mode="error",
                    error_entry=round_msg,
                    error_category="model_round_limit",
                )

            trace.model_round_count += 1
            step_result = _invoke_with_resilience(
                current_turn_model,
                force_stateless=False,
            )
            if isinstance(step_result, AgentTurnResult):
                return step_result

            interaction, succeeded_model, store_response = step_result
            current_turn_model = succeeded_model
            trace.succeeded_model_name = succeeded_model
            trace.model_name = succeeded_model
            if succeeded_model != primary_model:
                trace.used_fallback_model = True
                trace.fallback_model_name = succeeded_model

            # Validate interaction response shape.
            raw_steps = getattr(interaction, "steps", None)
            if interaction is None or (
                raw_steps is not None and not isinstance(raw_steps, (list, tuple))
            ) or (
                raw_steps is None and not isinstance(getattr(interaction, "output_text", None), str)
            ):
                malformed_msg = "Received malformed response from Gemini Interactions API."
                return _abort_turn(
                    status="error",
                    message=malformed_msg,
                    mode="error",
                    error_entry=malformed_msg,
                    error_category="malformed_response",
                )

            if getattr(interaction, "status", None) == "failed":
                api_errs = getattr(interaction, "errors", None) or []
                err_detail = "; ".join(
                    str(getattr(e, "message", e)) for e in api_errs
                ) or "Interaction reported status='failed'."
                safe_detail = redact_sensitive_text(err_detail)
                return _abort_turn(
                    status="error",
                    message=f"Gemini interaction failed: {safe_detail}",
                    mode="error",
                    error_entry=safe_detail,
                    error_category="api_error",
                )

            if active_session.interaction_mode == "stateful" and store_response:
                interaction_id = getattr(interaction, "id", None)
                if interaction_id:
                    active_session.last_interaction_id = str(interaction_id)
                    active_session.last_interaction_model = succeeded_model

            if raw_steps:
                active_session.append_steps([_serialize_sdk_step(step) for step in raw_steps])

            function_calls = _extract_function_calls(interaction)
            if not function_calls:
                final_text = _extract_output_text(interaction)
                if not final_text:
                    malformed_msg = "Gemini returned an empty response with no text or tool calls."
                    return _abort_turn(
                        status="error",
                        message=malformed_msg,
                        mode="error",
                        error_entry=malformed_msg,
                        error_category="malformed_response",
                    )

                if (
                    awaiting_generation
                    and trace.completion_check_count < MAX_COMPLETION_CHECKS
                    and trace.model_round_count < self.max_model_rounds_per_turn
                    and active_session.can_make_request()
                ):
                    trace.completion_check_count += 1
                    trace.recovery_events.append(
                        "Workflow completion check: the workspace was created but timetable "
                        "generation had not been attempted; asked the model to continue."
                    )
                    follow_up_input = _GENERATION_PENDING_FOLLOW_UP
                    pending_function_results = None
                    active_session.append_step(
                        {
                            "type": "user_input",
                            "content": [{"type": "text", "text": follow_up_input}],
                        }
                    )
                    continue

                if awaiting_generation:
                    trace.incomplete_workflow_steps.append("generate_full_timetable")
                    final_text = (
                        f"{final_text}\n\nZeroClash status check: the institution workspace "
                        "was created, but NO timetable has been generated yet."
                    )

                if effective_bulk_delete and effective_mode == "autonomous" and not trace.committed_revisions:
                    requires_human_approval = True

                is_clarification = (
                    created_proposal is None
                    and not trace.committed_revisions
                    and "?" in final_text
                )
                is_partial = awaiting_generation or (
                    bool(trace.committed_revisions) and unrecovered_mutation_failure
                )
                trace.clarification_requested = is_clarification
                trace.partial_completion = is_partial
                trace.mutation_count = self.tool_executor.mutation_count_in_turn
                trace.session_calls_used = active_session.api_calls_used
                trace.final_error_category = None
                trace.total_duration_ms = (time.perf_counter() - turn_start) * 1000.0
                return AgentTurnResult(
                    status="clarification_needed" if is_clarification else "completed",
                    execution_mode=effective_mode,
                    assistant_message=final_text,
                    latest_proposal_id=(
                        created_proposal.proposal_id if created_proposal else None
                    ),
                    proposal=created_proposal,
                    committed_proposal_ids=list(trace.committed_proposal_ids),
                    committed_revisions=list(trace.committed_revisions),
                    requires_human_approval=requires_human_approval,
                    partial_completion=is_partial,
                    trace=trace,
                )

            # Execute requested tool calls sequentially under explicit limits and validation.
            pending_function_results = []
            for call_id, tool_name, raw_args in function_calls:
                if trace.tool_call_count >= self.max_tool_calls_per_turn:
                    exhausted_msg = (
                        f"Stopped after reaching the maximum limit of {self.max_tool_calls_per_turn} "
                        "tool calls in a single turn to prevent infinite loops."
                    )
                    return _abort_turn(
                        status="error",
                        message=exhausted_msg,
                        mode="error",
                        error_entry=exhausted_msg,
                        error_category="tool_loop_limit",
                    )

                if not call_id or not tool_name:
                    malformed_call_msg = "Malformed function_call step missing id or name."
                    return _abort_turn(
                        status="error",
                        message=malformed_call_msg,
                        mode="error",
                        error_entry=malformed_call_msg,
                        error_category="malformed_response",
                    )

                trace.tools_requested.append(tool_name)
                if tool_name not in trace.tool_names:
                    trace.tool_names.append(tool_name)

                outcome = self.tool_executor.execute_tool(
                    tool_name, raw_args, call_id=call_id
                )
                trace.tool_call_count += 1
                trace.mutation_count = self.tool_executor.mutation_count_in_turn
                if outcome.record.idempotent_replay:
                    trace.idempotent_replay_count += 1
                trace.tool_calls.append(outcome.record)
                if not outcome.record.idempotent_replay:
                    trace.teacher_changes.extend(outcome.record.teacher_changes)

                if outcome.record.solver_status is not None:
                    trace.solver_statuses.append(outcome.record.solver_status)
                if outcome.record.validation_passed is not None:
                    trace.validation_outcomes.append(outcome.record.validation_passed)
                if (
                    outcome.record.proposal_id is not None
                    and outcome.record.proposal_id not in trace.proposal_ids
                ):
                    trace.proposal_ids.append(outcome.record.proposal_id)

                if tool_name == "generate_full_timetable":
                    awaiting_generation = False
                if (
                    tool_name == "create_institution_workspace"
                    and outcome.record.committed
                ):
                    # A workspace commit has a revision but no proposal.
                    awaiting_generation = True
                    unrecovered_mutation_failure = False
                    trace.auto_committed = True
                    if outcome.record.committed_revision is not None:
                        trace.committed_revisions.append(outcome.record.committed_revision)

                if outcome.record.committed and outcome.record.proposal_id is not None:
                    unrecovered_mutation_failure = False
                    trace.auto_committed = True
                    if outcome.record.proposal_id not in trace.committed_proposal_ids:
                        trace.committed_proposal_ids.append(outcome.record.proposal_id)
                    if (
                        outcome.record.committed_revision is not None
                        and outcome.record.committed_revision not in trace.committed_revisions
                    ):
                        trace.committed_revisions.append(outcome.record.committed_revision)
                elif (
                    outcome.record.proposal_status == "PENDING"
                    and outcome.record.proposal_id is not None
                    and outcome.record.proposal_id not in trace.pending_proposal_ids
                ):
                    trace.pending_proposal_ids.append(outcome.record.proposal_id)

                if outcome.record.requires_human_approval:
                    requires_human_approval = True

                commit_err = outcome.payload.get("commit_error")
                if commit_err and commit_err not in trace.commit_errors:
                    trace.commit_errors.append(str(commit_err))

                if not outcome.record.succeeded:
                    if outcome.record.error:
                        trace.errors.append(outcome.record.error)
                    if tool_name not in ("get_schedule_overview", "get_institution_profile"):
                        unrecovered_mutation_failure = True

                if outcome.committed_proposal is not None:
                    committed_proposals.append(outcome.committed_proposal)
                if outcome.created_proposal is not None:
                    created_proposal = outcome.created_proposal

                fn_result_step: dict[str, Any] = {
                    "type": "function_result",
                    "call_id": call_id,
                    "name": tool_name,
                    "result": json.dumps(outcome.payload),
                }
                if not outcome.payload.get("ok", True):
                    fn_result_step["is_error"] = True

                pending_function_results.append(fn_result_step)
                active_session.append_step(fn_result_step)


GeminiSchedulerAgent = ZeroClashAgentRuntime
