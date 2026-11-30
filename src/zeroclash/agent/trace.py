"""Structured execution traces and agent turn result models (free of secrets/thought payloads)."""

from typing import Any, Literal

from pydantic import BaseModel, Field

from zeroclash.config import AgentExecutionMode
from zeroclash.domain.models import ScheduleProposal

_REDACT_KEY_MARKERS = ("api_key", "secret", "password", "token", "signature", "credential")


def sanitize_for_trace(value: Any) -> Any:
    """Convert nested values to JSON-safe structures while redacting secret-like keys."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, dict):
        sanitized: dict[str, Any] = {}
        for k, v in value.items():
            key_str = str(k)
            if any(marker in key_str.lower() for marker in _REDACT_KEY_MARKERS):
                sanitized[key_str] = "[REDACTED]"
            else:
                sanitized[key_str] = sanitize_for_trace(v)
        return sanitized
    if isinstance(value, (list, tuple)):
        return [sanitize_for_trace(item) for item in value]
    if hasattr(value, "model_dump"):
        return sanitize_for_trace(value.model_dump(mode="json"))
    return str(value)


class ToolExecutionRecord(BaseModel):
    """Safe structured audit record for one local tool invocation during an agent turn."""

    call_id: str
    tool_name: str
    arguments_summary: dict[str, Any] = Field(default_factory=dict)
    succeeded: bool
    duration_ms: float = 0.0
    result_summary: dict[str, Any] = Field(default_factory=dict)
    proposal_id: str | None = None
    proposal_status: str | None = None
    committed: bool = False
    committed_revision: int | None = None
    requires_human_approval: bool = False
    idempotent_replay: bool = False
    solver_status: str | None = None
    validation_passed: bool | None = None
    teacher_changes: list[dict[str, Any]] = Field(default_factory=list)
    error: str | None = None


class AgentExecutionTrace(BaseModel):
    """Safe user-inspectable telemetry describing one complete agent turn."""

    model_name: str
    primary_model_name: str | None = None
    fallback_model_name: str | None = None
    attempted_models: list[str] = Field(default_factory=list)
    succeeded_model_name: str | None = None
    used_fallback_model: bool = False
    execution_mode: AgentExecutionMode = "autonomous"
    interaction_mode: Literal["stateful", "stateless_replay", "blocked_rate_limit", "error"] = (
        "stateful"
    )
    api_request_count: int = 0
    interactions_request_count: int = 0
    metadata_request_count: int = 0
    session_calls_used: int | None = None
    total_duration_ms: float = 0.0
    model_round_count: int = 0
    tool_call_count: int = 0
    mutation_count: int = 0
    idempotent_replay_count: int = 0
    tools_requested: list[str] = Field(default_factory=list)
    tool_names: list[str] = Field(default_factory=list)
    tool_calls: list[ToolExecutionRecord] = Field(default_factory=list)
    validation_outcomes: list[bool] = Field(default_factory=list)
    solver_statuses: list[str] = Field(default_factory=list)
    proposal_ids: list[str] = Field(default_factory=list)
    auto_committed: bool = False
    committed_proposal_ids: list[str] = Field(default_factory=list)
    committed_revisions: list[int] = Field(default_factory=list)
    pending_proposal_ids: list[str] = Field(default_factory=list)
    commit_errors: list[str] = Field(default_factory=list)
    partial_completion: bool = False
    final_error_category: str | None = None
    errors: list[str] = Field(default_factory=list)
    retry_count: int = 0
    retry_events: list[str] = Field(default_factory=list)
    recovery_events: list[str] = Field(default_factory=list)
    used_stateless_fallback: bool = False
    clarification_requested: bool = False
    completion_check_count: int = 0
    incomplete_workflow_steps: list[str] = Field(default_factory=list)
    teacher_changes: list[dict[str, Any]] = Field(default_factory=list)


class AgentTurnResult(BaseModel):
    """Structured outcome of running one user message through the scheduling agent."""

    assistant_message: str
    execution_mode: AgentExecutionMode = "autonomous"
    latest_proposal_id: str | None = None
    proposal: ScheduleProposal | None = None
    committed_proposal_ids: list[str] = Field(default_factory=list)
    committed_revisions: list[int] = Field(default_factory=list)
    requires_human_approval: bool = False
    partial_completion: bool = False
    status: Literal["completed", "clarification_needed", "rate_limited", "error"] = "completed"
    trace: AgentExecutionTrace
