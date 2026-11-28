"""Per-session interaction history, idempotency cache, and rate-limit state (independent of Streamlit)."""

import copy
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field

from zeroclash.domain.exceptions import ZeroClashError


class AgentRateLimitExceededError(ZeroClashError):
    """Raised before issuing a Gemini request when a session reaches its request cap."""

    def __init__(self, session_id: str, limit: int) -> None:
        self.session_id = session_id
        self.limit = limit
        super().__init__(
            f"Session '{session_id}' reached the maximum limit of {limit} Gemini API requests."
        )


class AgentSessionState(BaseModel):
    """Serializable per-session state supporting multi-turn continuity, idempotency, and rate limiting."""

    session_id: str = Field(default_factory=lambda: f"sess_{uuid4().hex[:12]}")
    api_calls_used: int = Field(default=0, ge=0)
    max_api_calls: int = Field(default=25, ge=1)
    interaction_mode: Literal["stateful", "stateless"] = "stateful"
    last_interaction_id: str | None = None
    last_interaction_model: str | None = None
    history_steps: list[dict[str, Any]] = Field(default_factory=list)
    executed_tool_calls: dict[str, dict[str, Any]] = Field(default_factory=dict)

    @property
    def remaining_calls(self) -> int:
        """Return remaining Gemini API calls permitted in this session."""
        return max(0, self.max_api_calls - self.api_calls_used)

    def can_make_request(self) -> bool:
        """Return True if at least one Gemini API request remains in budget."""
        return self.api_calls_used < self.max_api_calls

    def consume_api_call(self) -> int:
        """Reserve one Gemini API call before dispatch or raise AgentRateLimitExceededError."""
        if not self.can_make_request():
            raise AgentRateLimitExceededError(self.session_id, self.max_api_calls)
        self.api_calls_used += 1
        return self.api_calls_used

    def append_step(self, step: dict[str, Any]) -> None:
        """Append one serialized Interactions API step to local conversation history."""
        self.history_steps.append(dict(step))

    def append_steps(self, steps: list[dict[str, Any]]) -> None:
        """Append serialized Interactions API steps in exact chronological order."""
        for step in steps:
            self.append_step(step)

    def get_executed_tool_result(self, call_id: str) -> dict[str, Any] | None:
        """Return cached execution payload for an already-processed function call_id, if any."""
        cached = self.executed_tool_calls.get(call_id)
        return copy.deepcopy(cached) if cached is not None else None

    def record_executed_tool_result(self, call_id: str, payload: dict[str, Any]) -> None:
        """Persist a function call's outcome by call_id to prevent duplicate execution on replay."""
        if call_id:
            self.executed_tool_calls[call_id] = copy.deepcopy(payload)

    def switch_to_stateless(self) -> None:
        """Transition session permanently to stateless full-history replay mode."""
        self.interaction_mode = "stateless"
        self.last_interaction_id = None
        self.last_interaction_model = None
