"""Google Gemini Developer API client factory, readiness checks, and error classification."""

from collections.abc import Callable
from dataclasses import dataclass
import importlib.metadata
import random
import re
import time
from typing import Any, Literal

from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from google.genai._gaos.types.interactions import Function as InteractionFunction
from google.genai._interactions.core import error as ix_errors
from pydantic import BaseModel, Field, field_validator

from zeroclash.agent.session import AgentRateLimitExceededError, AgentSessionState
from zeroclash.agent.tools import (
    APPROVED_TOOL_NAMES,
    FORBIDDEN_MUTATION_TOOL_NAMES,
    build_tool_declarations,
    validate_tool_parameter_schema,
)
from zeroclash.config import Settings
from zeroclash.domain.exceptions import ZeroClashError

MIN_GOOGLE_GENAI_VERSION = (2, 3, 0)


class AgentConfigurationError(ZeroClashError):
    """Raised when Gemini API credentials or model settings are missing or invalid."""


ErrorCategory = Literal[
    "expired_interaction",
    "service_unavailable",
    "auth_error",
    "rate_limit",
    "quota_exhausted",
    "unsupported_model",
    "network_error",
    "malformed_response",
    "api_error",
]


class GeminiRetryPolicy(BaseModel):
    """Bounded backoff with random jitter for HTTP 503 and HTTP 429 rate-limit spikes."""

    max_attempts: int = Field(default=4, ge=1, le=4)
    backoff_delays_seconds: tuple[float, ...] = Field(default=(2.0, 5.0, 10.0))
    initial_delay_seconds: float = Field(default=2.0, ge=0.0)
    backoff_multiplier: float = Field(default=2.0, ge=1.0)
    max_delay_seconds: float = Field(default=15.0, ge=0.0)
    jitter_ratio: float = Field(default=0.25, ge=0.0, le=1.0)

    @field_validator("backoff_delays_seconds")
    @classmethod
    def _validate_backoff_delays(cls, delays: tuple[float, ...]) -> tuple[float, ...]:
        for value in delays:
            if value < 0.0:
                raise ValueError("Retry backoff delays must be non-negative.")
        return delays

    def compute_backoff_delay(
        self,
        attempt_number: int,
        *,
        rng_fn: Callable[[float, float], float] = random.uniform,
    ) -> float:
        """Compute bounded backoff delay (2s, 5s, 10s by default) plus bounded random jitter."""
        if attempt_number < 1 or self.max_delay_seconds <= 0.0:
            return 0.0
        use_exponential_override = (
            "backoff_delays_seconds" not in self.model_fields_set
            and bool({"initial_delay_seconds", "backoff_multiplier"} & self.model_fields_set)
        )
        if not use_exponential_override and self.backoff_delays_seconds:
            idx = min(attempt_number - 1, len(self.backoff_delays_seconds) - 1)
            raw_base = self.backoff_delays_seconds[idx]
        else:
            raw_base = self.initial_delay_seconds * (
                self.backoff_multiplier ** (attempt_number - 1)
            )
        base = min(self.max_delay_seconds, raw_base)
        headroom = max(0.0, self.max_delay_seconds - base)
        max_jitter = min(headroom, base * self.jitter_ratio)
        jitter = max(0.0, float(rng_fn(0.0, max_jitter))) if max_jitter > 0.0 else 0.0
        return min(self.max_delay_seconds, base + jitter)


@dataclass(frozen=True)
class RetryCallOutcome:
    """Result returned when an API call completes cleanly via `execute_with_503_retry`."""

    result: Any
    attempts_made: int
    retry_events: list[str]


class GeminiRetryableCallError(Exception):
    """Carries failure, session attempts consumed, and retry events from `execute_with_503_retry`."""

    def __init__(
        self,
        original_error: BaseException,
        *,
        attempts_made: int,
        retry_events: list[str],
    ) -> None:
        self.original_error = original_error
        self.attempts_made = attempts_made
        self.retry_events = list(retry_events)
        super().__init__(str(original_error))


@dataclass(frozen=True)
class GeminiClassifiedError:
    """Normalized classification of a Gemini API / transport failure without secret leaks."""

    category: ErrorCategory
    user_message: str
    technical_detail: str
    status_code: int | None = None


class ReadinessReport(BaseModel):
    """Zero-cost local validation of Gemini SDK, credentials, model config, and tools."""

    ready: bool
    sdk_version: str
    sdk_compatible: bool
    has_api_key: bool
    model_name: str
    model_configured: bool
    client_methods_available: bool
    tools_valid: bool
    uses_vertex_ai: bool = False
    errors: list[str] = Field(default_factory=list)


class SmokeTestResult(BaseModel):
    """Result of an explicitly triggered live Gemini Interactions connectivity smoke test."""

    ok: bool
    model_name: str
    primary_model_name: str | None = None
    fallback_model_name: str | None = None
    attempted_models: list[str] = Field(default_factory=list)
    succeeded_model_name: str | None = None
    used_fallback_model: bool = False
    interaction_id: str | None = None
    response_preview: str = ""
    api_calls_used: int = 0
    session_calls_used: int | None = None
    attempts_made: int = 0
    interactions_request_count: int = 0
    metadata_request_count: int = 0
    retry_count: int = 0
    retry_events: list[str] = Field(default_factory=list)
    recovery_events: list[str] = Field(default_factory=list)
    error_category: str | None = None
    final_error_category: str | None = None
    error: str | None = None


def redact_sensitive_text(text: str) -> str:
    """Scrub potential API key substrings or query parameters from diagnostic text."""
    redacted = re.sub(r"([?&]key=)[^&\s'\"]+", r"\1[REDACTED]", text)
    redacted = re.sub(r"AIza[0-9A-Za-z_-]{10,}", "[REDACTED_KEY]", redacted)
    return redacted


def parse_sdk_version(version_str: str) -> tuple[int, int, int]:
    """Parse leading major.minor.patch integers from a PEP 440 version string."""
    match = re.match(r"^\s*(\d+)\.(\d+)(?:\.(\d+))?", version_str)
    if match is None:
        return (0, 0, 0)
    return (
        int(match.group(1)),
        int(match.group(2)),
        int(match.group(3) or 0),
    )


def get_installed_sdk_version() -> str:
    """Return installed google-genai distribution version string."""
    try:
        return importlib.metadata.version("google-genai")
    except importlib.metadata.PackageNotFoundError:
        return "0.0.0"


def create_gemini_client(
    settings: Settings,
    *,
    client_factory: Any = genai.Client,
) -> Any:
    """Instantiate a Gemini Developer API client (API-key auth only; never Vertex AI)."""
    if not settings.has_gemini_key:
        raise AgentConfigurationError(
            "GEMINI_API_KEY is not configured. Set GEMINI_API_KEY in `.env` or environment variables."
        )

    # Configure SDK HTTP transport to single-attempt mode so ZeroClash controls 503 retries once
    # and every actual HTTP attempt counts accurately against MAX_GEMINI_CALLS_PER_SESSION.
    if client_factory is genai.Client:
        client = client_factory(
            api_key=settings.gemini_api_key,
            http_options=genai_types.HttpOptions(
                retry_options=genai_types.HttpRetryOptions(attempts=1)
            ),
        )
    else:
        client = client_factory(api_key=settings.gemini_api_key)
    if getattr(client, "vertexai", False):
        raise AgentConfigurationError(
            "Vertex AI client configuration is prohibited; use Gemini Developer API key auth only."
        )
    return client


def _validate_tool_declarations(tools: list[dict[str, Any]]) -> list[str]:
    """Validate approved allowlist tool declarations and ensure no commit/approval tools exist."""
    errors: list[str] = []
    declared_names: list[str] = []
    for tool in tools:
        name = tool.get("name") if isinstance(tool, dict) else None
        if name:
            declared_names.append(str(name))
        try:
            InteractionFunction.model_validate(tool)
        except Exception as exc:
            errors.append(f"Tool schema '{name or 'unknown'}' failed SDK validation: {exc}")
        if isinstance(tool, dict):
            schema_errors = validate_tool_parameter_schema(
                tool.get("parameters"),
                path=f"tool '{name or 'unknown'}' parameters",
            )
            errors.extend(schema_errors)

    if set(declared_names) & FORBIDDEN_MUTATION_TOOL_NAMES:
        forbidden = sorted(set(declared_names) & FORBIDDEN_MUTATION_TOOL_NAMES)
        errors.append(f"Forbidden approval/commit tools declared: {forbidden}.")

    if tuple(declared_names) != APPROVED_TOOL_NAMES:
        errors.append(
            f"Declared tools {declared_names} do not match expected {list(APPROVED_TOOL_NAMES)}."
        )
    return errors


def check_client_readiness(
    settings: Settings,
    tools: list[dict[str, Any]] | None = None,
    *,
    client_factory: Any = genai.Client,
    sdk_version_override: str | None = None,
) -> ReadinessReport:
    """Check SDK compatibility, API key presence, model config, methods, and tool schemas without API calls."""
    errors: list[str] = []
    sdk_ver = sdk_version_override or get_installed_sdk_version()
    sdk_compatible = parse_sdk_version(sdk_ver) >= MIN_GOOGLE_GENAI_VERSION
    if not sdk_compatible:
        errors.append(
            f"Installed google-genai version '{sdk_ver}' is older than required '>=2.3.0' "
            "for full Interactions API support."
        )

    has_key = settings.has_gemini_key
    if not has_key:
        errors.append("GEMINI_API_KEY is missing.")

    model_name = settings.gemini_model.strip()
    model_configured = bool(model_name)
    if not model_configured:
        errors.append("GEMINI_MODEL is empty.")

    tool_list = tools if tools is not None else build_tool_declarations()
    tool_errors = _validate_tool_declarations(tool_list)
    errors.extend(tool_errors)
    tools_valid = len(tool_errors) == 0

    client_methods_available = False
    uses_vertex_ai = False
    if has_key and sdk_compatible:
        try:
            client = create_gemini_client(settings, client_factory=client_factory)
            uses_vertex_ai = bool(getattr(client, "vertexai", False))
            interactions_api = getattr(client, "interactions", None)
            models_api = getattr(client, "models", None)
            client_methods_available = callable(
                getattr(interactions_api, "create", None)
            ) and callable(getattr(models_api, "get", None))
            if not client_methods_available:
                errors.append(
                    "Gemini client does not expose required `interactions.create` and `models.get` methods."
                )
        except Exception as exc:
            errors.append(redact_sensitive_text(str(exc)))
    elif not has_key and sdk_compatible:
        # Verify Interactions SDK surface statically without network requests.
        client_methods_available = hasattr(genai.Client, "interactions") and hasattr(
            genai.Client, "models"
        )

    ready = (
        sdk_compatible
        and has_key
        and model_configured
        and client_methods_available
        and tools_valid
        and not uses_vertex_ai
    )
    return ReadinessReport(
        ready=ready,
        sdk_version=sdk_ver,
        sdk_compatible=sdk_compatible,
        has_api_key=has_key,
        model_name=model_name,
        model_configured=model_configured,
        client_methods_available=client_methods_available,
        tools_valid=tools_valid,
        uses_vertex_ai=uses_vertex_ai,
        errors=errors,
    )


def _extract_status_code(exc: BaseException) -> int | None:
    """Extract numeric HTTP status code across google-genai and test exception types."""
    for attr in ("status_code", "code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int):
            return val
    resp = getattr(exc, "response", None)
    if resp is not None:
        resp_code = getattr(resp, "status_code", None)
        if isinstance(resp_code, int):
            return resp_code
    return None


def is_service_unavailable_503(exc: BaseException) -> bool:
    """Return True strictly for temporary HTTP 503 / UNAVAILABLE capacity errors."""
    status_code = _extract_status_code(exc)
    if status_code == 503:
        return True
    if status_code is not None:
        return False

    status_attr = str(getattr(exc, "status", "") or "").strip().lower()
    if status_attr in ("unavailable", "service_unavailable"):
        return True

    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        body_status = str(body.get("status") or "").strip().lower()
        body_err = body.get("error")
        if body_status in ("unavailable", "service_unavailable"):
            return True
        if isinstance(body_err, dict):
            nested_code = body_err.get("code")
            nested_status = str(body_err.get("status") or "").strip().lower()
            if nested_code == 503 or nested_status in ("unavailable", "service_unavailable"):
                return True

    lower = redact_sensitive_text(str(exc) or "").lower()
    if "service_unavailable" in lower or "experiencing high demand" in lower:
        return True
    return False


def is_rate_limit_429(exc: BaseException) -> bool:
    """Return True strictly for transient HTTP 429 rate-limit spikes (excluding quota exhaustion)."""
    return classify_gemini_error(exc, used_previous_interaction_id=False).category == "rate_limit"


def is_retryable_capacity_error(exc: BaseException) -> bool:
    """Return True for temporary HTTP 503 service_unavailable or HTTP 429 rate-limit spikes."""
    return is_service_unavailable_503(exc) or is_rate_limit_429(exc)


def execute_with_retry(
    fn: Callable[[], Any],
    *,
    session: AgentSessionState | None = None,
    retry_policy: GeminiRetryPolicy | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    rng_fn: Callable[[float, float], float] = random.uniform,
    model_name: str | None = None,
) -> RetryCallOutcome:
    """Execute one Gemini API call with bounded jittered retries on HTTP 503 and 429 spikes."""
    policy = retry_policy or GeminiRetryPolicy()
    attempts_made = 0
    retry_events: list[str] = []

    for attempt in range(1, policy.max_attempts + 1):
        if session is not None:
            if not session.can_make_request():
                raise GeminiRetryableCallError(
                    AgentRateLimitExceededError(session.session_id, session.max_api_calls),
                    attempts_made=attempts_made,
                    retry_events=retry_events,
                )
            session.consume_api_call()

        attempts_made += 1
        try:
            result = fn()
            return RetryCallOutcome(
                result=result,
                attempts_made=attempts_made,
                retry_events=retry_events,
            )
        except Exception as exc:
            if not is_retryable_capacity_error(exc) or attempt >= policy.max_attempts:
                raise GeminiRetryableCallError(
                    exc,
                    attempts_made=attempts_made,
                    retry_events=retry_events,
                ) from exc

            err_cls = classify_gemini_error(exc, used_previous_interaction_id=False)
            if err_cls.category == "service_unavailable":
                label = "HTTP 503 service_unavailable"
                fallback_detail = "HTTP 503 service_unavailable"
            else:
                label = "HTTP 429 rate_limit"
                fallback_detail = "HTTP 429 rate_limit"

            safe_detail = redact_sensitive_text(str(exc) or fallback_detail)
            delay = policy.compute_backoff_delay(attempt, rng_fn=rng_fn)
            model_note = f" on model '{model_name}'" if model_name else ""
            retry_events.append(
                f"{label}{model_note} on attempt {attempt}/{policy.max_attempts} "
                f"({safe_detail}); retrying after {delay:.2f}s backoff."
            )

            # Avoid sleeping if the session budget is already exhausted after this attempt.
            if session is not None and not session.can_make_request():
                raise GeminiRetryableCallError(
                    AgentRateLimitExceededError(session.session_id, session.max_api_calls),
                    attempts_made=attempts_made,
                    retry_events=retry_events,
                ) from exc

            if delay > 0.0:
                sleep_fn(delay)

    raise AssertionError("Unreachable retry loop exit.")


execute_with_503_retry = execute_with_retry


def classify_gemini_error(
    exc: BaseException,
    *,
    used_previous_interaction_id: bool = False,
) -> GeminiClassifiedError:
    """Classify a Gemini API or transport exception safely and accurately."""
    status_code = _extract_status_code(exc)
    detail = redact_sensitive_text(str(exc) or type(exc).__name__)
    lower = detail.lower()
    exc_type_name = type(exc).__name__.lower()

    # 1. Network / timeout errors
    if (
        isinstance(exc, (ConnectionError, TimeoutError, ix_errors.APIConnectionError, ix_errors.APITimeoutError))
        or "timeout" in exc_type_name
        or "connect" in exc_type_name
        or "network" in lower
        or "timed out" in lower
        or "name resolution" in lower
    ):
        return GeminiClassifiedError(
            category="network_error",
            user_message=(
                "Could not reach the Gemini API due to a network or timeout error. "
                "Please check connectivity and try again."
            ),
            technical_detail=detail,
            status_code=status_code,
        )

    # 2. Specific expired or not-found previous_interaction_id error (never catch generic HTTP 400).
    if used_previous_interaction_id and (status_code in (400, 404, 410) or isinstance(exc, (ix_errors.NotFoundError, ix_errors.BadRequestError)) or status_code is None):
        mentions_prev_id = "previous_interaction" in lower or "previous interaction" in lower
        mentions_interaction_missing = "interaction" in lower and any(
            kw in lower
            for kw in ("expired", "not found", "does not exist", "unknown", "no longer exists", "gone")
        )
        if mentions_prev_id or mentions_interaction_missing:
            return GeminiClassifiedError(
                category="expired_interaction",
                user_message="Previous Gemini interaction state expired; switching to stateless replay.",
                technical_detail=detail,
                status_code=status_code,
            )

    # 2b. Temporary service capacity / HTTP 503 errors
    if is_service_unavailable_503(exc):
        return GeminiClassifiedError(
            category="service_unavailable",
            user_message=(
                "Gemini API is temporarily experiencing high demand (HTTP 503 service unavailable). "
                "Please wait briefly and try again."
            ),
            technical_detail=detail,
            status_code=status_code or 503,
        )

    # 3. Quota exhaustion vs transient rate limit.
    #
    # IMPORTANT ordering: narrow per-minute/per-second throttling phrases are checked
    # FIRST (so a genuinely transient RPM/TPM 429 — safe to retry briefly — is never
    # misclassified as exhausted). Generic "quota"/"resource_exhausted" signals are
    # checked next and WIN over the catch-all "please retry in"/"try again in"
    # phrasing, because Gemini appends that same retry-after wording to BOTH transient
    # per-minute throttling AND permanent daily/free-tier quota exhaustion. Treating
    # every "please retry in" as transient previously caused exhausted daily quota to
    # be misclassified as rate_limit, triggering wasteful backoff retries against a
    # quota that will not free up within the backoff window.
    if any(kw in lower for kw in ("billing", "insufficient_quota")):
        return GeminiClassifiedError(
            category="quota_exhausted",
            user_message=(
                "Gemini API quota has been exhausted. No changes were committed to the schedule."
            ),
            technical_detail=detail,
            status_code=status_code,
        )

    if any(
        kw in lower
        for kw in (
            "rate limit",
            "rate_limit",
            "too many requests",
            "requests per minute",
            "tokens per minute",
            "per minute",
            "per-minute",
            "rpm",
            "tpm",
        )
    ):
        return GeminiClassifiedError(
            category="rate_limit",
            user_message=(
                "Gemini API rate limit was reached. Please wait briefly before retrying."
            ),
            technical_detail=detail,
            status_code=status_code,
        )

    if any(kw in lower for kw in ("quota", "resource_exhausted")):
        return GeminiClassifiedError(
            category="quota_exhausted",
            user_message=(
                "Gemini API quota has been exhausted. No changes were committed to the schedule."
            ),
            technical_detail=detail,
            status_code=status_code,
        )

    if any(kw in lower for kw in ("please retry in", "try again in")):
        return GeminiClassifiedError(
            category="rate_limit",
            user_message=(
                "Gemini API rate limit was reached. Please wait briefly before retrying."
            ),
            technical_detail=detail,
            status_code=status_code,
        )

    if status_code == 429 or isinstance(exc, ix_errors.RateLimitError):
        return GeminiClassifiedError(
            category="rate_limit",
            user_message=(
                "Gemini API rate limit was reached. Please wait briefly before retrying."
            ),
            technical_detail=detail,
            status_code=status_code,
        )

    # 4. Authentication / invalid API key
    if (
        status_code in (401, 403)
        or isinstance(exc, (ix_errors.AuthenticationError, ix_errors.PermissionDeniedError))
        or "api key not valid" in lower
        or "invalid api key" in lower
        or "api_key_invalid" in lower
        or "unauthenticated" in lower
        or "permission denied" in lower
    ):
        return GeminiClassifiedError(
            category="auth_error",
            user_message=(
                "Gemini API authentication failed. Verify that GEMINI_API_KEY is valid for Google AI Studio."
            ),
            technical_detail=detail,
            status_code=status_code,
        )

    # 5. Unsupported or unknown model
    if (
        (status_code in (400, 404) or isinstance(exc, (ix_errors.NotFoundError, genai_errors.ClientError)))
        and "model" in lower
        and any(kw in lower for kw in ("not found", "unsupported", "not supported", "invalid", "unknown"))
    ):
        return GeminiClassifiedError(
            category="unsupported_model",
            user_message=(
                "The configured GEMINI_MODEL is unavailable or does not support the Interactions API."
            ),
            technical_detail=detail,
            status_code=status_code,
        )

    # 6. Generic API error fallback
    return GeminiClassifiedError(
        category="api_error",
        user_message=f"Gemini API request failed ({detail}).",
        technical_detail=detail,
        status_code=status_code,
    )


def run_connectivity_smoke_test(
    settings: Settings,
    session: AgentSessionState | None = None,
    *,
    client: Any | None = None,
    timeout_seconds: float = 15.0,
    retry_policy: GeminiRetryPolicy | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    rng_fn: Callable[[float, float], float] = random.uniform,
) -> SmokeTestResult:
    """Explicitly verify live Gemini Developer API auth, model existence, and Interactions API call."""
    primary_model = settings.gemini_model
    fallback_model = settings.gemini_fallback_model.strip()
    configured_fallback = fallback_model or None
    readiness = check_client_readiness(settings)
    if client is None and not readiness.ready:
        session_used = session.api_calls_used if session is not None else None
        return SmokeTestResult(
            ok=False,
            model_name=primary_model,
            primary_model_name=primary_model,
            fallback_model_name=configured_fallback,
            attempted_models=[],
            succeeded_model_name=None,
            used_fallback_model=False,
            api_calls_used=session_used if session_used is not None else 0,
            session_calls_used=session_used,
            attempts_made=0,
            interactions_request_count=0,
            metadata_request_count=0,
            error_category="configuration",
            final_error_category="configuration",
            error="; ".join(readiness.errors),
        )

    active_client = client or create_gemini_client(settings)
    metadata_requests = 0
    interactions_requests = 0
    attempted_models: list[str] = []
    all_retry_events: list[str] = []
    recovery_events: list[str] = []
    model_get_succeeded = False

    def _record_attempt(
        model_name: str,
        attempts: int,
        events: list[str],
        *,
        is_metadata: bool,
    ) -> None:
        nonlocal metadata_requests, interactions_requests
        if attempts > 0:
            if is_metadata:
                metadata_requests += attempts
            else:
                interactions_requests += attempts
            if model_name not in attempted_models:
                attempted_models.append(model_name)
        if events:
            all_retry_events.extend(events)
            recovery_events.extend(events)

    def _run_for_model(
        target_model: str,
        *,
        check_model_get: bool,
        active_retry_policy: GeminiRetryPolicy | None = retry_policy,
    ) -> Any:
        nonlocal model_get_succeeded
        if check_model_get:
            try:
                model_outcome = execute_with_retry(
                    lambda m=target_model: active_client.models.get(model=m),
                    session=session,
                    retry_policy=active_retry_policy,
                    sleep_fn=sleep_fn,
                    rng_fn=rng_fn,
                    model_name=target_model,
                )
            except GeminiRetryableCallError as err:
                _record_attempt(
                    target_model, err.attempts_made, err.retry_events, is_metadata=True
                )
                raise
            _record_attempt(
                target_model,
                model_outcome.attempts_made,
                model_outcome.retry_events,
                is_metadata=True,
            )
            model_get_succeeded = True

        try:
            inter_outcome = execute_with_retry(
                lambda m=target_model: active_client.interactions.create(
                    model=m,
                    input="Reply with exactly: OK",
                    store=False,
                    timeout=timeout_seconds,
                ),
                session=session,
                retry_policy=active_retry_policy,
                sleep_fn=sleep_fn,
                rng_fn=rng_fn,
                model_name=target_model,
            )
        except GeminiRetryableCallError as err:
            _record_attempt(
                target_model, err.attempts_made, err.retry_events, is_metadata=False
            )
            raise
        _record_attempt(
            target_model,
            inter_outcome.attempts_made,
            inter_outcome.retry_events,
            is_metadata=False,
        )
        return inter_outcome.result

    def _error_result(
        exc: BaseException,
        *,
        message_override: str | None = None,
    ) -> SmokeTestResult:
        total_attempts = metadata_requests + interactions_requests
        session_used = session.api_calls_used if session is not None else None
        actual_or_session_calls = session_used if session_used is not None else total_attempts
        if isinstance(exc, ZeroClashError):
            category: str = "rate_limit"
            msg = message_override or redact_sensitive_text(str(exc))
        else:
            classified = classify_gemini_error(exc)
            category = classified.category
            msg = message_override or classified.user_message
        return SmokeTestResult(
            ok=False,
            model_name=primary_model,
            primary_model_name=primary_model,
            fallback_model_name=configured_fallback,
            attempted_models=attempted_models,
            succeeded_model_name=None,
            used_fallback_model=False,
            api_calls_used=actual_or_session_calls,
            session_calls_used=session_used,
            attempts_made=total_attempts,
            interactions_request_count=interactions_requests,
            metadata_request_count=metadata_requests,
            retry_count=len(all_retry_events),
            retry_events=all_retry_events,
            recovery_events=recovery_events,
            error_category=category,
            final_error_category=category,
            error=msg,
        )

    succeeded_model = primary_model
    try:
        interaction = _run_for_model(primary_model, check_model_get=True)
    except GeminiRetryableCallError as retry_err:
        exc = retry_err.original_error
        classified = (
            None if isinstance(exc, ZeroClashError) else classify_gemini_error(exc)
        )
        can_try_fallback = (
            classified is not None
            and classified.category in ("service_unavailable", "rate_limit", "quota_exhausted")
            and bool(fallback_model)
            and fallback_model != primary_model
        )
        if not can_try_fallback:
            return _error_result(exc)

        primary_attempts = retry_err.attempts_made
        recovery_events.append(
            f"Primary model '{primary_model}' failed with {classified.category} after "
            f"{primary_attempts} request(s); retrying once with fallback model '{fallback_model}'."
        )
        try:
            interaction = _run_for_model(
                fallback_model,
                check_model_get=False,
                active_retry_policy=GeminiRetryPolicy(max_attempts=1),
            )
            succeeded_model = fallback_model
            recovery_events.append(f"Fallback model '{fallback_model}' succeeded.")
        except GeminiRetryableCallError as fb_err:
            fb_exc = fb_err.original_error
            if isinstance(fb_exc, ZeroClashError):
                recovery_events.append(
                    f"Fallback model '{fallback_model}' was blocked by session rate limit."
                )
                return _error_result(
                    fb_exc,
                    message_override=(
                        f"Primary model '{primary_model}' failed ({classified.category}) after "
                        f"{primary_attempts} attempt(s); session rate limit blocked fallback "
                        f"model '{fallback_model}': {redact_sensitive_text(str(fb_exc))}"
                    ),
                )
            fb_cls = classify_gemini_error(fb_exc)
            recovery_events.append(
                f"Fallback model '{fallback_model}' failed with {fb_cls.category}."
            )
            combined_msg = (
                f"Primary model '{primary_model}' failed ({classified.category}) after "
                f"{primary_attempts} attempt(s); fallback model '{fallback_model}' was attempted "
                f"({fb_err.attempts_made} request(s)) and also failed ({fb_cls.category}): "
                f"{fb_cls.user_message}"
            )
            return _error_result(fb_exc, message_override=combined_msg)

    total_attempts = metadata_requests + interactions_requests
    session_used = session.api_calls_used if session is not None else None
    actual_or_session_calls = session_used if session_used is not None else total_attempts
    preview = (getattr(interaction, "output_text", None) or "").strip()
    return SmokeTestResult(
        ok=True,
        model_name=succeeded_model,
        primary_model_name=primary_model,
        fallback_model_name=configured_fallback,
        attempted_models=attempted_models,
        succeeded_model_name=succeeded_model,
        used_fallback_model=succeeded_model != primary_model,
        interaction_id=getattr(interaction, "id", None),
        response_preview=preview[:120],
        api_calls_used=actual_or_session_calls,
        session_calls_used=session_used,
        attempts_made=total_attempts,
        interactions_request_count=interactions_requests,
        metadata_request_count=metadata_requests,
        retry_count=len(all_retry_events),
        retry_events=all_retry_events,
        recovery_events=recovery_events,
        error_category=None,
        final_error_category=None,
    )
