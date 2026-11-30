"""Session state management and backend wiring for the ZeroClash Streamlit UI."""

from typing import Any

import streamlit as st

from zeroclash.agent import AgentSessionState, AgentTurnResult, ZeroClashAgentRuntime
from zeroclash.config import AgentExecutionMode, Settings
from zeroclash.data import build_cs_department_seed
from zeroclash.domain import ProposalStatus, ScheduleProposal, ScheduleState, ZeroClashError
from zeroclash.repository import LocalJsonRepository
from zeroclash.services import SchedulerService
from zeroclash.ui.view_models import (
    DiagnosticSummary,
    UIOperationOutcome,
    recover_pending_proposal,
    run_schedule_diagnostic,
)


def init_ui_session(
    *,
    settings_override: Settings | None = None,
    client_override: Any | None = None,
) -> None:
    """Initialize repository, scheduler service, agent runtime, and UI state idempotently."""
    if "zc_settings" not in st.session_state:
        st.session_state["zc_settings"] = settings_override or Settings()

    settings: Settings = st.session_state["zc_settings"]

    if "zc_repository" not in st.session_state:
        repo = LocalJsonRepository(settings.zeroclash_local_db_path)
        repo.initialize_if_empty(build_cs_department_seed())
        st.session_state["zc_repository"] = repo

    repo: LocalJsonRepository = st.session_state["zc_repository"]

    if "zc_service" not in st.session_state:
        st.session_state["zc_service"] = SchedulerService(repository=repo)

    service: SchedulerService = st.session_state["zc_service"]

    if "zc_runtime" not in st.session_state:
        st.session_state["zc_runtime"] = ZeroClashAgentRuntime(
            scheduler_service=service,
            settings=settings,
            client=client_override,
        )

    runtime: ZeroClashAgentRuntime = st.session_state["zc_runtime"]

    if "zc_agent_session" not in st.session_state:
        st.session_state["zc_agent_session"] = runtime.create_session()

    if "zc_execution_mode" not in st.session_state:
        st.session_state["zc_execution_mode"] = settings.agent_execution_mode

    # Functional Override #1: Default "Authorize moving unrelated classes" strictly to False.
    if "zc_allow_move_others_authorized" not in st.session_state:
        st.session_state["zc_allow_move_others_authorized"] = False

    if "zc_pending_proposal_id" not in st.session_state:
        st.session_state["zc_pending_proposal_id"] = None

    if "zc_chat_messages" not in st.session_state:
        st.session_state["zc_chat_messages"] = []

    if "zc_last_turn_result" not in st.session_state:
        st.session_state["zc_last_turn_result"] = None

    if "zc_last_manual_outcome" not in st.session_state:
        st.session_state["zc_last_manual_outcome"] = None

    if "zc_last_diagnostic" not in st.session_state:
        st.session_state["zc_last_diagnostic"] = None

    if "zc_status_banner" not in st.session_state:
        st.session_state["zc_status_banner"] = None

    if "zc_confirm_clear_catalog" not in st.session_state:
        st.session_state["zc_confirm_clear_catalog"] = False

    if "zc_confirm_reset_seed" not in st.session_state:
        st.session_state["zc_confirm_reset_seed"] = False

    if "zc_queued_prompt" not in st.session_state:
        st.session_state["zc_queued_prompt"] = None

    if "zc_demo_authorized" not in st.session_state:
        st.session_state["zc_demo_authorized"] = not settings.requires_demo_access_code


def sync_pending_proposal() -> ScheduleProposal | None:
    """Recover any current-revision PENDING proposal from session ID or persistent repository."""
    repo: LocalJsonRepository = st.session_state["zc_repository"]
    preferred_id: str | None = st.session_state.get("zc_pending_proposal_id")
    recovered = recover_pending_proposal(repo, preferred_proposal_id=preferred_id)
    st.session_state["zc_pending_proposal_id"] = (
        recovered.proposal_id if recovered is not None else None
    )
    return recovered


def get_active_schedule_state() -> ScheduleState:
    """Fetch the latest committed ScheduleState from the repository."""
    repo: LocalJsonRepository = st.session_state["zc_repository"]
    return repo.get_active_schedule()


def dispatch_agent_prompt(
    prompt_text: str, *, allow_workspace_replace_authorized: bool = False
) -> AgentTurnResult:
    """Execute one user prompt through ZeroClashAgentRuntime and record plain chat + trace."""
    cleaned = prompt_text.strip()
    runtime: ZeroClashAgentRuntime = st.session_state["zc_runtime"]
    agent_session: AgentSessionState = st.session_state["zc_agent_session"]
    execution_mode: AgentExecutionMode = st.session_state["zc_execution_mode"]
    allow_move_authorized: bool = bool(
        st.session_state.get("zc_allow_move_others_authorized", False)
    )

    st.session_state["zc_chat_messages"].append({"role": "user", "content": cleaned})
    result = runtime.run_turn(
        cleaned,
        session=agent_session,
        execution_mode=execution_mode,
        allow_move_others_authorized=allow_move_authorized,
        allow_workspace_replace_authorized=allow_workspace_replace_authorized,
    )
    # Render assistant_message plainly without gating UI behavior on status="clarification_needed".
    st.session_state["zc_chat_messages"].append(
        {"role": "assistant", "content": result.assistant_message}
    )
    st.session_state["zc_last_turn_result"] = result

    if (
        result.proposal is not None
        and result.proposal.status == ProposalStatus.PENDING
    ):
        st.session_state["zc_pending_proposal_id"] = result.proposal.proposal_id
    else:
        sync_pending_proposal()

    return result


def approve_staged_proposal(proposal_id: str) -> tuple[bool, str]:
    """Approve and commit a staged PENDING proposal via SchedulerService.approve_proposal()."""
    service: SchedulerService = st.session_state["zc_service"]
    try:
        committed = service.approve_proposal(proposal_id, actor="human")
        sync_pending_proposal()
        msg = f"Approved and committed Proposal '{proposal_id}' as Revision #{committed.revision_number}."
        st.session_state["zc_status_banner"] = ("success", msg)
        return True, msg
    except ZeroClashError as exc:
        sync_pending_proposal()
        msg = f"Could not approve proposal '{proposal_id}': {exc}"
        st.session_state["zc_status_banner"] = ("error", msg)
        return False, msg


def reject_staged_proposal(proposal_id: str) -> tuple[bool, str]:
    """Reject a staged PENDING proposal via SchedulerService.reject_proposal()."""
    service: SchedulerService = st.session_state["zc_service"]
    try:
        service.reject_proposal(proposal_id)
        if st.session_state.get("zc_pending_proposal_id") == proposal_id:
            st.session_state["zc_pending_proposal_id"] = None
        sync_pending_proposal()
        msg = f"Rejected Proposal '{proposal_id}'. Active schedule remains unchanged."
        st.session_state["zc_status_banner"] = ("info", msg)
        return True, msg
    except ZeroClashError as exc:
        sync_pending_proposal()
        msg = f"Could not reject proposal '{proposal_id}': {exc}"
        st.session_state["zc_status_banner"] = ("error", msg)
        return False, msg


def record_manual_outcome(outcome: UIOperationOutcome) -> None:
    """Update session state banners and pending proposal pointer after a manual/generator action."""
    st.session_state["zc_last_manual_outcome"] = outcome
    if outcome.proposal is not None and outcome.proposal.status == ProposalStatus.PENDING:
        st.session_state["zc_pending_proposal_id"] = outcome.proposal.proposal_id
    else:
        sync_pending_proposal()

    if not outcome.ok:
        st.session_state["zc_status_banner"] = ("error", outcome.message)
    elif outcome.requires_human_approval:
        st.session_state["zc_status_banner"] = ("warning", outcome.message)
    else:
        st.session_state["zc_status_banner"] = ("success", outcome.message)


def trigger_diagnostic() -> DiagnosticSummary:
    """Run read-only deterministic validation on the active schedule and cache the summary."""
    state = get_active_schedule_state()
    diag = run_schedule_diagnostic(state)
    st.session_state["zc_last_diagnostic"] = diag
    return diag
