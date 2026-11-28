"""Main Streamlit entry point for the ZeroClash Autonomous Scheduling Dashboard."""

import streamlit as st

from zeroclash.config import Settings
from zeroclash.ui.sidebar import render_sidebar
from zeroclash.ui.state import (
    dispatch_agent_prompt,
    get_active_schedule_state,
    init_ui_session,
    sync_pending_proposal,
)
from zeroclash.ui.tabs import render_main_workspace
from zeroclash.ui.theme import STITCH_DASHBOARD_CSS
from zeroclash.ui.view_models import run_schedule_diagnostic


def _render_demo_access_gate(settings: Settings) -> bool:
    """Render constant-time demo access gate only when DEMO_ACCESS_CODE is configured."""
    if st.session_state.get("zc_demo_authorized", False):
        return True
    if not settings.requires_demo_access_code:
        st.session_state["zc_demo_authorized"] = True
        return True

    st.markdown("### ZeroClash — Demo Access Verification")
    st.info("Enter the configured demonstration access code to open the scheduling workspace.")
    with st.form("zc_demo_access_form"):
        code_input = st.text_input("Demo Access Code", type="password")
        submitted = st.form_submit_button("Unlock Workspace", type="primary")
        if submitted:
            if settings.is_demo_authorized(code_input):
                st.session_state["zc_demo_authorized"] = True
                st.rerun()
            else:
                st.error("Invalid demo access code.")
    return False


def run_app() -> None:
    """Configure page, synchronize persistent state, and render sidebar + 4 workspace tabs."""
    st.set_page_config(
        page_title="ZeroClash — Autonomous Scheduling Agent",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(STITCH_DASHBOARD_CSS, unsafe_allow_html=True)

    init_ui_session()
    settings: Settings = st.session_state["zc_settings"]
    if not _render_demo_access_gate(settings):
        return

    # Execute any queued sidebar quick-demo prompt cleanly before rendering updated state.
    queued_prompt: str | None = st.session_state.get("zc_queued_prompt")
    if queued_prompt:
        st.session_state["zc_queued_prompt"] = None
        with st.spinner("Running ZeroClash agent, OR-Tools solver, and deterministic validator..."):
            dispatch_agent_prompt(queued_prompt)

    active_state = get_active_schedule_state()
    pending_proposal = sync_pending_proposal()
    diagnostic = run_schedule_diagnostic(active_state)

    render_sidebar(active_state, diagnostic)
    render_main_workspace(active_state, diagnostic, pending_proposal)


if __name__ == "__main__":
    run_app()
