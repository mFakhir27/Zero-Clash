"""Left sidebar controls: department status, execution mode, safety, confirmed resets, and demo prompts."""

import html

import streamlit as st

from zeroclash.data import build_cs_department_seed
from zeroclash.domain import ScheduleState
from zeroclash.repository import LocalJsonRepository
from zeroclash.ui.state import sync_pending_proposal
from zeroclash.ui.view_models import (
    QUICK_DEMO_PROMPTS,
    DiagnosticSummary,
    is_demo_workspace,
    workspace_origin_label,
)


def render_sidebar(
    active_state: ScheduleState,
    diagnostic: DiagnosticSummary,
) -> None:
    """Render the Stitch-styled ZeroClash control sidebar using native Streamlit widgets."""
    esc = html.escape
    repo: LocalJsonRepository = st.session_state["zc_repository"]

    total_acts = diagnostic.total_activities
    sched_acts = diagnostic.scheduled_count
    pct = int(round((sched_acts / total_acts) * 100)) if total_acts > 0 else 0
    pill_cls = f"zc-pill zc-pill-{diagnostic.status_tone}"

    with st.sidebar:
        st.markdown("### ZeroClash")
        st.caption("Timetable scheduling assistant")

        st.markdown(
            f"""
            <div class="zc-dept-card">
                <div class="zc-dept-header">
                    <span>{esc(active_state.profile.name)}</span>
                    <span class="zc-pill zc-pill-blue">Rev #{active_state.revision_number}</span>
                </div>
                <div class="zc-origin">{esc(workspace_origin_label(active_state))}</div>
                <div class="zc-dept-sub">
                    <span>Scheduled</span>
                    <strong>{sched_acts}/{total_acts} ({pct}%)</strong>
                </div>
                <div>
                    <span class="{pill_cls}">{esc(diagnostic.status_label)}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("**Approval mode**")
        mode_labels = {
            "autonomous": "Autonomous (default): save changes that pass all checks",
            "approval": "Human approval: hold every change for sign-off",
        }
        current_mode = st.session_state.get("zc_execution_mode", "autonomous")
        selected_mode = st.radio(
            "Execution Mode",
            options=["autonomous", "approval"],
            index=0 if current_mode == "autonomous" else 1,
            format_func=lambda m: mode_labels[m],
            key="zc_mode_radio",
            label_visibility="collapsed",
        )
        st.session_state["zc_execution_mode"] = selected_mode

        st.markdown("**Permissions**")
        authorized = st.checkbox(
            "Authorize moving unrelated classes",
            value=bool(st.session_state.get("zc_allow_move_others_authorized", False)),
            key="zc_move_auth_checkbox",
            help=(
                "Unchecked by default. When unchecked in Autonomous mode, any proposal that "
                "displaces unrelated or unaffected classes is automatically held PENDING for "
                "explicit human approval."
            ),
        )
        st.session_state["zc_allow_move_others_authorized"] = bool(authorized)

        st.divider()
        _render_reset_tools(active_state, repo, sched_acts)
        _render_demo_prompts(active_state)


def _render_reset_tools(
    active_state: ScheduleState, repo: LocalJsonRepository, sched_acts: int
) -> None:
    """Clear and demo-reset actions, tucked away but kept open while confirming."""
    confirming = st.session_state.get("zc_confirm_clear_catalog", False) or st.session_state.get(
        "zc_confirm_reset_seed", False
    )
    with st.expander("Reset & demo data", expanded=bool(confirming)):
        # Explicit two-step confirmation for Clear to Unscheduled Catalog (Safeguard #6)
        if not st.session_state.get("zc_confirm_clear_catalog", False):
            if st.button(
                "Clear to Unscheduled Catalog",
                key="btn_req_clear_catalog",
                width="stretch",
                help="Clears all class placements while keeping courses, faculty, sections, and rooms for full timetable generation.",
            ):
                st.session_state["zc_confirm_clear_catalog"] = True
                st.session_state["zc_confirm_reset_seed"] = False
                st.rerun()
        else:
            st.warning(
                f"Clear all {sched_acts} scheduled placements and mark any pending proposals STALE? "
                "(Courses, faculty, sections, and rooms remain intact.)"
            )
            c1, c2 = st.columns(2)
            with c1:
                if st.button(
                    "Confirm Clear",
                    key="btn_confirm_clear_catalog",
                    type="primary",
                    width="stretch",
                ):
                    cleared = repo.reset_to_unscheduled_catalog(actor="human")
                    st.session_state["zc_confirm_clear_catalog"] = False
                    st.session_state["zc_pending_proposal_id"] = None
                    st.session_state["zc_last_diagnostic"] = None
                    sync_pending_proposal()
                    st.session_state["zc_status_banner"] = (
                        "info",
                        f"Cleared placements to Unscheduled Catalog (Rev #{cleared.revision_number}, "
                        f"0/{len(cleared.activities)} scheduled).",
                    )
                    st.rerun()
            with c2:
                if st.button(
                    "Cancel",
                    key="btn_cancel_clear_catalog",
                    width="stretch",
                ):
                    st.session_state["zc_confirm_clear_catalog"] = False
                    st.rerun()

        # Explicit two-step confirmation for Reset to Seed Schedule (Safeguard #6)
        if not st.session_state.get("zc_confirm_reset_seed", False):
            if st.button(
                "Reset to Seed Schedule" if is_demo_workspace(active_state) else "Load CS Demo",
                key="btn_req_reset_seed",
                width="stretch",
                help=(
                    "Loads the 10-activity BSCS demonstration schedule at Revision #1. If another "
                    "institution is active, it is backed up to a file first."
                ),
            ):
                st.session_state["zc_confirm_reset_seed"] = True
                st.session_state["zc_confirm_clear_catalog"] = False
                st.rerun()
        else:
            st.warning(
                "Reset active schedule back to Revision #1 baseline BSCS seed and mark pending proposals STALE?"
                if is_demo_workspace(active_state)
                else f"Replace '{active_state.profile.name}' with the BSCS demo? A backup is saved first."
            )
            r1, r2 = st.columns(2)
            with r1:
                if st.button(
                    "Confirm Reset",
                    key="btn_confirm_reset_seed",
                    type="primary",
                    width="stretch",
                ):
                    reset_state = repo.reset_to_seed(build_cs_department_seed(), actor="human")
                    st.session_state["zc_confirm_reset_seed"] = False
                    st.session_state["zc_pending_proposal_id"] = None
                    st.session_state["zc_last_diagnostic"] = None
                    sync_pending_proposal()
                    st.session_state["zc_status_banner"] = (
                        "success",
                        f"Reset active schedule to baseline BSCS seed (Rev #{reset_state.revision_number}, "
                        f"{len(reset_state.assignments)}/{len(reset_state.activities)} scheduled).",
                    )
                    st.rerun()
            with r2:
                if st.button(
                    "Cancel",
                    key="btn_cancel_reset_seed",
                    width="stretch",
                ):
                    st.session_state["zc_confirm_reset_seed"] = False
                    st.rerun()


def _render_demo_prompts(active_state: ScheduleState) -> None:
    """One-click example requests, offered only for the demo workspace."""
    if not is_demo_workspace(active_state):
        return
    with st.expander("Example requests (demo)"):
        for demo in QUICK_DEMO_PROMPTS:
            if st.button(
                demo.button_label,
                key=f"btn_{demo.key}",
                width="stretch",
                help=f"[{demo.category}] {demo.prompt_text}",
            ):
                st.session_state["zc_queued_prompt"] = demo.prompt_text
                st.rerun()
