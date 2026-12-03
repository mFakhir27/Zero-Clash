"""Four main sections (Overview, Setup, Timetable, Operations) and their shared views."""

import html
from typing import Any

import streamlit as st

from zeroclash.agent import AgentSessionState, AgentTurnResult, check_client_readiness
from zeroclash.config import AgentExecutionMode, Settings
from zeroclash.domain import (
    DAY_ORDER,
    ActivityTimeRequirement,
    AddActivityRequest,
    DayOfWeek,
    EntityUnavailability,
    GenerateTimetableRequest,
    ProposalStatus,
    RepairScheduleRequest,
    ResourceType,
    ScheduleProposal,
    ScheduleState,
    TimeWindow,
    UpdateActivityRequest,
)
from zeroclash.repository import LocalJsonRepository
from zeroclash.services import SchedulerService, format_slot_time
from zeroclash.ui.education_tabs import (
    render_academic_structure_tab,
    render_faculty_resources_tab,
    render_institution_setup_tab,
    render_live_operations_section,
    render_review_and_create_section,
)
from zeroclash.ui.exports import export_timetable_ics, export_timetable_xlsx
from zeroclash.ui.onboarding import (
    MAIN_TABS,
    MAIN_TABS_KEY,
    SETUP_STEPS,
    SETUP_TABS_KEY,
    render_starter_row,
    render_step_progress_html,
    start_blank_institution,
)
from zeroclash.ui.state import (
    approve_staged_proposal,
    dispatch_agent_prompt,
    record_manual_outcome,
    reject_staged_proposal,
    trigger_diagnostic,
)
from zeroclash.ui.view_models import (
    DAY_DISPLAY_NAMES,
    DayColumnView,
    DiagnosticSummary,
    TimetableCardView,
    build_slot_options,
    build_timetable_grid,
    example_requests,
    execute_ui_operation,
    export_printable_timetable_html,
    export_timetable_csv,
    format_activity_summary_table,
    format_history_rows,
    format_karachi_timestamp,
    format_trace_badges,
    working_day_values,
    working_week_label,
    workspace_origin_label,
)
from zeroclash.ui.workspace_draft import empty_draft


def render_top_header_bar(active_state: ScheduleState) -> None:
    """Render the ZeroClash hero header with the active workspace and revision."""
    updated_str = format_karachi_timestamp(active_state.timezone, active_state.updated_at)
    st.markdown(_render_hero_html(active_state), unsafe_allow_html=True)
    st.caption(
        f"Revision #{active_state.revision_number} · "
        f"Updated {updated_str} ({active_state.timezone})"
    )


def _render_hero_html(active_state: ScheduleState) -> str:
    """Build the hero header as one HTML block."""
    esc = html.escape
    count = len(active_state.activities)
    noun = "class" if count == 1 else "classes"
    return (
        '<div class="zc-hero">'
        '<div><div class="zc-hero-brand">ZeroClash</div>'
        '<div class="zc-hero-sub">Autonomous Academic Timetabling &amp; Conflict '
        "Recovery</div></div>"
        '<div class="zc-hero-meta">'
        '<div class="zc-hero-pill">'
        f'<span class="zc-hero-tag">{esc(workspace_origin_label(active_state))}</span>'
        f"<strong>{esc(active_state.profile.name)}</strong>"
        f"<span>{esc(active_state.profile.institution_type.value.title())} · "
        f"{count} {noun}</span></div>"
        '<div class="zc-hero-badge">OR-Tools + Deterministic Validator</div>'
        "</div></div>"
    )


def _render_status_banner() -> None:
    banner = st.session_state.get("zc_status_banner")
    if not banner:
        return
    level, message = banner
    if level == "success":
        st.success(message)
    elif level == "warning":
        st.warning(message)
    elif level == "error":
        st.error(message)
    else:
        st.info(message)


def render_staged_proposal_banner(
    active_state: ScheduleState,
    pending_proposal: ScheduleProposal | None,
) -> None:
    """Render the Stitch amber staged-proposal review card when a PENDING proposal exists."""
    if (
        pending_proposal is None
        or pending_proposal.status != ProposalStatus.PENDING
        or pending_proposal.base_revision != active_state.revision_number
    ):
        return

    esc = html.escape
    next_rev = pending_proposal.base_revision + 1
    changed_diffs = [d for d in pending_proposal.diffs if d.change_type != "UNCHANGED"]
    val_label = "0 Hard Clashes (PASS)" if pending_proposal.validation_passed else "VALIDATION FAILED"
    val_pill_cls = "zc-pill-green" if pending_proposal.validation_passed else "zc-pill-red"

    st.markdown(
        f"""
        <div class="zc-staged-banner">
            <div style="margin-bottom:0.38rem;">
                <span class="zc-staged-tag">PROPOSAL STAGED</span>
                <strong>Base: Rev #{pending_proposal.base_revision} &rarr; Staging: Rev #{next_rev}</strong>
                &nbsp;&middot;&nbsp;
                <span class="zc-pill zc-pill-amber">OP: {esc(pending_proposal.operation.value)}</span>
                &nbsp;
                <span class="zc-pill zc-pill-green">Solver: {esc(pending_proposal.solver_status)} ({pending_proposal.solve_time_ms:.0f}ms)</span>
                &nbsp;
                <span class="zc-pill {val_pill_cls}">Validator: {esc(val_label)}</span>
            </div>
            <div style="font-size:0.9rem;color:#F4F4F5;margin-top:0.25rem;">
                <strong>Proposal <code>{esc(pending_proposal.proposal_id)}</code>:</strong>
                {esc(pending_proposal.summary)}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    b_col1, b_col2, b_col3 = st.columns([1.4, 1.1, 2.5])
    with b_col1:
        if st.button(
            f"Approve & Commit (Rev #{next_rev})",
            key=f"btn_approve_{pending_proposal.proposal_id}",
            type="primary",
            width="stretch",
        ):
            approve_staged_proposal(pending_proposal.proposal_id)
            st.rerun()
    with b_col2:
        if st.button(
            "Reject & Revert",
            key=f"btn_reject_{pending_proposal.proposal_id}",
            width="stretch",
        ):
            reject_staged_proposal(pending_proposal.proposal_id)
            st.rerun()
    with b_col3:
        with st.expander(f"Inspect Diff ({len(changed_diffs)} changed activity(s))"):
            if not changed_diffs:
                st.caption("No placement or definition diffs recorded.")
            else:
                diff_rows = [
                    {
                        "Change": d.change_type,
                        "Activity ID": d.activity_id,
                        "Course / Lab": d.title,
                        "Section": d.group_name,
                        "Instructor": d.person_name,
                        "Placement": d.day_time or "—",
                        "Room": d.primary_resource_name
                        + (
                            f" + {', '.join(d.additional_resource_names)}"
                            if d.additional_resource_names
                            else ""
                        ),
                        "Summary": d.summary,
                    }
                    for d in changed_diffs
                ]
                st.dataframe(diff_rows, width="stretch", hide_index=True)


def _render_card_html(
    card: TimetableCardView,
    *,
    group_variant: int | None = None,
) -> str:
    esc = html.escape
    if card.kind == "jummah":
        return (
            f'<div class="zc-jummah-card">'
            f'<div class="zc-jummah-title">{esc(card.title)}</div>'
            f'<div style="font-size:0.74rem;color:#A7F3D0;margin-bottom:0.15rem;">{esc(card.time_range)} &middot; Mandatory Lockout</div>'
            f'<div class="zc-jummah-sub">{esc(card.badge_text)}</div>'
            f"</div>"
        )

    grp_upper = card.group_name.upper()
    if group_variant is not None:
        variant = group_variant % 3
    elif "4A" in grp_upper:
        variant = 1
    elif "6A" in grp_upper:
        variant = 2
    elif "2A" in grp_upper:
        variant = 0
    else:
        variant = sum(ord(ch) for ch in grp_upper) % 3

    if variant == 1:
        border_cls = "zc-session-card-bscs4a"
        grp_cls = "zc-group-badge zc-group-badge-4a"
    elif variant == 2:
        border_cls = "zc-session-card-bscs6a"
        grp_cls = "zc-group-badge zc-group-badge-6a"
    else:
        border_cls = "zc-session-card-bscs2a"
        grp_cls = "zc-group-badge"

    if card.kind == "staged":
        card_cls = "zc-session-card zc-session-card-staged"
    elif card.is_moving_out:
        card_cls = f"zc-session-card {border_cls} zc-session-card-moving"
    else:
        card_cls = f"zc-session-card {border_cls}"

    equip_suffix = (
        f" + {', '.join(esc(e) for e in card.additional_resource_names)}"
        if card.additional_resource_names
        else ""
    )
    badge_color = (
        "#F59E0B"
        if card.badge_tone == "amber"
        else ("#A1A1AA" if card.badge_tone == "slate" else "#10B981")
    )

    instructor_text = esc(card.person_name)
    if card.co_person_names:
        instructor_text += " + " + ", ".join(esc(n) for n in card.co_person_names)

    return (
        f'<div class="{card_cls}">'
        f'<div class="zc-card-title">{esc(card.title)}</div>'
        f'<div class="zc-card-top">'
        f'<span class="zc-card-time">{esc(card.time_range)}</span>'
        f"</div>"
        f'<div class="zc-card-place">{esc(card.resource_name)}{equip_suffix}'
        f" &middot; {instructor_text}</div>"
        f'<div class="zc-card-footer">'
        f'<span class="{grp_cls}">{esc(card.group_name)}</span>'
        f'<span style="color:{badge_color};font-family:\'JetBrains Mono\',monospace;font-size:0.68rem;font-weight:600;">{esc(card.badge_text)}</span>'
        f"</div>"
        f"</div>"
    )


def render_timetable_workspace_tab(
    active_state: ScheduleState,
    diagnostic: DiagnosticSummary,
    pending_proposal: ScheduleProposal | None,
) -> None:
    """Render the weekly timetable: filters, day grid, and secondary checks."""
    view_options: list[tuple[str, str]] = [("ALL", "Everyone")]
    for g in active_state.groups:
        view_options.append((f"GROUP:{g.id}", f"Section: {g.name} (Size {g.size})"))
    for p in active_state.people:
        view_options.append((f"PERSON:{p.id}", f"Teacher: {p.name} ({p.role})"))
    for r in active_state.resources:
        view_options.append((f"RESOURCE:{r.id}", f"Room / equipment: {r.name} (Cap {r.capacity})"))

    f_col1, f_col2, f_col3 = st.columns([1.7, 3.3, 1.1], vertical_alignment="bottom")
    with f_col1:
        selected_view = st.selectbox(
            "Show timetable for",
            options=[opt[0] for opt in view_options],
            format_func=lambda k: dict(view_options).get(k, k),
            key="zc_timetable_view_filter",
        )
    with f_col2:
        # A workspace switch can leave days selected that the new institution lacks.
        allowed_days = working_day_values(active_state.profile)
        stored_days = st.session_state.get("zc_timetable_days")
        if stored_days is not None and not set(stored_days) <= set(allowed_days):
            del st.session_state["zc_timetable_days"]
        selected_day_vals = st.multiselect(
            "Days",
            options=working_day_values(active_state.profile),
            default=working_day_values(active_state.profile),
            key="zc_timetable_days",
            placeholder=f"All Days ({working_week_label(active_state.profile)})",
        )
    with f_col3:
        with st.popover("More filters", width="stretch"):
            cap_options = [0, 25, 35, 50, 80]
            min_cap = st.selectbox(
                "Minimum room capacity",
                options=cap_options,
                format_func=lambda c: "Any" if c == 0 else f"At least {c}",
                key="zc_timetable_min_cap",
            )

    if not active_state.assignments:
        st.info("No classes are scheduled yet. Open the **Generate** tab above to build the timetable.")

    # Weekly grid: one scrollable CSS grid so narrow screens never squeeze day columns.
    chosen_days = (
        [DayOfWeek(d) for d in selected_day_vals]
        if selected_day_vals
        else list(active_state.profile.working_days)
    )
    grid_columns = build_timetable_grid(
        active_state,
        pending_proposal=pending_proposal,
        view_filter=selected_view,
        selected_days=chosen_days,
        min_room_capacity=int(min_cap),
    )
    st.markdown(_render_week_grid_html(active_state, grid_columns), unsafe_allow_html=True)

    _render_timetable_checks(diagnostic)


def _render_week_grid_html(
    active_state: ScheduleState, grid_columns: list[DayColumnView]
) -> str:
    """Build the week grid as one HTML block (no blank lines, so Markdown keeps it raw)."""
    esc = html.escape
    group_variant_map = {
        group.name.upper(): idx % 3 for idx, group in enumerate(active_state.groups)
    }
    day_parts: list[str] = []
    for col_view in grid_columns:
        staged_note = (
            f" &middot; <strong class='zc-day-staged'>+{col_view.staged_count} staged</strong>"
            if col_view.staged_count > 0
            else ""
        )
        break_note = "".join(
            f" &middot; {esc(brk.name)}"
            for brk in active_state.profile.breaks_for_day(col_view.day)
        )
        noun = "class" if col_view.session_count == 1 else "classes"
        cards = "".join(
            _render_card_html(
                card,
                group_variant=group_variant_map.get(card.group_name.upper()),
            )
            for card in col_view.cards
        )
        if not any(card.kind != "jummah" for card in col_view.cards):
            cards += '<div class="zc-day-empty">No classes in this view.</div>'
        day_parts.append(
            f'<div class="zc-day-column"><div class="zc-day-header">'
            f'<div class="zc-day-title">{esc(col_view.day_name)}</div>'
            f'<div class="zc-day-meta">{col_view.session_count} {noun}{staged_note}{break_note}</div>'
            f"</div>{cards}</div>"
        )
    return (
        f'<div class="zc-week-grid" style="--zc-days:{max(1, len(day_parts))};">'
        f'{"".join(day_parts)}</div>'
    )


def _render_timetable_checks(diagnostic: DiagnosticSummary) -> None:
    """Secondary diagnostics: validator status, on-demand run, and the latest report."""
    esc = html.escape
    st.divider()
    c_status, c_run = st.columns([4, 1.4], vertical_alignment="center")
    with c_run:
        if st.button("Run Diagnostic", key="btn_run_diagnostic", width="stretch"):
            diagnostic = trigger_diagnostic()
    with c_status:
        st.markdown(
            f'<span class="zc-pill zc-pill-{diagnostic.status_tone}">'
            f"Timetable check: {esc(diagnostic.status_label)}</span>",
            unsafe_allow_html=True,
        )

    if st.session_state.get("zc_last_diagnostic") is not None:
        last_diag: DiagnosticSummary = st.session_state["zc_last_diagnostic"]
        with st.expander("Latest Deterministic Diagnostic Report", expanded=bool(last_diag.hard_conflict_errors)):
            st.write(
                f"**Scheduled Activities:** `{last_diag.scheduled_count}/{last_diag.total_activities}` · "
                f"**Full Timetable Valid:** `{last_diag.full_schedule_valid}` · "
                f"**Hard Clashes:** `{len(last_diag.hard_conflict_errors)}`"
            )
            if last_diag.hard_conflict_errors:
                for err in last_diag.hard_conflict_errors:
                    st.error(err)
            if last_diag.unscheduled_activity_ids:
                st.info(
                    f"Unscheduled catalog activities awaiting placement ({len(last_diag.unscheduled_activity_ids)}): "
                    + ", ".join(last_diag.unscheduled_activity_ids)
                )
            if last_diag.warnings:
                for warn in last_diag.warnings:
                    st.warning(warn)
            st.caption(
                "Checked constraints: " + ", ".join(last_diag.validation_result.checked_constraints)
            )


def render_overview_tab(
    active_state: ScheduleState,
    diagnostic: DiagnosticSummary,
    pending_proposal: ScheduleProposal | None,
    *,
    has_recovery_options: bool = False,
) -> None:
    """Landing page: the AI command box, the workspace summary, then the conversation."""
    render_assistant_section(active_state)
    _render_workspace_summary(
        active_state, diagnostic, pending_proposal, has_recovery_options
    )
    _render_conversation()


def _render_workspace_summary(
    active_state: ScheduleState,
    diagnostic: DiagnosticSummary,
    pending_proposal: ScheduleProposal | None,
    has_recovery_options: bool,
) -> None:
    """Three plain status cards and one line describing the workspace."""
    st.markdown("#### At a glance")
    if diagnostic.hard_conflict_errors:
        health = f"{len(diagnostic.hard_conflict_errors)} clash(es) found"
    elif diagnostic.unscheduled_activity_ids:
        health = f"{len(diagnostic.unscheduled_activity_ids)} class(es) not scheduled"
    else:
        health = diagnostic.status_label
    waiting = (
        pending_proposal is not None
        and pending_proposal.status == ProposalStatus.PENDING
        and pending_proposal.base_revision == active_state.revision_number
    )
    cards = (
        ("Classes scheduled", f"{diagnostic.scheduled_count} of {diagnostic.total_activities}"),
        ("Timetable check", health),
        (
            "Waiting for your approval",
            "1 change"
            if waiting
            else ("Recovery options in Operations" if has_recovery_options else "Nothing"),
        ),
    )
    for index, (column, (label, value)) in enumerate(zip(st.columns(len(cards)), cards)):
        with column:
            with st.container(border=True, key=f"zc_card_stat_{index}"):
                st.caption(label)
                st.markdown(f"**{value}**")
    st.caption(
        f"{len(active_state.groups)} sections · {len(active_state.people)} teachers · "
        f"{len(active_state.resources)} rooms and equipment · "
        f"Working week {working_week_label(active_state.profile)}"
    )


def _fill_prompt(text: str) -> None:
    """Put an example into the command box. Nothing is sent to the agent."""
    st.session_state["zc_copilot_text_input"] = text


def _render_command_card(active_state: ScheduleState, ready: bool) -> None:
    """The command card header: new-institution shortcut and example chips."""
    title_col, create_col = st.columns([2.6, 1.4], vertical_alignment="center")
    with title_col:
        st.markdown("#### Ask ZeroClash")
        st.caption(
            "Describe what you need in English or Roman Urdu: build a timetable, add a "
            "class, or fix a disruption."
        )
    with create_col:
        st.button(
            "Create New Institution",
            key="btn_overview_create_institution",
            type="primary",
            width="stretch",
            on_click=start_blank_institution,
            help=(
                "Set up your own college or university. Opens Setup step 1 with a blank "
                "draft; the active workspace is not changed."
            ),
        )
    if not ready:
        st.warning(
            "The AI assistant needs GEMINI_API_KEY. Setup, Timetable and Operations work "
            "without it and use the same scheduler and safety checks."
        )

    examples = example_requests(active_state)
    for column, (key, label, text) in zip(st.columns(len(examples)), examples):
        with column:
            st.button(
                label,
                key=f"btn_chip_{key}",
                width="stretch",
                on_click=_fill_prompt,
                args=(text,),
                help="Fills the box below. Nothing is sent until you click Ask ZeroClash.",
            )


def _render_prompt_form(agent_session: AgentSessionState) -> None:
    """The prompt box, the replacement authorization, and the session call count."""
    with st.form("zc_copilot_prompt_form", clear_on_submit=True):
        prompt_input = st.text_area(
            "What do you need?",
            placeholder=(
                'For example: "Create the weekly timetable for First Year ICS" or '
                '"Sir Bilal Wednesday ko available nahi hain, unki classes reschedule karein."'
            ),
            height=110,
            label_visibility="collapsed",
            key="zc_copilot_text_input",
        )
        allow_replace = st.checkbox(
            "Authorize the agent to replace the active workspace for this instruction",
            key="zc_ai_replace_auth",
        )
        submitted = st.form_submit_button("Ask ZeroClash", type="primary")
        if submitted and prompt_input.strip():
            with st.spinner("Running ZeroClash agent, OR-Tools solver, and deterministic validator..."):
                dispatch_agent_prompt(
                    prompt_input, allow_workspace_replace_authorized=allow_replace
                )
            st.rerun()
    st.caption(
        f"AI calls used this session: {agent_session.api_calls_used} of "
        f"{agent_session.max_api_calls}"
    )


def render_assistant_section(active_state: ScheduleState) -> None:
    """The single AI command box."""
    settings: Settings = st.session_state["zc_settings"]
    readiness = check_client_readiness(settings)
    agent_session: AgentSessionState = st.session_state["zc_agent_session"]

    with st.container(border=True, key="zc_card_command"):
        _render_command_card(active_state, readiness.ready)
        _render_prompt_form(agent_session)


def _render_conversation() -> None:
    """The conversation and secondary technical details."""
    # Render conversation messages plainly (never gating UI behavior on clarification_needed).
    messages: list[dict[str, str]] = st.session_state.get("zc_chat_messages", [])
    if messages:
        with st.container(border=True):
            for msg in messages[-8:]:
                with st.chat_message(msg["role"]):
                    st.write(msg["content"])

    last_turn: AgentTurnResult | None = st.session_state.get("zc_last_turn_result")
    if last_turn is not None:
        _render_agent_trace(last_turn)


def _render_agent_trace(last_turn: AgentTurnResult) -> None:
    """One plain outcome line, with the full execution trace tucked into an expander."""
    tb = format_trace_badges(last_turn)
    st.caption(f"Last request: {tb['action_text']} · Safety check: {tb['validator_text']}")
    with st.expander("Technical details", expanded=False):
        partial = " · Partial completion" if tb["partial_completion"] else ""
        st.caption(
            f"Solver: {tb['solver_text']} · Model: {tb['model_label']} · "
            f"Tools: {tb['tool_call_count']} · {tb['duration_ms']}ms{partial}"
        )
        st.json(
            {
                "execution_mode": last_turn.execution_mode,
                "status": last_turn.status,
                "model_name": last_turn.trace.model_name,
                "succeeded_model_name": last_turn.trace.succeeded_model_name,
                "used_fallback_model": last_turn.trace.used_fallback_model,
                "interaction_mode": last_turn.trace.interaction_mode,
                "model_round_count": last_turn.trace.model_round_count,
                "solver_statuses": last_turn.trace.solver_statuses,
                "validation_outcomes": last_turn.trace.validation_outcomes,
                "committed_revisions": last_turn.committed_revisions,
                "committed_proposal_ids": last_turn.committed_proposal_ids,
                "pending_proposal_ids": last_turn.trace.pending_proposal_ids,
                "teacher_changes": last_turn.trace.teacher_changes,
                "partial_completion": last_turn.partial_completion,
                "api_request_count": last_turn.trace.api_request_count,
                "session_calls_used": last_turn.trace.session_calls_used,
                "errors": last_turn.trace.errors,
            }
        )
        if last_turn.trace.tool_calls:
            st.markdown("**Tool Call Pipeline**")
            st.dataframe(
                [
                    {
                        "Call ID": tc.call_id,
                        "Tool": tc.tool_name,
                        "Succeeded": tc.succeeded,
                        "Solver": tc.solver_status or "—",
                        "Validated": tc.validation_passed if tc.validation_passed is not None else "—",
                        "Committed": tc.committed,
                        "Rev": tc.committed_revision or "—",
                        "Approval Hold": tc.requires_human_approval,
                        "Duration (ms)": round(tc.duration_ms, 1),
                        "Error": tc.error or "—",
                    }
                    for tc in last_turn.trace.tool_calls
                ],
                width="stretch",
                hide_index=True,
            )


def render_generator_section(active_state: ScheduleState) -> None:
    """Render the complete timetable generator with its overwrite guard."""
    service: SchedulerService = st.session_state["zc_service"]
    execution_mode: AgentExecutionMode = st.session_state["zc_execution_mode"]
    allow_move_auth: bool = bool(st.session_state.get("zc_allow_move_others_authorized", False))

    st.markdown("#### Generate the timetable")
    st.caption(
        "Schedules all courses, labs and seminars together and checks every hard rule before "
        "saving. An existing timetable is never overwritten unless you authorize it below."
    )

    slot_opts = build_slot_options()
    slot_labels = dict(slot_opts)

    with st.form("zc_generate_timetable_form"):
        g_col1, g_col2 = st.columns(2)
        with g_col1:
            gen_reason = st.text_input(
                "Generation Reason",
                value=f"Complete {active_state.profile.name} timetable generation",
            )
            group_choices = {g.id: f"{g.name} (Size {g.size})" for g in active_state.groups}
            selected_groups = st.multiselect(
                "Target Student Sections (leave empty for ALL sections)",
                options=list(group_choices.keys()),
                format_func=lambda gid: group_choices.get(gid, gid),
            )
        with g_col2:
            st.info(
                f"Current schedule has **{len(active_state.assignments)}/{len(active_state.activities)}** "
                "activities assigned. For a clean zero-assignment start, open sidebar *Reset & demo data* "
                "and use *Clear to Unscheduled Catalog*, or check replacement authorization below to regenerate over existing placements."
            )
            # Safeguard #4: Never overwrite an assigned timetable without explicit authorization.
            replace_existing = st.checkbox(
                "Authorize replacing existing scheduled placements (replace_existing=True)",
                value=False,
            )

        with st.expander("Optional: Pin Mandatory Day / Start Slot for a Specific Activity"):
            act_choices = {"": "— None —"} | {
                a.id: f"{a.title} ({a.id})" for a in active_state.activities
            }
            pin_act_id = st.selectbox(
                "Activity to Pin",
                options=list(act_choices.keys()),
                format_func=lambda aid: act_choices[aid],
            )
            p_c1, p_c2 = st.columns(2)
            with p_c1:
                pin_days = st.multiselect(
                    "Mandatory Day(s)",
                    options=working_day_values(active_state.profile),
                )
            with p_c2:
                pin_slots = st.multiselect(
                    "Mandatory Start Slot(s)",
                    options=[s for s, _ in slot_opts],
                    format_func=lambda s: slot_labels[s],
                )

        gen_submit = st.form_submit_button("Generate Complete Timetable", type="primary")
        if gen_submit:
            reqs: list[ActivityTimeRequirement] = []
            if pin_act_id and (pin_days or pin_slots):
                reqs.append(
                    ActivityTimeRequirement(
                        activity_id=pin_act_id,
                        required_days=[DayOfWeek(d) for d in pin_days],
                        required_start_slots=list(pin_slots),
                    )
                )
            try:
                gen_req = GenerateTimetableRequest(
                    reason=gen_reason,
                    group_ids=selected_groups,
                    replace_existing=bool(replace_existing),
                    activity_requirements=reqs,
                )
                outcome = execute_ui_operation(
                    service,
                    service.generate_full_timetable,
                    gen_req,
                    execution_mode=execution_mode,
                    allow_move_others_authorized=allow_move_auth,
                    actor="human",
                )
                record_manual_outcome(outcome)
                st.rerun()
            except Exception as exc:
                st.error(f"Invalid generation request: {exc}")



def render_catalog_section(active_state: ScheduleState) -> None:
    """Render the read-only catalog of the active workspace."""
    st.caption("What the active workspace contains. This view is read-only.")
    cat_t1, cat_t2, cat_t3, cat_t4 = st.tabs(
        [
            f"Courses & Labs ({len(active_state.activities)})",
            f"Faculty ({len(active_state.people)})",
            f"Sections ({len(active_state.groups)})",
            f"Rooms & Equipment ({len(active_state.resources)})",
        ]
    )
    with cat_t1:
        st.dataframe(
            format_activity_summary_table(active_state),
            width="stretch",
            hide_index=True,
        )
    with cat_t2:
        st.dataframe(
            [
                {
                    "ID": p.id,
                    "Name": p.name,
                    "Role": p.role,
                    "Preferred Days": ", ".join(d.value for d in p.preferred_days) or "—",
                    "Availability Windows": "; ".join(
                        f"{w.day.value} {format_slot_time(w.start_slot)}-{format_slot_time(w.end_slot)}"
                        for w in p.availability
                    ),
                }
                for p in active_state.people
            ],
            width="stretch",
            hide_index=True,
        )
    with cat_t3:
        st.dataframe(
            [
                {
                    "Section ID": g.id,
                    "Section Name": g.name,
                    "Student Headcount": g.size,
                    "Operating Windows": len(g.availability),
                }
                for g in active_state.groups
            ],
            width="stretch",
            hide_index=True,
        )
    with cat_t4:
        st.dataframe(
            [
                {
                    "Resource ID": r.id,
                    "Name": r.name,
                    "Type": r.resource_type.value,
                    "Capacity": r.capacity,
                    "Operating Windows": len(r.operating_hours),
                }
                for r in active_state.resources
            ],
            width="stretch",
            hide_index=True,
        )


def render_manual_operations_tab(active_state: ScheduleState) -> None:
    """Render deterministic ADD, UPDATE, and REPAIR forms enforcing movement safety."""
    service: SchedulerService = st.session_state["zc_service"]
    execution_mode: AgentExecutionMode = st.session_state["zc_execution_mode"]
    allow_move_auth: bool = bool(st.session_state.get("zc_allow_move_others_authorized", False))

    slot_opts = build_slot_options()
    slot_labels = dict(slot_opts)
    people_map = {p.id: f"{p.name} ({p.role})" for p in active_state.people}
    group_map = {g.id: f"{g.name} (Size {g.size})" for g in active_state.groups}
    res_map = {r.id: f"{r.name} ({r.resource_type.value}, Cap {r.capacity})" for r in active_state.resources}
    room_types = [
        ResourceType.LECTURE_HALL.value,
        ResourceType.COMPUTER_LAB.value,
        ResourceType.SEMINAR_ROOM.value,
    ]
    equip_types = [
        ResourceType.PROJECTOR.value,
        ResourceType.MICROPHONE.value,
        ResourceType.PORTABLE_SPEAKER.value,
        ResourceType.COMPUTER_CART.value,
    ]

    st.caption(
        "Add, change or repair one class yourself. These forms use the same scheduler, safety "
        "checks and movement permissions as the AI assistant."
    )

    op_tab_add, op_tab_upd, op_tab_rep = st.tabs(
        ["ADD Activity", "UPDATE Activity", "REPAIR Disruption"]
    )

    # --- ADD FORM ---
    with op_tab_add:
        with st.form("zc_manual_add_form"):
            a1, a2 = st.columns(2)
            with a1:
                add_title = st.text_input("Course / Lab Title", placeholder="e.g., Data Analytics")
                add_person = st.selectbox(
                    "Instructor",
                    options=list(people_map.keys()),
                    format_func=lambda pid: people_map.get(pid, pid),
                )
                add_group = st.selectbox(
                    "Student Section",
                    options=list(group_map.keys()),
                    format_func=lambda gid: group_map.get(gid, gid),
                )
                add_duration = st.number_input(
                    "Duration (30-min slots; 2=60m, 3=90m, 4=120m)",
                    min_value=1,
                    max_value=20,
                    value=3,
                )
            with a2:
                add_room_type = st.selectbox("Required Room Type", options=room_types)
                add_equip_types = st.multiselect("Additional Portable Equipment", options=equip_types)
                add_req_days = st.multiselect(
                    "Hard Required Day(s) (Mandatory)",
                    options=working_day_values(active_state.profile),
                )
                add_req_slots = st.multiselect(
                    "Hard Required Start Slot(s) (Mandatory)",
                    options=[s for s, _ in slot_opts],
                    format_func=lambda s: slot_labels[s],
                )
                add_pref_days = st.multiselect(
                    "Soft Preferred Day(s)",
                    options=working_day_values(active_state.profile),
                )
                add_pref_res = st.multiselect(
                    "Soft Preferred Room(s)",
                    options=list(res_map.keys()),
                    format_func=lambda rid: res_map.get(rid, rid),
                )

            if st.form_submit_button("Run ADD Operation", type="primary"):
                try:
                    req = AddActivityRequest(
                        title=add_title.strip(),
                        person_id=add_person,
                        group_id=add_group,
                        duration_slots=int(add_duration),
                        required_resource_type=ResourceType(add_room_type),
                        additional_resource_types=[ResourceType(et) for et in add_equip_types],
                        required_days=[DayOfWeek(d) for d in add_req_days],
                        required_start_slots=list(add_req_slots),
                        preferred_days=[DayOfWeek(d) for d in add_pref_days],
                        preferred_resource_ids=list(add_pref_res),
                    )
                    outcome = execute_ui_operation(
                        service,
                        service.propose_add,
                        req,
                        execution_mode=execution_mode,
                        allow_move_others_authorized=allow_move_auth,
                        actor="human",
                    )
                    record_manual_outcome(outcome)
                    st.rerun()
                except Exception as exc:
                    st.error(f"Invalid ADD request: {exc}")

    # --- UPDATE FORM ---
    with op_tab_upd:
        if not active_state.activities:
            st.info("No activities exist in the catalog to update.")
        else:
            act_map = {a.id: f"{a.title} ({a.id})" for a in active_state.activities}
            with st.form("zc_manual_update_form"):
                target_act_id = st.selectbox(
                    "Target Activity",
                    options=list(act_map.keys()),
                    format_func=lambda aid: act_map.get(aid, aid),
                )
                u1, u2 = st.columns(2)
                with u1:
                    upd_title = st.text_input("New Title (leave blank to keep current)", value="")
                    upd_person = st.selectbox(
                        "New Instructor (optional)",
                        options=[""] + list(people_map.keys()),
                        format_func=lambda pid: "— Keep current —" if not pid else people_map[pid],
                    )
                    upd_duration = st.number_input(
                        "New Duration Slots (0 = keep current)",
                        min_value=0,
                        max_value=20,
                        value=0,
                    )
                    upd_room_type = st.selectbox(
                        "New Required Room Type (optional)",
                        options=[""] + room_types,
                        format_func=lambda rt: "— Keep current —" if not rt else rt,
                    )
                with u2:
                    upd_req_days = st.multiselect(
                        "Hard Required Day(s) (Mandatory)",
                        options=working_day_values(active_state.profile),
                    )
                    upd_req_slots = st.multiselect(
                        "Hard Required Start Slot(s) (Mandatory)",
                        options=[s for s, _ in slot_opts],
                        format_func=lambda s: slot_labels[s],
                    )
                    upd_pref_res = st.multiselect(
                        "Soft Preferred Room(s)",
                        options=list(res_map.keys()),
                        format_func=lambda rid: res_map.get(rid, rid),
                    )
                    upd_allow_move = st.checkbox(
                        "Allow solver to relocate other classes if needed (allow_move_others)",
                        value=False,
                    )

                if st.form_submit_button("Run UPDATE Operation", type="primary"):
                    try:
                        upd_kwargs: dict[str, Any] = {
                            "activity_id": target_act_id,
                            "allow_move_others": bool(upd_allow_move),
                        }
                        if upd_title.strip():
                            upd_kwargs["title"] = upd_title.strip()
                        if upd_person:
                            upd_kwargs["person_id"] = upd_person
                        if upd_duration > 0:
                            upd_kwargs["duration_slots"] = int(upd_duration)
                        if upd_room_type:
                            upd_kwargs["required_resource_type"] = ResourceType(upd_room_type)
                        if upd_req_days:
                            upd_kwargs["required_days"] = [DayOfWeek(d) for d in upd_req_days]
                        if upd_req_slots:
                            upd_kwargs["required_start_slots"] = list(upd_req_slots)
                        if upd_pref_res:
                            upd_kwargs["preferred_resource_ids"] = list(upd_pref_res)

                        req_u = UpdateActivityRequest(**upd_kwargs)
                        outcome = execute_ui_operation(
                            service,
                            service.propose_update,
                            req_u,
                            execution_mode=execution_mode,
                            allow_move_others_authorized=allow_move_auth,
                            actor="human",
                        )
                        record_manual_outcome(outcome)
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Invalid UPDATE request: {exc}")

    # --- REPAIR FORM ---
    with op_tab_rep:
        with st.form("zc_manual_repair_form"):
            rep_reason = st.text_input(
                "Disruption Reason",
                value="Faculty / room unavailability disruption",
            )
            r1, r2 = st.columns(2)
            with r1:
                disruption_kind = st.selectbox(
                    "Unavailable Entity Category",
                    options=["person", "resource", "group"],
                    format_func=lambda k: {
                        "person": "Faculty Member",
                        "resource": "Room / Equipment Resource",
                        "group": "Student Section",
                    }[k],
                )
                entity_options: list[tuple[str, str]] = (
                    [(f"person:{k}", f"Faculty: {v}") for k, v in people_map.items()]
                    + [(f"resource:{k}", f"Resource: {v}") for k, v in res_map.items()]
                    + [(f"group:{k}", f"Section: {v}") for k, v in group_map.items()]
                )
                entity_labels = dict(entity_options)
                chosen_entity = st.selectbox(
                    "Target Entity (match category or pick directly)",
                    options=[k for k, _ in entity_options],
                    format_func=lambda k: entity_labels[k],
                )
            with r2:
                rep_day = st.selectbox(
                    "Unavailable Day",
                    options=working_day_values(active_state.profile),
                    format_func=lambda dv: f"{dv} ({DAY_DISPLAY_NAMES[DayOfWeek(dv)]})",
                )
                s_c1, s_c2 = st.columns(2)
                with s_c1:
                    rep_start = st.selectbox(
                        "Start Slot (Inclusive)",
                        options=[s for s, _ in slot_opts],
                        index=0,
                        format_func=lambda s: slot_labels[s],
                    )
                with s_c2:
                    end_opts = [(s, f"Slot {s:02d} ({format_slot_time(s)})") for s in range(1, 21)]
                    end_labels = dict(end_opts)
                    rep_end = st.selectbox(
                        "End Slot (Exclusive)",
                        options=[s for s, _ in end_opts],
                        index=8,
                        format_func=lambda s: end_labels[s],
                    )
                rep_allow_move = st.checkbox(
                    "Allow solver to move unaffected classes if needed (allow_move_others)",
                    value=False,
                )

            if st.form_submit_button("Run REPAIR Operation", type="primary"):
                try:
                    ent_cat, ent_id = chosen_entity.split(":", 1)
                    # Allow chosen_entity prefix to govern category cleanly while respecting dropdown.
                    effective_cat = ent_cat or disruption_kind
                    unavail_entry = EntityUnavailability(
                        entity_id=ent_id,
                        windows=[
                            TimeWindow(
                                day=DayOfWeek(rep_day),
                                start_slot=int(rep_start),
                                end_slot=int(rep_end),
                            )
                        ],
                    )
                    rep_kwargs: dict[str, Any] = {
                        "reason": rep_reason,
                        "allow_move_others": bool(rep_allow_move),
                    }
                    if effective_cat == "person":
                        rep_kwargs["unavailable_people"] = [unavail_entry]
                    elif effective_cat == "resource":
                        rep_kwargs["unavailable_resources"] = [unavail_entry]
                    else:
                        rep_kwargs["unavailable_groups"] = [unavail_entry]

                    req_r = RepairScheduleRequest(**rep_kwargs)
                    outcome = execute_ui_operation(
                        service,
                        service.propose_repair,
                        req_r,
                        execution_mode=execution_mode,
                        allow_move_others_authorized=allow_move_auth,
                        actor="human",
                    )
                    record_manual_outcome(outcome)
                    st.rerun()
                except Exception as exc:
                    st.error(f"Invalid REPAIR request: {exc}")


def render_history_and_export_tab(active_state: ScheduleState) -> None:
    """Render the immutable revision audit log plus CSV, HTML, ICS, and XLSX exports."""
    repo: LocalJsonRepository = st.session_state["zc_repository"]
    history_entries = repo.list_history()

    st.markdown("#### Export")
    st.caption("Download the saved timetable. The printable page includes every configured break.")

    csv_payload = export_timetable_csv(active_state)
    html_payload = export_printable_timetable_html(active_state)
    ics_payload = export_timetable_ics(active_state)
    xlsx_payload = export_timetable_xlsx(active_state)

    e_col1, e_col2 = st.columns(2)
    with e_col1:
        st.download_button(
            label=f"Download Active Timetable CSV (Rev #{active_state.revision_number})",
            data=csv_payload,
            file_name=f"zeroclash_timetable_rev_{active_state.revision_number}.csv",
            mime="text/csv",
            key="tab4_download_csv",
            type="primary",
            width="stretch",
        )
    with e_col2:
        st.download_button(
            label=f"Download Printable Timetable HTML (Rev #{active_state.revision_number})",
            data=html_payload,
            file_name=f"zeroclash_printable_rev_{active_state.revision_number}.html",
            mime="text/html",
            key="tab4_download_html",
            width="stretch",
        )

    e_col3, e_col4 = st.columns(2)
    with e_col3:
        st.download_button(
            label=f"Download iCalendar (.ics) (Rev #{active_state.revision_number})",
            data=ics_payload,
            file_name=f"zeroclash_timetable_rev_{active_state.revision_number}.ics",
            mime="text/calendar",
            key="tab4_download_ics",
            width="stretch",
        )
    with e_col4:
        st.download_button(
            label=f"Download Excel (.xlsx) (Rev #{active_state.revision_number})",
            data=xlsx_payload,
            file_name=f"zeroclash_timetable_rev_{active_state.revision_number}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            key="tab4_download_xlsx",
            width="stretch",
        )

    st.divider()
    st.markdown(f"#### Revision & Audit History ({len(history_entries)} entries)")
    rows = format_history_rows(history_entries, timezone_name=active_state.timezone)
    if not rows:
        st.info("No revision history entries recorded yet.")
    else:
        st.dataframe(rows, width="stretch", hide_index=True)


def _render_operations_settings_note() -> None:
    """State the current approval and movement settings in plain words."""
    mode: AgentExecutionMode = st.session_state["zc_execution_mode"]
    approval = (
        "changes that pass every check and stay within your permissions are saved automatically"
        if mode == "autonomous"
        else "every change waits for your approval"
    )
    movement = (
        "allowed"
        if st.session_state.get("zc_allow_move_others_authorized", False)
        else "not allowed without your approval"
    )
    st.info(
        f"**Current settings:** {approval}. Moving unrelated classes is {movement}. "
        "Change these in the sidebar."
    )


def _is_recovery_option(proposal: ScheduleProposal | None) -> bool:
    """True when the proposal is one of the options listed in the open recovery result."""
    plan = st.session_state.get("zc_recovery_plan")
    return (
        proposal is not None
        and plan is not None
        and any(o.proposal_id == proposal.proposal_id for o in plan.alternatives)
    )


def render_main_workspace(
    active_state: ScheduleState,
    diagnostic: DiagnosticSummary,
    pending_proposal: ScheduleProposal | None,
) -> None:
    """Render the header, notifications, pending approval, and the four main sections."""
    render_top_header_bar(active_state)
    _render_status_banner()
    # Above the sections so a held change is visible wherever the request came from.
    # Recovery options are reviewed on their own cards in Operations, so promoting one of
    # them here would offer to commit an arbitrary option; its preview stays with the grid.
    recovery_preview = _is_recovery_option(pending_proposal)
    held_proposal = None if recovery_preview else pending_proposal
    render_staged_proposal_banner(active_state, held_proposal)

    # Keyed, stateful tabs let onboarding buttons open a section and step.
    overview, setup, timetable, operations = st.tabs(
        list(MAIN_TABS), key=MAIN_TABS_KEY, on_change="rerun"
    )
    with overview:
        render_overview_tab(
            active_state, diagnostic, held_proposal, has_recovery_options=recovery_preview
        )
    with setup:
        render_starter_row(active_state)
        st.caption(
            "Follow the steps in order. Steps 1-3 edit a draft; nothing changes until you "
            "create the workspace in step 4."
        )
        st.markdown(
            render_step_progress_html(
                st.session_state.get("zc_workspace_draft") or empty_draft(),
                st.session_state.get(SETUP_TABS_KEY, SETUP_STEPS[0]),
            ),
            unsafe_allow_html=True,
        )
        institution, sections, resources, review = st.tabs(
            list(SETUP_STEPS), key=SETUP_TABS_KEY, on_change="rerun"
        )
        with institution:
            render_institution_setup_tab(active_state)
        with sections:
            render_academic_structure_tab(active_state)
        with resources:
            render_faculty_resources_tab(active_state)
        with review:
            render_review_and_create_section(active_state)
    with timetable:
        week, generate, catalog, history = st.tabs(
            ["Weekly View", "Generate", "Catalog", "History & Export"]
        )
        with week:
            if recovery_preview:
                st.caption(
                    "Previewing one recovery option. Compare all options in Operations."
                )
                render_staged_proposal_banner(active_state, pending_proposal)
            render_timetable_workspace_tab(active_state, diagnostic, pending_proposal)
        with generate:
            render_generator_section(active_state)
        with catalog:
            render_catalog_section(active_state)
        with history:
            render_history_and_export_tab(active_state)
    with operations:
        _render_operations_settings_note()
        incident, manual = st.tabs(["Report an Incident", "Manual Changes"])
        with incident:
            render_live_operations_section(active_state)
        with manual:
            render_manual_operations_tab(active_state)
