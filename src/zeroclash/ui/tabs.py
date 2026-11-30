"""Four main workspace tabs, staged proposal banner, weekly timetable grid, and Co-Pilot trace strip."""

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
    render_ai_builder_section,
    render_faculty_resources_tab,
    render_institution_setup_tab,
    render_live_operations_section,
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
    DiagnosticSummary,
    TimetableCardView,
    build_slot_options,
    build_timetable_grid,
    execute_ui_operation,
    export_printable_timetable_html,
    export_timetable_csv,
    format_activity_summary_table,
    format_history_rows,
    format_karachi_timestamp,
    format_trace_badges,
    working_day_values,
    working_week_label,
)


def render_top_header_bar(active_state: ScheduleState) -> None:
    """Render the active institution header, session call counter, and CSV export."""
    agent_session: AgentSessionState = st.session_state["zc_agent_session"]
    updated_str = format_karachi_timestamp(active_state.timezone, active_state.updated_at)

    h_left, h_mid, h_right = st.columns([3.2, 1.4, 1.1])
    with h_left:
        st.markdown(f"#### {active_state.profile.name}")
        st.caption(
            f"{active_state.profile.institution_type.value.title()} · "
            f"Active Revision **#{active_state.revision_number}** · "
            f"Timezone `{active_state.timezone}` · Last Updated `{updated_str}`"
        )
    with h_mid:
        st.markdown(
            f'<div style="padding-top:0.45rem;">'
            f'<span class="zc-pill zc-pill-slate">Session API Budget: '
            f"{agent_session.api_calls_used}/{agent_session.max_api_calls} calls</span>"
            f"</div>",
            unsafe_allow_html=True,
        )
    with h_right:
        csv_data = export_timetable_csv(active_state)
        st.download_button(
            label="Export Timetable CSV",
            data=csv_data,
            file_name=f"zeroclash_timetable_rev_{active_state.revision_number}.csv",
            mime="text/csv",
            key="hdr_download_csv",
            width="stretch",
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

    st.markdown(
        f"""
        <div class="zc-staged-banner">
            <div style="margin-bottom:0.35rem;">
                <span class="zc-staged-tag">PROPOSAL STAGED</span>
                <strong>Base: Rev #{pending_proposal.base_revision} &rarr; Staging: Rev #{next_rev}</strong>
                &nbsp;&middot;&nbsp;
                <span class="zc-pill zc-pill-amber">OP: {esc(pending_proposal.operation.value)}</span>
                &nbsp;
                <span class="zc-pill zc-pill-green">Solver: {esc(pending_proposal.solver_status)} ({pending_proposal.solve_time_ms:.0f}ms)</span>
                &nbsp;
                <span class="zc-pill zc-pill-blue">Validator: {esc(val_label)}</span>
            </div>
            <div style="font-size:0.9rem;color:#0F172A;margin-top:0.25rem;">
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


def _render_card_html(card: TimetableCardView) -> str:
    esc = html.escape
    if card.kind == "jummah":
        return (
            f'<div class="zc-jummah-card">'
            f'<div class="zc-jummah-title">{esc(card.title)}</div>'
            f'<div style="font-size:0.74rem;margin-bottom:0.15rem;">{esc(card.time_range)} &middot; Mandatory Lockout</div>'
            f'<div class="zc-jummah-sub">{esc(card.badge_text)}</div>'
            f"</div>"
        )

    grp_upper = card.group_name.upper()
    if "4A" in grp_upper:
        border_cls = "zc-session-card-bscs4a"
        grp_cls = "zc-group-badge zc-group-badge-4a"
    elif "6A" in grp_upper:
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
        "#92400E"
        if card.badge_tone == "amber"
        else ("#64748B" if card.badge_tone == "slate" else "#15803D")
    )

    instructor_text = esc(card.person_name)
    if card.co_person_names:
        instructor_text += " + " + ", ".join(esc(n) for n in card.co_person_names)

    return (
        f'<div class="{card_cls}">'
        f'<div class="zc-card-top">'
        f'<span class="{grp_cls}">{esc(card.group_name)}</span>'
        f'<span style="color:#64748B;font-weight:600;">{esc(card.time_range)}</span>'
        f"</div>"
        f'<div class="zc-card-title">{esc(card.title)}</div>'
        f'<div class="zc-card-person">{instructor_text}</div>'
        f'<div class="zc-card-footer">'
        f'<span>{esc(card.resource_name)}{equip_suffix}</span>'
        f'<span style="color:{badge_color};font-weight:700;">{esc(card.badge_text)}</span>'
        f"</div>"
        f"</div>"
    )


def render_timetable_workspace_tab(
    active_state: ScheduleState,
    diagnostic: DiagnosticSummary,
    pending_proposal: ScheduleProposal | None,
) -> None:
    """Render Tab 1: Filters, Diagnostic bar, Staged Banner, Weekly Grid, and Co-Pilot Trace Strip."""
    esc = html.escape

    # 1. Filter & Diagnostic Control Row
    view_options: list[tuple[str, str]] = [("ALL", "View: All Department")]
    for g in active_state.groups:
        view_options.append((f"GROUP:{g.id}", f"Section: {g.name} (Size {g.size})"))
    for p in active_state.people:
        view_options.append((f"PERSON:{p.id}", f"Faculty: {p.name} ({p.role})"))
    for r in active_state.resources:
        view_options.append((f"RESOURCE:{r.id}", f"Resource: {r.name} (Cap {r.capacity})"))

    f_col1, f_col2, f_col3, f_col4 = st.columns([2.1, 1.2, 2.0, 1.1])
    with f_col1:
        selected_view = st.selectbox(
            "Filter View",
            options=[opt[0] for opt in view_options],
            format_func=lambda k: dict(view_options).get(k, k),
            key="zc_timetable_view_filter",
            label_visibility="collapsed",
        )
    with f_col2:
        cap_options = [0, 25, 35, 50, 80]
        min_cap = st.selectbox(
            "Min Room Capacity",
            options=cap_options,
            format_func=lambda c: "Capacity: Any" if c == 0 else f"Cap >= {c}",
            key="zc_timetable_min_cap",
            label_visibility="collapsed",
        )
    with f_col3:
        # A workspace switch can leave days selected that the new institution lacks.
        allowed_days = working_day_values(active_state.profile)
        stored_days = st.session_state.get("zc_timetable_days")
        if stored_days is not None and not set(stored_days) <= set(allowed_days):
            del st.session_state["zc_timetable_days"]
        selected_day_vals = st.multiselect(
            "Academic Days",
            options=working_day_values(active_state.profile),
            default=working_day_values(active_state.profile),
            key="zc_timetable_days",
            label_visibility="collapsed",
            placeholder=f"All Days ({working_week_label(active_state.profile)})",
        )
    with f_col4:
        if st.button("Run Diagnostic", key="btn_run_diagnostic", width="stretch"):
            diagnostic = trigger_diagnostic()

    # Diagnostic summary pills row
    diag_pill_cls = f"zc-pill zc-pill-{diagnostic.status_tone}"
    last_turn: AgentTurnResult | None = st.session_state.get("zc_last_turn_result")
    solver_pill_html = ""
    if last_turn is not None and last_turn.trace.solver_statuses:
        latest_solver = last_turn.trace.solver_statuses[-1]
        solver_pill_html = (
            f'<span class="zc-pill zc-pill-green">'
            f"OR-Tools CP-SAT: {esc(latest_solver)} ({last_turn.trace.total_duration_ms:.0f}ms)"
            f"</span> &nbsp;"
        )

    st.markdown(
        f'<div style="margin-bottom:0.65rem;">'
        f"{solver_pill_html}"
        f'<span class="{diag_pill_cls}">Deterministic Validator: {esc(diagnostic.status_label)}</span>'
        f' &nbsp;<span class="zc-pill zc-pill-slate">'
        f"{len(diagnostic.validation_result.checked_constraints)} Invariants Checked</span>"
        f"</div>",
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

    # 2. Staged Proposal Banner (Amber card when PENDING proposal exists)
    render_staged_proposal_banner(active_state, pending_proposal)

    # 3. Weekly Timetable Grid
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

    day_cols = st.columns(len(grid_columns))
    for col_widget, col_view in zip(day_cols, grid_columns):
        with col_widget:
            staged_note = (
                f" &middot; <strong style='color:#B45309;'>+{col_view.staged_count} Staged</strong>"
                if col_view.staged_count > 0
                else ""
            )
            jummah_note = "".join(
                f" &middot; {esc(brk.name)}"
                for brk in active_state.profile.breaks_for_day(col_view.day)
            )
            st.markdown(
                f'<div class="zc-day-header">'
                f'<div class="zc-day-title">{esc(col_view.day_name)}</div>'
                f'<div class="zc-day-meta">{col_view.session_count} Sessions{staged_note}{jummah_note}</div>'
                f"</div>",
                unsafe_allow_html=True,
            )
            non_jummah = [c for c in col_view.cards if c.kind != "jummah"]
            for card in col_view.cards:
                st.markdown(_render_card_html(card), unsafe_allow_html=True)
            if not non_jummah:
                st.caption("No classes scheduled in current filter.")

    # 4. Dark-Navy ZeroClash Autonomous Co-Pilot & Execution Trace Strip
    render_copilot_section()


def render_copilot_section() -> None:
    """Render the dark-navy Co-Pilot banner, real execution trace strip, plain chat, and prompt input."""
    esc = html.escape
    settings: Settings = st.session_state["zc_settings"]
    readiness = check_client_readiness(settings)
    mode: AgentExecutionMode = st.session_state["zc_execution_mode"]
    last_turn: AgentTurnResult | None = st.session_state.get("zc_last_turn_result")

    ready_chip_cls = "zc-trace-chip zc-trace-chip-ok" if readiness.ready else "zc-trace-chip zc-trace-chip-warn"
    ready_text = (
        f"READY ({readiness.model_name})"
        if readiness.ready
        else "API KEY MISSING (Manual Forms Active)"
    )

    trace_chips_html = ""
    if last_turn is not None:
        tb = format_trace_badges(last_turn)
        act_cls = f"zc-trace-chip zc-trace-chip-{tb['action_tone']}"
        val_cls = (
            "zc-trace-chip zc-trace-chip-ok"
            if tb["validator_text"].startswith("PASS")
            else (
                "zc-trace-chip zc-trace-chip-err"
                if tb["validator_text"].startswith("FAIL")
                else "zc-trace-chip"
            )
        )
        partial_chip = (
            '<span class="zc-trace-chip zc-trace-chip-warn">Partial Completion: True</span>'
            if tb["partial_completion"]
            else ""
        )
        trace_chips_html = (
            f'<div class="zc-trace-row">'
            f'<span class="zc-trace-chip zc-trace-chip-ok">OR-Tools Solver: {esc(tb["solver_text"])}</span>'
            f'<span class="{val_cls}">Deterministic Validator: {esc(tb["validator_text"])}</span>'
            f'<span class="{act_cls}">Action: {esc(tb["action_text"])}</span>'
            f'<span class="zc-trace-chip">Model: {esc(tb["model_label"])}</span>'
            f'<span class="zc-trace-chip">Tools: {tb["tool_call_count"]} &middot; {tb["duration_ms"]}ms</span>'
            f"{partial_chip}"
            f"</div>"
        )

    st.markdown(
        f"""
        <div class="zc-copilot-banner">
            <div class="zc-copilot-header">
                <div>
                    <div class="zc-copilot-title">ZeroClash Autonomous Co-Pilot</div>
                    <div class="zc-copilot-sub">
                        CP-SAT Multi-Constraint Scheduler &middot; English &amp; Roman Urdu &middot; Mode: {esc(mode.upper())}
                    </div>
                </div>
                <div>
                    <span class="{ready_chip_cls}">{esc(ready_text)}</span>
                </div>
            </div>
            {trace_chips_html}
        </div>
        """,
        unsafe_allow_html=True,
    )

    if last_turn is not None:
        with st.expander(
            f"Agent Execution Trace ({last_turn.trace.tool_call_count} tool call(s), "
            f"mode={last_turn.execution_mode}, rounds={last_turn.trace.model_round_count})"
        ):
            t_meta = {
                "execution_mode": last_turn.execution_mode,
                "status": last_turn.status,
                "model_name": last_turn.trace.model_name,
                "succeeded_model_name": last_turn.trace.succeeded_model_name,
                "used_fallback_model": last_turn.trace.used_fallback_model,
                "interaction_mode": last_turn.trace.interaction_mode,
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
            st.json(t_meta)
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

    # Render conversation messages plainly (never gating UI behavior on clarification_needed).
    messages: list[dict[str, str]] = st.session_state.get("zc_chat_messages", [])
    if messages:
        with st.container(border=True):
            for msg in messages[-8:]:
                with st.chat_message(msg["role"]):
                    st.write(msg["content"])

    with st.form("zc_copilot_prompt_form", clear_on_submit=True):
        p_col1, p_col2 = st.columns([4.5, 1.1])
        with p_col1:
            prompt_input = st.text_input(
                "Scheduling Instruction",
                placeholder=(
                    'Instruct ZeroClash in English or Roman Urdu (e.g., "Add a lab for one '
                    'section on Tuesday" or "Sir Bilal Wednesday ko available nahi hain...")'
                ),
                label_visibility="collapsed",
                key="zc_copilot_text_input",
            )
        with p_col2:
            submitted = st.form_submit_button(
                "Execute Instruction",
                type="primary",
                width="stretch",
            )
        if submitted and prompt_input.strip():
            with st.spinner("Running ZeroClash agent, OR-Tools solver, and deterministic validator..."):
                dispatch_agent_prompt(prompt_input)
            st.rerun()


def render_generator_and_catalog_tab(active_state: ScheduleState) -> None:
    """Render Tab 2: Complete Timetable Generator (with overwrite guard) & Real BSCS Catalog."""
    service: SchedulerService = st.session_state["zc_service"]
    execution_mode: AgentExecutionMode = st.session_state["zc_execution_mode"]
    allow_move_auth: bool = bool(st.session_state.get("zc_allow_move_others_authorized", False))

    st.markdown("#### Complete Timetable Generator (`OperationType.GENERATE`)")
    st.caption(
        "Solves all required department courses, labs, and seminars together in a single OR-Tools CP-SAT "
        "optimization and independently validates every hard constraint before committing. Existing assigned "
        "timetables are never overwritten unless explicitly authorized below."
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
                "activities assigned. Use sidebar *Clear to Unscheduled Catalog* for a clean zero-assignment "
                "start, or check replacement authorization below to regenerate over existing placements."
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

    st.divider()
    st.markdown("#### Academic Catalog (Read-Only Live State)")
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
    """Render Tab 3: Deterministic ADD, UPDATE, and REPAIR forms enforcing movement safety."""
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
        f"Active Mode: **{execution_mode.upper()}** · "
        f"Unrelated Movement Authorized: **{allow_move_auth}**. "
        "All manual forms validate via Pydantic, solve with OR-Tools CP-SAT, check every hard invariant, "
        "and enforce identical movement-authorization rules as the autonomous agent."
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
    """Render Tab 4: Immutable Revision Audit Log + Real CSV & Printable HTML Exports."""
    repo: LocalJsonRepository = st.session_state["zc_repository"]
    history_entries = repo.list_history()

    st.markdown("#### Schedule Export Center")
    st.caption(
        "Export the committed active schedule using verified local formatters (stdlib CSV and "
        "self-contained printable HTML including every configured break)."
    )

    csv_payload = export_timetable_csv(active_state)
    html_payload = export_printable_timetable_html(active_state)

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

    st.divider()
    st.markdown(f"#### Revision & Audit History ({len(history_entries)} entries)")
    rows = format_history_rows(history_entries, timezone_name=active_state.timezone)
    if not rows:
        st.info("No revision history entries recorded yet.")
    else:
        st.dataframe(rows, width="stretch", hide_index=True)


def render_main_workspace(
    active_state: ScheduleState,
    diagnostic: DiagnosticSummary,
    pending_proposal: ScheduleProposal | None,
) -> None:
    """Render the header, status notifications, and the seven workspace sections."""
    render_top_header_bar(active_state)
    _render_status_banner()

    setup, structure, faculty, builder, workspace, live, history = st.tabs(
        [
            "Institution Setup",
            "Academic Structure",
            "Faculty & Resources",
            "AI Timetable Builder",
            "Timetable Workspace",
            "Live Operations",
            "History & Export",
        ]
    )
    with setup:
        render_institution_setup_tab(active_state)
    with structure:
        render_academic_structure_tab(active_state)
    with faculty:
        render_faculty_resources_tab(active_state)
    with builder:
        render_ai_builder_section(active_state)
        render_generator_and_catalog_tab(active_state)
    with workspace:
        render_timetable_workspace_tab(active_state, diagnostic, pending_proposal)
    with live:
        render_live_operations_section(active_state)
        st.divider()
        st.markdown("#### Manual Operations")
        render_manual_operations_tab(active_state)
    with history:
        render_history_and_export_tab(active_state)
