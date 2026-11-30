"""College and university screens: setup, structure, faculty, AI builder, live operations.

Every button here calls the same SchedulerService or agent runtime used elsewhere.
Form logic lives in `workspace_draft`, so it can be tested without Streamlit.
"""

from typing import Any

import streamlit as st

from zeroclash.agent import check_client_readiness
from zeroclash.config import AgentExecutionMode, Settings
from zeroclash.domain import (
    DAY_ORDER,
    AddActivityRequest,
    CatalogAdditionsRequest,
    DayOfWeek,
    DraftPersonRequest,
    EntityUnavailability,
    InstitutionType,
    RepairScheduleRequest,
    ResourceType,
    ScheduleState,
    TimeWindow,
    ZeroClashError,
    slot_to_clock,
)
from zeroclash.services import SchedulerService
from zeroclash.ui import workspace_draft as wd
from zeroclash.ui.state import (
    approve_staged_proposal,
    dispatch_agent_prompt,
    record_manual_outcome,
)
from zeroclash.ui.view_models import (
    execute_ui_operation,
    run_schedule_diagnostic,
    working_day_values,
)
from zeroclash.validator import analyze_timetable_feasibility

ROOM_TYPES: tuple[str, ...] = (
    ResourceType.LECTURE_HALL.value,
    ResourceType.COMPUTER_LAB.value,
    ResourceType.SEMINAR_ROOM.value,
)
EQUIPMENT_TYPES: tuple[str, ...] = (
    ResourceType.PROJECTOR.value,
    ResourceType.MICROPHONE.value,
    ResourceType.PORTABLE_SPEAKER.value,
    ResourceType.COMPUTER_CART.value,
)
START_SLOTS: tuple[int, ...] = tuple(range(0, 20))
END_SLOTS: tuple[int, ...] = tuple(range(1, 21))

INCIDENT_TEACHER = "Instructor absent"
INCIDENT_ROOM = "Room unavailable"
INCIDENT_EQUIPMENT = "Equipment unavailable"
INCIDENT_EXTRA_CLASS = "New additional class"
INCIDENT_GUEST = "Guest lecture / workshop"
INCIDENT_CONFLICT = "Existing timetable conflict"
INCIDENT_TYPES: tuple[str, ...] = (
    INCIDENT_TEACHER,
    INCIDENT_ROOM,
    INCIDENT_EQUIPMENT,
    INCIDENT_EXTRA_CLASS,
    INCIDENT_GUEST,
    INCIDENT_CONFLICT,
)


def _draft() -> dict[str, Any]:
    """Return this browser session's workspace draft."""
    if "zc_workspace_draft" not in st.session_state:
        st.session_state["zc_workspace_draft"] = wd.empty_draft()
    return st.session_state["zc_workspace_draft"]


def _draft_days() -> list[str]:
    """Return the working days of the drafted profile, or every day before one exists."""
    profile = _draft()["profile"]
    return list(profile["working_days"]) if profile else [d.value for d in DAY_ORDER]


def _flash(level: str, message: str) -> None:
    """Show a message on the next rerun."""
    st.session_state["zc_status_banner"] = (level, message)


def _availability_inputs(prefix: str, label: str) -> dict[str, Any]:
    """Render the shared availability inputs and return the raw form values."""
    use_hours = st.checkbox(
        f"{label}: use the institution's standard hours", key=f"{prefix}_std"
    )
    days = st.multiselect(f"{label}: or specific days", _draft_days(), key=f"{prefix}_days")
    col_a, col_b = st.columns(2)
    with col_a:
        start = st.selectbox(
            "From", START_SLOTS, index=0, format_func=slot_to_clock, key=f"{prefix}_from"
        )
    with col_b:
        end = st.selectbox(
            "Until", END_SLOTS, index=15, format_func=slot_to_clock, key=f"{prefix}_to"
        )
    return {
        "use_institution_hours": use_hours,
        "days": days,
        "start_slot": start,
        "end_slot": end,
    }


def _draft_table(collection: str, rows: list[dict[str, Any]]) -> None:
    """Show a drafted collection with a control for removing one entry."""
    if not rows:
        st.caption("Nothing added yet.")
        return
    st.dataframe(rows, width="stretch", hide_index=True)
    draft = _draft()
    labels = {
        item["ref"]: item.get("name") or f"{item.get('subject')} ({item['ref']})"
        for item in draft[collection]
    }
    col_a, col_b = st.columns([3, 1])
    with col_a:
        target = st.selectbox(
            "Entry to remove",
            list(labels),
            format_func=lambda ref: labels.get(ref, ref),
            key=f"zc_remove_{collection}",
        )
    with col_b:
        if st.button("Remove entry", key=f"btn_remove_{collection}"):
            try:
                wd.remove_entry(draft, collection, target)
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))


# ------------------------------------------------------------------ 1. setup


def render_institution_setup_tab(active_state: ScheduleState) -> None:
    """Institution type, name, week, hours, period length, and breaks."""
    st.markdown("#### Institution Setup")
    st.info(f"**Active workspace:** {active_state.profile.describe()}")
    st.caption(
        "This tab edits a DRAFT. Nothing changes until you create the workspace in "
        "AI Timetable Builder. One institution is active at a time (not multi-tenant)."
    )

    col_a, col_b = st.columns(2)
    with col_a:
        if st.button("Start a new empty draft", key="btn_new_draft"):
            st.session_state["zc_workspace_draft"] = wd.empty_draft()
            _flash("info", "Started an empty draft. The active workspace is unchanged.")
            st.rerun()
    with col_b:
        if st.button("Load active workspace into draft", key="btn_load_draft"):
            try:
                st.session_state["zc_workspace_draft"] = wd.draft_from_state(active_state)
                _flash("info", "Loaded the active workspace into the draft for editing.")
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))

    with st.form("zc_profile_form"):
        institution_type = st.radio(
            "Institution Type",
            [InstitutionType.COLLEGE.value, InstitutionType.UNIVERSITY.value],
            format_func=str.title,
            horizontal=True,
            key="zc_inst_type",
        )
        name = st.text_input("Institution Name", key="zc_inst_name")
        timezone = st.text_input("Timezone (IANA)", value="Asia/Karachi", key="zc_inst_tz")
        days = st.multiselect(
            "Working Days",
            [d.value for d in DAY_ORDER],
            default=["MON", "TUE", "WED", "THU", "FRI"],
            key="zc_inst_days",
        )
        c1, c2, c3 = st.columns(3)
        with c1:
            opens = st.selectbox(
                "Opens", START_SLOTS, index=0, format_func=slot_to_clock, key="zc_inst_open"
            )
        with c2:
            closes = st.selectbox(
                "Closes", END_SLOTS, index=19, format_func=slot_to_clock, key="zc_inst_close"
            )
        with c3:
            period = st.selectbox(
                "Default Period",
                [1, 2, 3, 4],
                index=1,
                format_func=lambda s: f"{s * 30} minutes",
                key="zc_inst_period",
            )
        st.caption("The time grid is fixed: half-hour slots from 08:00 to 18:00.")
        jummah = st.checkbox(
            "Friday Jummah prayer break (13:00-14:30)", value=True, key="zc_inst_jummah"
        )
        st.markdown("**Optional additional break**")
        break_name = st.text_input("Break Name", key="zc_break_name")
        break_days = st.multiselect(
            "Break Days", [d.value for d in DAY_ORDER], key="zc_break_days"
        )
        b1, b2 = st.columns(2)
        with b1:
            break_start = st.selectbox(
                "Break From", START_SLOTS, index=8, format_func=slot_to_clock, key="zc_break_from"
            )
        with b2:
            break_end = st.selectbox(
                "Break Until", END_SLOTS, index=8, format_func=slot_to_clock, key="zc_break_to"
            )
        if st.form_submit_button("Save Institution Profile", type="primary"):
            try:
                _draft()["profile"] = wd.make_profile(
                    name=name,
                    institution_type=institution_type,
                    timezone=timezone,
                    working_days=days,
                    day_start_slot=opens,
                    day_end_slot=closes,
                    default_period_slots=period,
                    include_jummah=jummah,
                    custom_break_name=break_name,
                    custom_break_days=break_days,
                    custom_break_start=break_start,
                    custom_break_end=break_end,
                )
                _flash("success", f"Saved draft profile for '{name.strip()}'.")
                st.rerun()
            except ValueError as exc:
                st.error(f"Profile not saved: {exc}")

    profile = _draft()["profile"]
    if profile:
        st.success(
            f"Draft profile: {profile['name']} ({profile['institution_type']}), "
            f"{'/'.join(profile['working_days'])}, {len(profile['breaks'])} break(s)."
        )


# ------------------------------------------------------------------ 2. structure


def _choice_with_custom(label: str, options: tuple[str, ...], key: str) -> str:
    """A select box with a free-text override for custom programs, levels, or sections."""
    picked = st.selectbox(label, [*options, wd.CUSTOM_CHOICE], key=key)
    custom = st.text_input(f"Custom {label.lower()}", key=f"{key}_custom")
    if custom.strip():
        return custom.strip()
    return "" if picked == wd.CUSTOM_CHOICE else picked


def render_academic_structure_tab(active_state: ScheduleState) -> None:
    """College years and streams, or university departments, programs, and semesters."""
    st.markdown("#### Academic Structure")
    profile = _draft()["profile"]
    kind = profile["institution_type"] if profile else active_state.profile.institution_type.value
    is_college = kind == InstitutionType.COLLEGE.value
    st.caption(
        "College: year, stream and section." if is_college
        else "University: department, program, semester and section."
    )

    with st.form("zc_group_form", clear_on_submit=False):
        c1, c2 = st.columns(2)
        with c1:
            department = "" if is_college else st.text_input("Department", key="zc_grp_dept")
            program = (
                _choice_with_custom("Program / Stream", wd.COLLEGE_PROGRAMS, "zc_grp_prog")
                if is_college
                else st.text_input("Program (e.g. BSCS, BBA)", key="zc_grp_prog_text")
            )
            level = _choice_with_custom(
                "Academic Year" if is_college else "Semester",
                wd.COLLEGE_LEVELS if is_college else wd.UNIVERSITY_LEVELS,
                "zc_grp_level",
            )
        with c2:
            section = _choice_with_custom("Section", wd.SECTION_LABELS, "zc_grp_section")
            size = st.number_input("Student Count", 0, 500, 0, key="zc_grp_size")
            name = st.text_input("Section Name (blank = automatic)", key="zc_grp_name")
        availability = _availability_inputs("zc_grp_av", "Section availability")
        if st.form_submit_button("Add Section", type="primary"):
            try:
                wd.add_group(
                    _draft(),
                    name=name,
                    size=int(size),
                    department=department,
                    program=program,
                    academic_level=level,
                    section=section,
                    availability=wd.availability_fields(**availability),
                )
                _flash("success", "Section added to the draft.")
                st.rerun()
            except ValueError as exc:
                st.error(f"Section not added: {exc}")

    _draft_table(
        "groups",
        [
            {
                "Section": g["name"],
                "Students": g["size"],
                "Department": g["department"],
                "Program/Stream": g["program"],
                "Year/Semester": g["academic_level"],
                "Section Label": g["section"],
            }
            for g in _draft()["groups"]
        ],
    )
    st.divider()
    st.markdown(f"**Active workspace sections ({len(active_state.groups)})**")
    st.dataframe(
        [
            {"Section": g.name, "Students": g.size, "Academic Path": g.academic_path() or "—"}
            for g in active_state.groups
        ],
        width="stretch",
        hide_index=True,
    )


# ------------------------------------------------------------------ 3. faculty


def render_faculty_resources_tab(active_state: ScheduleState) -> None:
    """Instructors, availability, rooms, equipment, and subject assignments."""
    st.markdown("#### Faculty & Resources")
    draft = _draft()
    sub_a, sub_b, sub_c = st.tabs(["Instructors", "Rooms & Equipment", "Subject Assignments"])

    with sub_a:
        with st.form("zc_instructor_form"):
            name = st.text_input("Instructor Name", key="zc_ins_name")
            role = st.selectbox("Role", ["faculty", "visiting_faculty"], key="zc_ins_role")
            availability = _availability_inputs("zc_ins_av", "Instructor availability")
            max_hours = st.number_input(
                "Weekly teaching limit in hours (0 = not recorded)",
                0.0, 60.0, 0.0, 0.5, key="zc_ins_max_hours",
            )
            if st.form_submit_button("Add Instructor", type="primary"):
                try:
                    wd.add_instructor(
                        draft,
                        name=name,
                        role=role,
                        availability=wd.availability_fields(**availability),
                        max_weekly_slots=int(max_hours * 2) or None,
                    )
                    _flash("success", "Instructor added to the draft.")
                    st.rerun()
                except ValueError as exc:
                    st.error(f"Instructor not added: {exc}")
        _draft_table(
            "instructors",
            [
                {
                    "Name": p["name"],
                    "Role": p["role"],
                    "Availability": "Institution hours"
                    if p["use_default"]
                    else ", ".join(w["day"] for w in p["availability"]),
                }
                for p in draft["instructors"]
            ],
        )

    with sub_b:
        with st.form("zc_resource_form"):
            name = st.text_input("Room / Lab / Equipment Name", key="zc_res_name")
            kind = st.selectbox("Type", [*ROOM_TYPES, *EQUIPMENT_TYPES], key="zc_res_type")
            capacity = st.number_input(
                "Capacity (use 1 for equipment)", 0, 1000, 0, key="zc_res_cap"
            )
            availability = _availability_inputs("zc_res_av", "Operating hours")
            if st.form_submit_button("Add Room or Equipment", type="primary"):
                try:
                    wd.add_resource(
                        draft,
                        name=name,
                        resource_type=kind,
                        capacity=int(capacity),
                        availability=wd.availability_fields(**availability),
                    )
                    _flash("success", "Resource added to the draft.")
                    st.rerun()
                except ValueError as exc:
                    st.error(f"Resource not added: {exc}")
        _draft_table(
            "resources",
            [
                {"Name": r["name"], "Type": r["resource_type"], "Capacity": r["capacity"]}
                for r in draft["resources"]
            ],
        )

    with sub_c:
        group_names = {g["ref"]: g["name"] for g in draft["groups"]}
        teacher_names = {p["ref"]: p["name"] for p in draft["instructors"]}
        st.caption(
            "Only the instructors you list may lead or cover a subject. The first one "
            "selected leads by default. A substitute is saved without approval only if you "
            "permit it and the substitute has a recorded weekly limit."
        )
        with st.form("zc_subject_form"):
            subject = st.text_input("Subject", key="zc_sub_name")
            sections = st.multiselect(
                "Sections", list(group_names), format_func=lambda r: group_names.get(r, r),
                key="zc_sub_groups",
            )
            leads = st.multiselect(
                "Authorized Instructors", list(teacher_names),
                format_func=lambda r: teacher_names.get(r, r), key="zc_sub_leads",
            )
            co_teachers = st.multiselect(
                "Co-teachers (attend every session)", list(teacher_names),
                format_func=lambda r: teacher_names.get(r, r), key="zc_sub_co",
            )
            c1, c2, c3 = st.columns(3)
            with c1:
                per_week = st.number_input("Sessions per Week", 1, 20, 2, key="zc_sub_freq")
            with c2:
                duration = st.selectbox(
                    "Session Length", [1, 2, 3, 4, 5, 6], index=1,
                    format_func=lambda s: f"{s * 30} minutes", key="zc_sub_dur",
                )
            with c3:
                room_type = st.selectbox("Room Type", ROOM_TYPES, key="zc_sub_room")
            equipment = st.multiselect("Equipment", EQUIPMENT_TYPES, key="zc_sub_equip")
            allow_auto = st.checkbox(
                "Permit automatic substitution among the authorized instructors",
                key="zc_sub_auto",
            )
            if st.form_submit_button("Add Subject Requirement", type="primary"):
                try:
                    wd.add_subject(
                        draft,
                        subject=subject,
                        group_refs=sections,
                        instructor_refs=leads,
                        co_instructor_refs=co_teachers,
                        sessions_per_week=int(per_week),
                        duration_slots=int(duration),
                        required_resource_type=room_type,
                        additional_resource_types=equipment,
                        allow_automatic_substitution=allow_auto,
                    )
                    _flash("success", "Subject requirement added to the draft.")
                    st.rerun()
                except ValueError as exc:
                    st.error(f"Subject not added: {exc}")
        _draft_table(
            "subjects",
            [
                {
                    "Subject": s["subject"],
                    "Section": group_names.get(s["group_ref"], s["group_ref"]),
                    "Authorized": ", ".join(teacher_names.get(r, r) for r in s["instructor_refs"]),
                    "Co-teachers": ", ".join(
                        teacher_names.get(r, r) for r in s["co_instructor_refs"]
                    ),
                    "Per Week": s["sessions_per_week"],
                    "Minutes": s["duration_slots"] * 30,
                }
                for s in draft["subjects"]
            ],
        )

        _render_substitution_permissions(active_state)


def _render_substitution_permissions(active_state: ScheduleState) -> None:
    """Let the administrator grant or revoke automatic substitution on the live workspace."""
    if not active_state.subject_requirements:
        return
    st.divider()
    st.markdown("**Automatic substitution (active workspace)**")
    groups = {g.id: g.name for g in active_state.groups}
    labels = {
        r.id: f"{r.subject} ({groups.get(r.group_id, r.group_id)})"
        for r in active_state.subject_requirements
    }
    with st.form("zc_substitution_permission_form"):
        permitted = st.multiselect(
            "Subjects where an approved teacher may substitute without approval",
            list(labels),
            default=[
                r.id for r in active_state.subject_requirements
                if r.allow_automatic_substitution
            ],
            format_func=lambda r: labels.get(r, r),
            key=f"zc_auto_sub_{active_state.revision_number}",
        )
        if st.form_submit_button("Save Substitution Permissions"):
            service: SchedulerService = st.session_state["zc_service"]
            service.set_automatic_substitution(permitted, actor="human")
            _flash("success", "Substitution permissions saved as a new revision.")
            st.rerun()


# ------------------------------------------------------------------ 4. builder


def render_ai_builder_section(active_state: ScheduleState) -> None:
    """Natural-language builder plus review-and-create for the structured draft."""
    st.markdown("#### AI Timetable Builder")
    settings: Settings = st.session_state["zc_settings"]
    readiness = check_client_readiness(settings)
    if not readiness.ready:
        st.warning(
            "The AI builder needs GEMINI_API_KEY. The structured builder below works "
            "without it and uses the same solver and validator."
        )

    with st.form("zc_ai_builder_form"):
        instruction = st.text_area(
            "Describe the timetable you need",
            placeholder=(
                "Create the weekly timetable for First Year ICS and Pre-Medical. "
                "Classes Monday to Saturday. List teachers, subjects, weekly sessions, "
                "durations, class sizes and rooms; ZeroClash asks for anything missing."
            ),
            height=140,
            key="zc_ai_builder_text",
        )
        allow_replace = st.checkbox(
            "Authorize the agent to replace the active workspace for this instruction",
            key="zc_ai_replace_auth",
        )
        submitted = st.form_submit_button("Build with AI", type="primary")
        if submitted and instruction.strip():
            with st.spinner("Running the agent, OR-Tools, and independent validation..."):
                dispatch_agent_prompt(
                    instruction, allow_workspace_replace_authorized=allow_replace
                )
            st.rerun()

    messages = st.session_state.get("zc_chat_messages", [])
    if messages:
        with st.container(border=True):
            st.caption("Latest agent reply")
            st.write(messages[-1]["content"])

    st.divider()
    st.markdown("##### Structured Builder: review and create")
    draft = _draft()
    st.write(
        f"Draft: {len(draft['groups'])} section(s), {len(draft['instructors'])} "
        f"instructor(s), {len(draft['resources'])} room(s)/resource(s), "
        f"{len(draft['subjects'])} subject requirement(s)."
    )
    missing = wd.missing_information(draft)
    if missing:
        st.info("Still needed:\n\n" + "\n".join(f"- {item}" for item in missing))

    service: SchedulerService = st.session_state["zc_service"]
    existing = service.repository.describe_existing_workspace()
    confirm = False
    if existing and (existing["groups"] or existing["activities"]):
        confirm = st.checkbox(
            f"Replace the active workspace '{existing['institution_name']}' "
            f"({existing['activities']} classes, {existing['assignments']} placements). "
            "A backup file is saved first.",
            key="zc_confirm_replace_workspace",
        )
    if st.button(
        "Create Institution Workspace", key="btn_create_workspace",
        type="primary", disabled=bool(missing),
    ):
        try:
            request = wd.build_workspace_request(draft, confirm_replace_existing=confirm)
            result = service.create_institution_workspace(request, actor="human")
            st.session_state["zc_pending_proposal_id"] = None
            st.session_state["zc_last_turn_result"] = None
            backup = f" Backup: {result.backup_path}" if result.backup_path else ""
            _flash(
                "success",
                f"{result.summary} Now generate the timetable below.{backup}",
            )
            st.rerun()
        except (ZeroClashError, ValueError) as exc:
            errors = getattr(exc, "errors", None)
            text = "\n".join(f"- {e}" for e in errors) if isinstance(errors, list) else str(exc)
            st.error(f"Workspace NOT created:\n\n{text}")

    blockers = analyze_timetable_feasibility(active_state)
    if blockers:
        st.error(
            "The active workspace cannot be timetabled:\n\n"
            + "\n".join(f"- {b}" for b in blockers)
        )
    st.divider()


# ------------------------------------------------------------------ 6. live ops


def _activity_label(state: ScheduleState, activity_id: str) -> str:
    """Return a readable label for an activity."""
    activity = next((a for a in state.activities if a.id == activity_id), None)
    if activity is None:
        return activity_id
    group = next((g.name for g in state.groups if g.id == activity.group_id), "")
    return f"{activity.title} ({group})"


def _render_recovery_plan(state: ScheduleState) -> None:
    """Show affected classes, rejected strategies, and each verified option."""
    plan = st.session_state.get("zc_recovery_plan")
    if plan is None:
        return
    st.markdown("##### Recovery Result")
    if plan.base_revision != state.revision_number:
        st.info(
            "These results were computed against an earlier revision and are no longer "
            "committable. Report the incident again if it still applies."
        )
        return
    if plan.has_options:
        st.success(plan.summary + " Nothing has been committed yet.")
    elif not plan.affected_activity_ids:
        st.info(plan.summary)
    else:
        st.error("NOT REPAIRED. " + plan.summary)
    if plan.affected_activity_ids:
        st.write("**Affected classes:** " + "; ".join(
            _activity_label(state, aid) for aid in plan.affected_activity_ids
        ))
    for number, option in enumerate(plan.alternatives, start=1):
        context = option.repair_context
        with st.container(border=True):
            strategy = context.strategy if context else "RESCHEDULE_AFFECTED"
            st.markdown(f"**Option {number}: {strategy.replace('_', ' ').title()}**")
            st.write(option.summary)
            st.caption(
                f"Solver: {option.solver_status} · Independent validation: "
                f"{'PASS' if option.validation_passed else 'FAIL'} · "
                f"Unaffected classes moved: {option.moved_unaffected_count}"
            )
            changes = [
                {"Class": d.title, "Change": d.change_type, "Details": d.summary}
                for d in option.diffs
                if d.change_type != "UNCHANGED"
            ]
            if changes:
                st.dataframe(changes, width="stretch", hide_index=True)
            if st.button(
                f"Commit Option {number}", key=f"btn_commit_option_{option.proposal_id}"
            ):
                ok, _ = approve_staged_proposal(option.proposal_id)
                if ok:
                    st.session_state["zc_recovery_plan"] = None
                st.rerun()
    if plan.rejected_strategies:
        with st.expander("Why other strategies were not offered"):
            for reason in plan.rejected_strategies:
                st.write(f"- {reason}")


def _run_recovery(request: RepairScheduleRequest) -> None:
    """Solve recovery options through the service and keep them for review."""
    service: SchedulerService = st.session_state["zc_service"]
    st.session_state["zc_recovery_plan"] = service.propose_recovery_alternatives(request)


def render_live_operations_section(active_state: ScheduleState) -> None:
    """Incident intake connected to the disruption, repair, and ADD services."""
    st.markdown("#### Live Operations & Disruption Recovery")
    st.caption(
        "Recovery options are solved and validated, then wait for you to commit one. "
        "Unaffected classes move only if 'Authorize moving unrelated classes' is ticked."
    )
    if not active_state.assignments:
        st.info("There is no committed timetable yet. Generate one first.")
        return

    incident = st.selectbox("Incident Type", INCIDENT_TYPES, key="zc_incident_type")
    days = working_day_values(active_state.profile)
    allow_move = bool(st.session_state.get("zc_allow_move_others_authorized", False))

    if incident in (INCIDENT_TEACHER, INCIDENT_ROOM, INCIDENT_EQUIPMENT):
        if incident == INCIDENT_TEACHER:
            entities = {p.id: p.name for p in active_state.people}
        else:
            wanted = ROOM_TYPES if incident == INCIDENT_ROOM else EQUIPMENT_TYPES
            entities = {
                r.id: r.name
                for r in active_state.resources
                if r.resource_type.value in wanted
            }
        if not entities:
            st.info("This workspace has no matching items.")
            return
        with st.form("zc_incident_unavailable_form"):
            entity = st.selectbox(
                "Who or what is unavailable", list(entities),
                format_func=lambda i: entities.get(i, i), key="zc_incident_entity",
            )
            chosen = st.multiselect("Day(s)", days, key="zc_incident_days")
            c1, c2 = st.columns(2)
            with c1:
                start = st.selectbox(
                    "From", START_SLOTS, index=0, format_func=slot_to_clock,
                    key="zc_incident_from",
                )
            with c2:
                end = st.selectbox(
                    "Until", END_SLOTS, index=19, format_func=slot_to_clock,
                    key="zc_incident_to",
                )
            if st.form_submit_button("Find Recovery Options", type="primary"):
                try:
                    if not chosen:
                        raise ValueError("Pick at least one affected day.")
                    entry = EntityUnavailability(
                        entity_id=entity,
                        windows=[
                            TimeWindow(day=DayOfWeek(d), start_slot=start, end_slot=end)
                            for d in chosen
                        ],
                    )
                    field = (
                        "unavailable_people"
                        if incident == INCIDENT_TEACHER
                        else "unavailable_resources"
                    )
                    _run_recovery(
                        RepairScheduleRequest(
                            reason=f"{incident}: {entities[entity]}",
                            allow_move_others=allow_move,
                            **{field: [entry]},
                        )
                    )
                    st.rerun()
                except (ZeroClashError, ValueError) as exc:
                    st.error(f"Recovery not run: {exc}")

    elif incident in (INCIDENT_EXTRA_CLASS, INCIDENT_GUEST):
        _render_extra_class_form(active_state, incident, days)

    else:
        diagnostic = run_schedule_diagnostic(active_state)
        if diagnostic.hard_conflict_errors:
            st.error("\n".join(f"- {e}" for e in diagnostic.hard_conflict_errors))
        else:
            st.success("Independent validation finds no hard conflict in the timetable.")
        with st.form("zc_incident_conflict_form"):
            targets = st.multiselect(
                "Classes to re-plan",
                [a.id for a in active_state.activities],
                format_func=lambda i: _activity_label(active_state, i),
                key="zc_incident_conflict_ids",
            )
            if st.form_submit_button("Find Recovery Options", type="primary"):
                try:
                    _run_recovery(
                        RepairScheduleRequest(
                            reason="Reported timetable conflict",
                            affected_activity_ids=targets,
                            allow_move_others=allow_move,
                        )
                    )
                    st.rerun()
                except (ZeroClashError, ValueError) as exc:
                    st.error(f"Recovery not run: {exc}")

    _render_recovery_plan(active_state)


def _render_extra_class_form(
    active_state: ScheduleState, incident: str, days: list[str]
) -> None:
    """Add one extra class, optionally led by a new guest speaker."""
    service: SchedulerService = st.session_state["zc_service"]
    mode: AgentExecutionMode = st.session_state["zc_execution_mode"]
    is_guest = incident == INCIDENT_GUEST
    people = {p.id: p.name for p in active_state.people}
    groups = {g.id: g.name for g in active_state.groups}

    with st.form("zc_incident_add_form"):
        title = st.text_input("Class / Workshop Title", key="zc_extra_title")
        guest_name = (
            st.text_input("Guest Speaker Name (new to the catalog)", key="zc_guest_name")
            if is_guest
            else ""
        )
        instructor = st.selectbox(
            "Existing Instructor" + (" (used if guest name is blank)" if is_guest else ""),
            list(people), format_func=lambda i: people.get(i, i), key="zc_extra_instructor",
        )
        guest_days = (
            st.multiselect("Guest: available day(s)", days, key="zc_guest_days")
            if is_guest
            else []
        )
        if is_guest:
            g1, g2 = st.columns(2)
            with g1:
                guest_from = st.selectbox(
                    "Guest available from", START_SLOTS, format_func=slot_to_clock,
                    key="zc_guest_from",
                )
            with g2:
                guest_to = st.selectbox(
                    "Guest available until", END_SLOTS, index=19,
                    format_func=slot_to_clock, key="zc_guest_to",
                )
        group = st.selectbox(
            "Section", list(groups), format_func=lambda i: groups.get(i, i),
            key="zc_extra_group",
        )
        c1, c2 = st.columns(2)
        with c1:
            duration = st.selectbox(
                "Length", [1, 2, 3, 4, 5, 6], index=1,
                format_func=lambda s: f"{s * 30} minutes", key="zc_extra_duration",
            )
        with c2:
            room_type = st.selectbox("Room Type", ROOM_TYPES, key="zc_extra_room")
        required_days = st.multiselect("Must be on day(s)", days, key="zc_extra_days")
        if st.form_submit_button("Schedule Without Moving Existing Classes", type="primary"):
            try:
                kwargs: dict[str, Any] = {"person_id": instructor}
                if is_guest and guest_name.strip():
                    if not guest_days:
                        raise ValueError(
                            "State the guest's available day(s); availability is never assumed."
                        )
                    kwargs = {
                        "person_ref": "guest",
                        "catalog_additions": CatalogAdditionsRequest(
                            people=[
                                DraftPersonRequest(
                                    client_ref="guest",
                                    name=guest_name,
                                    role="visiting_faculty",
                                    availability=[
                                        TimeWindow(
                                            day=DayOfWeek(d),
                                            start_slot=guest_from,
                                            end_slot=guest_to,
                                        )
                                        for d in guest_days
                                    ],
                                )
                            ]
                        ),
                    }
                request = AddActivityRequest(
                    title=title,
                    group_id=group,
                    duration_slots=duration,
                    required_resource_type=ResourceType(room_type),
                    required_days=[DayOfWeek(d) for d in required_days],
                    **kwargs,
                )
                outcome = execute_ui_operation(
                    service, service.propose_add, request,
                    execution_mode=mode, actor="human",
                )
                record_manual_outcome(outcome)
                st.rerun()
            except (ZeroClashError, ValueError) as exc:
                st.error(f"Class not scheduled: {exc}")
