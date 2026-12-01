"""Pure, Streamlit-independent view models, diagnostics, exports, and safe UI service wrappers.

Never imports OR-Tools or Google Cloud Firestore. Uses only existing ZeroClash domain,
validator, repository, diff, and scheduler service abstractions plus Python stdlib.
"""

from collections.abc import Callable, Sequence
import csv
from dataclasses import dataclass, field
import html
import io
import json
from typing import Any, Literal
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ValidationError

from zeroclash.agent.tools import _find_displaced_unrelated_activity_ids
from zeroclash.agent.trace import AgentExecutionTrace, AgentTurnResult
from zeroclash.config import AgentExecutionMode
from zeroclash.data import DEPARTMENT_NAME, INSTITUTION_NAME
from zeroclash.domain import (
    DAY_ORDER,
    JUMMA_BREAK_NAME,
    InstitutionProfile,
    SLOTS_PER_DAY,
    Activity,
    Assignment,
    ChangeHistoryEntry,
    DayOfWeek,
    OperationType,
    ProposalStatus,
    ScheduleDiffItem,
    ScheduleProposal,
    ScheduleState,
    ZeroClashError,
    activity_instructor_ids,
)
from zeroclash.repository.base import ScheduleRepository
from zeroclash.repository.local_json import LocalJsonRepository
from zeroclash.services import SchedulerService, format_day_time, format_slot_time
from zeroclash.ui.workspace_draft import SAMPLE_COLLEGE_NAME
from zeroclash.validator import ValidationResult, validate_schedule

DAY_DISPLAY_NAMES: dict[DayOfWeek, str] = {
    DayOfWeek.MON: "Monday",
    DayOfWeek.TUE: "Tuesday",
    DayOfWeek.WED: "Wednesday",
    DayOfWeek.THU: "Thursday",
    DayOfWeek.FRI: "Friday",
    DayOfWeek.SAT: "Saturday",
}


def working_day_values(profile: InstitutionProfile) -> list[str]:
    """Return the institution's working-day codes for UI day pickers.

    Every day control in the interface is built from this, so an administrator can
    never pick a day the institution does not operate on, and a six-day college is
    offered Saturday while a five-day university is not.
    """
    return [day.value for day in profile.working_days]


def working_week_label(profile: InstitutionProfile) -> str:
    """Return a short label describing the institution's working week, e.g. 'MON-SAT'."""
    days = profile.working_days
    if not days:
        return "no working days configured"
    if len(days) == 1:
        return days[0].value
    contiguous = [d for d in DAY_ORDER if d in set(days)]
    first_idx = DAY_ORDER.index(contiguous[0])
    last_idx = DAY_ORDER.index(contiguous[-1])
    if last_idx - first_idx + 1 == len(contiguous):
        return f"{contiguous[0].value}-{contiguous[-1].value}"
    return "/".join(d.value for d in contiguous)


@dataclass(frozen=True)
class QuickDemoPrompt:
    """Verified real BSCS demonstration prompt for sidebar one-click execution."""

    key: str
    button_label: str
    category: str
    prompt_text: str


QUICK_DEMO_PROMPTS: tuple[QuickDemoPrompt, ...] = (
    QuickDemoPrompt(
        key="demo_full_gen",
        button_label="Generate Complete BSCS Timetable",
        category="GENERATE",
        prompt_text=(
            "Generate the complete timetable for all BSCS sections with zero clashes."
        ),
    ),
    QuickDemoPrompt(
        key="demo_roman_urdu_compound",
        button_label="Roman Urdu: Sir Bilal Repair + Add",
        category="REPAIR + ADD",
        prompt_text=(
            "Sir Bilal Wednesday ko available nahi hain. Unki affected classes reschedule "
            "kar dein, lekin doosri classes ko move na karein, aur BSCS-4A ke liye Thursday "
            "ko Data Analytics ki 90-minute lecture class add kar dein with projector."
        ),
    ),
    QuickDemoPrompt(
        key="demo_tue_hard_add",
        button_label="Add Tuesday DB Lab (BSCS-4A)",
        category="HARD-DAY ADD",
        prompt_text=(
            "Add a Database Systems Lab session for BSCS-4A on Tuesday, "
            "and don't move other classes."
        ),
    ),
    QuickDemoPrompt(
        key="demo_conflict_pause",
        button_label="Conflict Showcase (Approval Pause)",
        category="SAFETY GUARD",
        prompt_text=(
            "Sir Bilal is unavailable Monday 10:30-12:30 and Wednesday 08:00-10:00; "
            "repair his schedule and allow moving other classes if needed."
        ),
    ),
)


@dataclass(frozen=True)
class DiagnosticSummary:
    """Read-only deterministic schedule diagnostic separating clashes from unassigned items."""

    validation_result: ValidationResult
    full_schedule_valid: bool
    scheduled_count: int
    total_activities: int
    unscheduled_activity_ids: list[str]
    hard_conflict_errors: list[str]
    warnings: list[str]
    status_tone: Literal["green", "amber", "red"]
    status_label: str


def _is_unassigned_completeness_error(err: str) -> bool:
    """Return True strictly for validator completeness messages caused by unassigned catalog items."""
    return (
        "does not have an assignment." in err
        or "has 0 assignment(s)." in err
        or "GENERATE requires at least one required activity" in err
    )


def run_schedule_diagnostic(state: ScheduleState) -> DiagnosticSummary:
    """Execute read-only deterministic validation on a ScheduleState using OperationType.GENERATE.

    `OperationType.GENERATE` with identical `baseline_state` and `candidate_state` checks all
    19 hard constraints (timezone, references, slot/18:00 bounds, duration, capacity, room/equipment
    types, duplicate resources, faculty/visiting/group/room availability, Friday Jummah break, and
    person/group/resource overlaps) without requiring a newly added activity, target ID, or disruption.
    """
    validation = validate_schedule(
        baseline_state=state,
        candidate_state=state,
        operation=OperationType.GENERATE,
    )
    assigned_ids = {a.activity_id for a in state.assignments}
    unscheduled_ids = [a.id for a in state.activities if a.id not in assigned_ids]
    hard_conflicts = [
        err for err in validation.errors if not _is_unassigned_completeness_error(err)
    ]

    scheduled_count = len(state.assignments)
    total_activities = len(state.activities)

    if hard_conflicts:
        tone: Literal["green", "amber", "red"] = "red"
        label = f"{len(hard_conflicts)} Hard Conflict(s)"
    elif not state.activities:
        tone = "amber"
        label = "Empty Catalog (0 Activities)"
    elif unscheduled_ids:
        tone = "amber"
        label = f"0 Clashes · {len(unscheduled_ids)} Unscheduled"
    else:
        tone = "green"
        label = "0 Conflicts Verified"

    return DiagnosticSummary(
        validation_result=validation,
        full_schedule_valid=validation.passed,
        scheduled_count=scheduled_count,
        total_activities=total_activities,
        unscheduled_activity_ids=unscheduled_ids,
        hard_conflict_errors=hard_conflicts,
        warnings=list(validation.warnings),
        status_tone=tone,
        status_label=label,
    )


def recover_pending_proposal(
    repository: ScheduleRepository,
    preferred_proposal_id: str | None = None,
) -> ScheduleProposal | None:
    """Recover an active current-revision PENDING proposal across Streamlit reruns."""
    try:
        active_state = repository.get_active_schedule()
    except ZeroClashError:
        return None

    active_rev = active_state.revision_number

    if preferred_proposal_id:
        try:
            prop = repository.get_proposal(preferred_proposal_id)
            if prop.status == ProposalStatus.PENDING and prop.base_revision == active_rev:
                return prop
        except ZeroClashError:
            pass

    # Support any repository exposing list_proposals / list_pending_proposals, or LocalJsonRepository store.
    list_fn = getattr(repository, "list_proposals", None)
    if callable(list_fn):
        try:
            candidates = [
                p
                for p in list_fn()
                if p.status == ProposalStatus.PENDING and p.base_revision == active_rev
            ]
            if candidates:
                candidates.sort(key=lambda p: p.created_at, reverse=True)
                return candidates[0]
        except Exception:
            pass

    if isinstance(repository, LocalJsonRepository) and repository.file_path.exists():
        try:
            raw_doc = json.loads(repository.file_path.read_text(encoding="utf-8"))
            proposals_map = raw_doc.get("proposals", {})
            if isinstance(proposals_map, dict):
                matching_entries: list[tuple[str, str]] = []
                for prop_id, raw_prop in proposals_map.items():
                    if (
                        isinstance(raw_prop, dict)
                        and raw_prop.get("status") == ProposalStatus.PENDING.value
                        and raw_prop.get("base_revision") == active_rev
                    ):
                        created_str = str(raw_prop.get("created_at") or "")
                        matching_entries.append((created_str, str(prop_id)))
                matching_entries.sort(reverse=True)
                for _, prop_id in matching_entries:
                    try:
                        verified = repository.get_proposal(prop_id)
                        if (
                            verified.status == ProposalStatus.PENDING
                            and verified.base_revision == active_rev
                        ):
                            return verified
                    except ZeroClashError:
                        continue
        except Exception:
            return None

    return None


@dataclass
class UIOperationOutcome:
    """Structured outcome for Manual Operations and Generator calls matching agent safety rules."""

    ok: bool
    message: str
    proposal: ScheduleProposal | None = None
    committed: bool = False
    committed_revision: int | None = None
    requires_human_approval: bool = False
    displaced_activity_ids: list[str] = field(default_factory=list)
    error_type: str | None = None
    errors: list[str] = field(default_factory=list)


def execute_ui_operation(
    scheduler_service: SchedulerService,
    operation_callable: Callable[[Any], ScheduleProposal],
    request_model: BaseModel,
    *,
    execution_mode: AgentExecutionMode,
    allow_move_others_authorized: bool = False,
    actor: str = "human",
) -> UIOperationOutcome:
    """Execute a service proposal call enforcing movement authorization and mode boundaries."""
    try:
        baseline_before = scheduler_service.repository.get_active_schedule()
        proposal = operation_callable(request_model)
    except (ZeroClashError, ValidationError, ValueError) as exc:
        err_list = (
            list(getattr(exc, "errors", []))
            if isinstance(exc, ZeroClashError) and hasattr(exc, "errors")
            else [str(exc)]
        )
        return UIOperationOutcome(
            ok=False,
            message=str(exc),
            error_type=type(exc).__name__,
            errors=err_list if isinstance(err_list, list) else [str(exc)],
        )

    if proposal.status != ProposalStatus.PENDING:
        is_no_changes = proposal.solver_status == "NO_CHANGES_NEEDED"
        return UIOperationOutcome(
            ok=is_no_changes,
            message=proposal.summary,
            proposal=proposal,
            committed=False,
            requires_human_approval=False,
            errors=list(proposal.validation_errors),
        )

    displaced_ids = _find_displaced_unrelated_activity_ids(
        baseline_before,
        proposal,
        request_model,
    )

    if execution_mode == "approval":
        return UIOperationOutcome(
            ok=True,
            message=(
                f"Staged PENDING proposal '{proposal.proposal_id}' (Human Approval mode): "
                f"{proposal.summary}"
            ),
            proposal=proposal,
            committed=False,
            requires_human_approval=True,
            displaced_activity_ids=displaced_ids,
        )

    # Autonomous mode: enforce exact same diff-based displacement guard as AgentToolExecutor.
    if displaced_ids and not allow_move_others_authorized:
        return UIOperationOutcome(
            ok=True,
            message=(
                f"{proposal.summary} Proposal '{proposal.proposal_id}' was staged as PENDING "
                "for human approval because it moves unrelated/unaffected activity(s) "
                f"{displaced_ids} while 'Authorize moving unrelated classes' is unchecked."
            ),
            proposal=proposal,
            committed=False,
            requires_human_approval=True,
            displaced_activity_ids=displaced_ids,
        )

    try:
        committed_state = scheduler_service.approve_proposal(
            proposal.proposal_id,
            actor="autonomous_agent" if actor == "autonomous_agent" else actor,
        )
        committed_prop = scheduler_service.repository.get_proposal(proposal.proposal_id)
        return UIOperationOutcome(
            ok=True,
            message=(
                f"Committed Revision #{committed_state.revision_number}: {committed_prop.summary}"
            ),
            proposal=committed_prop,
            committed=True,
            committed_revision=committed_state.revision_number,
            requires_human_approval=False,
            displaced_activity_ids=displaced_ids,
        )
    except ZeroClashError as exc:
        return UIOperationOutcome(
            ok=False,
            message=str(exc),
            proposal=proposal,
            committed=False,
            error_type=type(exc).__name__,
            errors=[str(exc)],
        )


@dataclass(frozen=True)
class TimetableCardView:
    """View representation of a single class session or Jummah break card on a day column."""

    kind: Literal["session", "jummah", "staged"]
    day: DayOfWeek
    start_slot: int
    end_slot: int
    time_range: str
    activity_id: str = ""
    title: str = ""
    group_id: str = ""
    group_name: str = ""
    person_id: str = ""
    person_name: str = ""
    co_person_ids: tuple[str, ...] = ()
    co_person_names: tuple[str, ...] = ()
    resource_id: str = ""
    resource_name: str = ""
    resource_capacity: int = 0
    additional_resource_names: tuple[str, ...] = ()
    badge_text: str = "Committed"
    badge_tone: Literal["green", "amber", "slate", "blue"] = "green"
    is_moving_out: bool = False


@dataclass(frozen=True)
class DayColumnView:
    """Ordered cards and metadata for one academic day in the weekly timetable grid."""

    day: DayOfWeek
    day_name: str
    session_count: int
    staged_count: int
    cards: tuple[TimetableCardView, ...]


def _co_instructor_names(
    activity: Activity,
    people_by_id: dict[str, Any],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return an activity's (co_person_ids, co_person_names), resolving names where known."""
    co_ids = tuple(
        pid for pid in activity_instructor_ids(activity) if pid != activity.person_id
    )
    co_names = tuple(
        people_by_id[pid].name if pid in people_by_id else pid for pid in co_ids
    )
    return co_ids, co_names


def _matches_entity_filter(
    *,
    view_filter: str,
    group_id: str,
    instructor_ids: Sequence[str],
    resource_ids: Sequence[str],
    primary_capacity: int,
    min_room_capacity: int,
) -> bool:
    if min_room_capacity > 0 and primary_capacity < min_room_capacity:
        return False
    if not view_filter or view_filter == "ALL":
        return True
    if view_filter.startswith("GROUP:"):
        return group_id == view_filter.split(":", 1)[1]
    if view_filter.startswith("PERSON:"):
        # A faculty filter must surface activities this person CO-teaches, not only
        # the ones where they are the primary instructor.
        return view_filter.split(":", 1)[1] in instructor_ids
    if view_filter.startswith("RESOURCE:"):
        target_res = view_filter.split(":", 1)[1]
        return target_res in resource_ids
    return True


def build_timetable_grid(
    state: ScheduleState,
    *,
    pending_proposal: ScheduleProposal | None = None,
    view_filter: str = "ALL",
    selected_days: Sequence[DayOfWeek] | None = None,
    min_room_capacity: int = 0,
) -> list[DayColumnView]:
    """Build ordered timetable columns for the institution's working week.

    Columns follow `state.profile.working_days`, so a six-day college shows Saturday
    and a five-day university does not. Every break window the institution profile
    declares is rendered as a non-schedulable card on its day, so the grid can never
    advertise a break the solver and validator are not enforcing.
    """
    days_to_render = list(selected_days) if selected_days else list(state.profile.working_days)
    people_by_id = {p.id: p for p in state.people}
    groups_by_id = {g.id: g for g in state.groups}
    resources_by_id = {r.id: r for r in state.resources}
    activities_by_id = {a.id: a for a in state.activities}

    # Map staged proposal changes when a valid current-revision PENDING proposal exists.
    staged_diffs_by_act: dict[str, ScheduleDiffItem] = {}
    has_active_staged = (
        pending_proposal is not None
        and pending_proposal.status == ProposalStatus.PENDING
        and pending_proposal.base_revision == state.revision_number
    )
    if has_active_staged and pending_proposal is not None:
        prop_people = {p.id: p for p in pending_proposal.proposed_state.people}
        prop_groups = {g.id: g for g in pending_proposal.proposed_state.groups}
        prop_resources = {r.id: r for r in pending_proposal.proposed_state.resources}
        people_by_id = people_by_id | prop_people
        groups_by_id = groups_by_id | prop_groups
        resources_by_id = resources_by_id | prop_resources
        for diff_item in pending_proposal.diffs:
            if diff_item.change_type != "UNCHANGED":
                staged_diffs_by_act[diff_item.activity_id] = diff_item

    cards_by_day: dict[DayOfWeek, list[TimetableCardView]] = {d: [] for d in DAY_ORDER}

    for assign in state.assignments:
        act = activities_by_id.get(assign.activity_id)
        if act is None:
            continue
        prim_res = resources_by_id.get(assign.resource_id)
        prim_cap = prim_res.capacity if prim_res is not None else 0
        all_res_ids = assign.all_resource_ids()
        if not _matches_entity_filter(
            view_filter=view_filter,
            group_id=act.group_id,
            instructor_ids=activity_instructor_ids(act),
            resource_ids=all_res_ids,
            primary_capacity=prim_cap,
            min_room_capacity=min_room_capacity,
        ):
            continue

        person = people_by_id.get(act.person_id)
        group = groups_by_id.get(act.group_id)
        card_co_ids, card_co_names = _co_instructor_names(act, people_by_id)
        add_names = tuple(
            resources_by_id[rid].name if rid in resources_by_id else rid
            for rid in assign.additional_resource_ids
        )

        diff_for_act = staged_diffs_by_act.get(act.id)
        placement_moving = bool(
            diff_for_act is not None
            and (
                diff_for_act.change_type in ("MOVED", "REMOVED")
                or diff_for_act.day_time_changed
                or diff_for_act.primary_resource_changed
                or diff_for_act.additional_resources_changed
            )
        )

        cards_by_day[assign.day].append(
            TimetableCardView(
                kind="session",
                day=assign.day,
                start_slot=assign.start_slot,
                end_slot=assign.end_slot,
                time_range=f"{format_slot_time(assign.start_slot)} - {format_slot_time(assign.end_slot)}",
                activity_id=act.id,
                title=act.title,
                group_id=act.group_id,
                group_name=group.name if group else act.group_id,
                person_id=act.person_id,
                person_name=person.name if person else act.person_id,
                co_person_ids=card_co_ids,
                co_person_names=card_co_names,
                resource_id=assign.resource_id,
                resource_name=prim_res.name if prim_res else assign.resource_id,
                resource_capacity=prim_cap,
                additional_resource_names=add_names,
                badge_text="Moving -> Staged" if placement_moving else "Committed",
                badge_tone="slate" if placement_moving else "green",
                is_moving_out=placement_moving,
            )
        )

    # Add staged preview cards from pending_proposal.
    if has_active_staged and pending_proposal is not None:
        prop_acts = {a.id: a for a in pending_proposal.proposed_state.activities}
        next_rev = state.revision_number + 1
        for act_id, diff_item in staged_diffs_by_act.items():
            new_a = diff_item.new_assignment
            if new_a is None:
                continue
            # Only add a separate staged card when newly added, moved, or modified.
            cand_act = prop_acts.get(act_id)
            g_id = cand_act.group_id if cand_act else diff_item.group_id
            p_id = cand_act.person_id if cand_act else diff_item.person_id
            if cand_act is not None:
                staged_co_ids, staged_co_names = _co_instructor_names(cand_act, people_by_id)
            else:
                staged_co_ids = tuple(diff_item.co_person_ids)
                staged_co_names = tuple(diff_item.co_person_names)
            prim_res = resources_by_id.get(new_a.resource_id)
            prim_cap = prim_res.capacity if prim_res is not None else 0
            if not _matches_entity_filter(
                view_filter=view_filter,
                group_id=g_id,
                instructor_ids=[p_id, *staged_co_ids],
                resource_ids=new_a.all_resource_ids(),
                primary_capacity=prim_cap,
                min_room_capacity=min_room_capacity,
            ):
                continue
            add_names = tuple(
                resources_by_id[rid].name if rid in resources_by_id else rid
                for rid in new_a.additional_resource_ids
            )
            cards_by_day[new_a.day].append(
                TimetableCardView(
                    kind="staged",
                    day=new_a.day,
                    start_slot=new_a.start_slot,
                    end_slot=new_a.end_slot,
                    time_range=f"{format_slot_time(new_a.start_slot)} - {format_slot_time(new_a.end_slot)}",
                    activity_id=act_id,
                    title=diff_item.title,
                    group_id=g_id,
                    group_name=diff_item.group_name or g_id,
                    person_id=p_id,
                    person_name=diff_item.person_name or p_id,
                    co_person_ids=staged_co_ids,
                    co_person_names=staged_co_names,
                    resource_id=new_a.resource_id,
                    resource_name=prim_res.name if prim_res else new_a.resource_id,
                    resource_capacity=prim_cap,
                    additional_resource_names=add_names,
                    badge_text=f"STAGED REV #{next_rev} ({diff_item.change_type})",
                    badge_tone="amber",
                )
            )

    # Insert one non-schedulable card per break window the institution profile declares.
    # The default Pakistani profile declares exactly the Friday 13:00-14:30 Jummah
    # prayer break, so this renders identically to before for the existing seed.
    for break_window in state.profile.breaks:
        cards_by_day[break_window.day].append(
            TimetableCardView(
                kind="jummah",
                day=break_window.day,
                start_slot=break_window.start_slot,
                end_slot=break_window.end_slot,
                time_range=(
                    f"{format_slot_time(break_window.start_slot)} - "
                    f"{format_slot_time(break_window.end_slot)}"
                ),
                title=(
                    "Jummah Prayer Break"
                    if break_window.name == JUMMA_BREAK_NAME
                    else break_window.name
                ),
                badge_text="ZERO SCHEDULING PERMITTED",
                badge_tone="green",
            )
        )

    columns: list[DayColumnView] = []
    for day in days_to_render:
        day_cards = sorted(
            cards_by_day[day],
            key=lambda c: (c.start_slot, 0 if c.kind == "jummah" else 1, c.group_name, c.activity_id),
        )
        session_cnt = sum(1 for c in day_cards if c.kind == "session")
        staged_cnt = sum(1 for c in day_cards if c.kind == "staged")
        columns.append(
            DayColumnView(
                day=day,
                day_name=DAY_DISPLAY_NAMES[day],
                session_count=session_cnt,
                staged_count=staged_cnt,
                cards=tuple(day_cards),
            )
        )
    return columns


def format_karachi_timestamp(state_timezone: str, dt: Any) -> str:
    """Format a datetime in the configured institutional timezone (Asia/Karachi)."""
    try:
        tz = ZoneInfo(state_timezone)
        converted = dt.astimezone(tz)
        return converted.strftime("%Y-%m-%d %H:%M:%S %Z")
    except Exception:
        return str(dt)


def format_history_rows(
    entries: Sequence[ChangeHistoryEntry],
    *,
    timezone_name: str = "Asia/Karachi",
) -> list[dict[str, Any]]:
    """Convert ChangeHistoryEntry records into display-ready dicts (newest first)."""
    rows: list[dict[str, Any]] = []
    for entry in reversed(list(entries)):
        op_val = entry.operation.value if hasattr(entry.operation, "value") else str(entry.operation)
        rows.append(
            {
                "Revision": f"Rev #{entry.revision_number}",
                "Timestamp (PKT)": format_karachi_timestamp(timezone_name, entry.timestamp),
                "Operation": op_val,
                "Actor": entry.actor,
                "Proposal ID": entry.proposal_id or "—",
                "Moved Activities": ", ".join(entry.moved_activity_ids) if entry.moved_activity_ids else "0",
                "Summary": entry.summary,
            }
        )
    return rows


def format_trace_badges(turn_result: AgentTurnResult) -> dict[str, Any]:
    """Extract real execution trace metrics for the dark-navy Co-Pilot strip without inventing values."""
    trace: AgentExecutionTrace = turn_result.trace
    solver_text = (
        ", ".join(trace.solver_statuses) if trace.solver_statuses else "No solver invoked"
    )
    if not trace.validation_outcomes:
        validator_text = "Not invoked"
    elif all(trace.validation_outcomes):
        validator_text = f"PASS ({len(trace.validation_outcomes)}/{len(trace.validation_outcomes)})"
    else:
        passed_cnt = sum(1 for v in trace.validation_outcomes if v)
        validator_text = f"FAIL ({passed_cnt}/{len(trace.validation_outcomes)} passed)"

    if turn_result.committed_revisions:
        action_text = "Committed Rev " + ", ".join(f"#{r}" for r in turn_result.committed_revisions)
        action_tone = "ok"
    elif turn_result.requires_human_approval and turn_result.latest_proposal_id:
        action_text = f"Staged {turn_result.latest_proposal_id} (Awaiting Human Approval)"
        action_tone = "warn"
    elif turn_result.status in ("error", "rate_limited") or trace.errors:
        action_text = f"Stopped ({turn_result.status})"
        action_tone = "err"
    else:
        action_text = f"Completed ({turn_result.execution_mode})"
        action_tone = "ok"

    model_used = trace.succeeded_model_name or trace.model_name
    if trace.used_fallback_model:
        model_label = f"{model_used} (fallback from {trace.primary_model_name})"
    else:
        model_label = model_used

    return {
        "model_label": model_label,
        "execution_mode": turn_result.execution_mode,
        "solver_text": solver_text,
        "validator_text": validator_text,
        "action_text": action_text,
        "action_tone": action_tone,
        "duration_ms": round(trace.total_duration_ms, 1),
        "tool_call_count": trace.tool_call_count,
        "api_request_count": trace.api_request_count,
        "partial_completion": turn_result.partial_completion,
        "committed_revisions": list(turn_result.committed_revisions),
        "pending_proposal_ids": list(trace.pending_proposal_ids),
    }


def export_timetable_csv(state: ScheduleState) -> str:
    """Export the active ScheduleState to CSV using Python stdlib csv and io."""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(
        [
            "revision_number",
            "timezone",
            "status",
            "day",
            "start_time",
            "end_time",
            "start_slot",
            "end_slot",
            "duration_minutes",
            "activity_id",
            "title",
            "group_id",
            "group_name",
            "group_size",
            "person_id",
            "person_name",
            "person_role",
            "co_person_ids",
            "co_person_names",
            "primary_resource_id",
            "primary_resource_name",
            "primary_resource_capacity",
            "additional_resource_ids",
            "additional_resource_names",
        ]
    )

    people_by_id = {p.id: p for p in state.people}
    groups_by_id = {g.id: g for g in state.groups}
    resources_by_id = {r.id: r for r in state.resources}
    activities_by_id = {a.id: a for a in state.activities}
    day_rank = {d: idx for idx, d in enumerate(DAY_ORDER)}

    sorted_assignments = sorted(
        state.assignments,
        key=lambda a: (day_rank.get(a.day, 99), a.start_slot, a.activity_id),
    )
    assigned_ids: set[str] = set()

    for assign in sorted_assignments:
        assigned_ids.add(assign.activity_id)
        act = activities_by_id.get(assign.activity_id)
        person = people_by_id.get(act.person_id) if act else None
        group = groups_by_id.get(act.group_id) if act else None
        row_co_ids, row_co_names = (
            _co_instructor_names(act, people_by_id) if act else ((), ())
        )
        prim_res = resources_by_id.get(assign.resource_id)
        add_names = [
            resources_by_id[rid].name if rid in resources_by_id else rid
            for rid in assign.additional_resource_ids
        ]
        dur_slots = act.duration_slots if act else (assign.end_slot - assign.start_slot)

        writer.writerow(
            [
                state.revision_number,
                state.timezone,
                "SCHEDULED",
                assign.day.value,
                format_slot_time(assign.start_slot),
                format_slot_time(assign.end_slot),
                assign.start_slot,
                assign.end_slot,
                dur_slots * 30,
                assign.activity_id,
                act.title if act else assign.activity_id,
                act.group_id if act else "",
                group.name if group else (act.group_id if act else ""),
                group.size if group else "",
                act.person_id if act else "",
                person.name if person else (act.person_id if act else ""),
                person.role if person else "",
                ";".join(row_co_ids),
                ";".join(row_co_names),
                assign.resource_id,
                prim_res.name if prim_res else assign.resource_id,
                prim_res.capacity if prim_res else "",
                ";".join(assign.additional_resource_ids),
                ";".join(add_names),
            ]
        )

    for act in state.activities:
        if act.id in assigned_ids:
            continue
        person = people_by_id.get(act.person_id)
        group = groups_by_id.get(act.group_id)
        row_co_ids, row_co_names = _co_instructor_names(act, people_by_id)
        writer.writerow(
            [
                state.revision_number,
                state.timezone,
                "UNSCHEDULED",
                "",
                "",
                "",
                "",
                "",
                act.duration_slots * 30,
                act.id,
                act.title,
                act.group_id,
                group.name if group else act.group_id,
                group.size if group else "",
                act.person_id,
                person.name if person else act.person_id,
                person.role if person else "",
                ";".join(row_co_ids),
                ";".join(row_co_names),
                "",
                "",
                "",
                "",
                "",
            ]
        )

    return buf.getvalue()


def export_printable_timetable_html(state: ScheduleState) -> str:
    """Render a standalone, print-ready HTML timetable with HTML-escaped entities and Jummah break."""
    esc = html.escape
    columns = build_timetable_grid(state)
    updated_str = format_karachi_timestamp(state.timezone, state.updated_at)
    assigned_ids = {a.activity_id for a in state.assignments}
    unscheduled = [a for a in state.activities if a.id not in assigned_ids]

    col_html_parts: list[str] = []
    for col in columns:
        cards_html: list[str] = []
        for card in col.cards:
            if card.kind == "jummah":
                cards_html.append(
                    f'<div class="jummah">'
                    f'<strong>{esc(card.title)}</strong><br/>'
                    f'<span>{esc(card.time_range)} · Mandatory Lockout ({esc(card.badge_text)})</span>'
                    f"</div>"
                )
            else:
                equip = (
                    f" + {', '.join(esc(x) for x in card.additional_resource_names)}"
                    if card.additional_resource_names
                    else ""
                )
                instructor_text = esc(card.person_name)
                if card.co_person_names:
                    instructor_text += " + " + ", ".join(
                        esc(name) for name in card.co_person_names
                    )
                cards_html.append(
                    f'<div class="card">'
                    f'<div class="meta"><span class="grp">{esc(card.group_name)}</span> '
                    f'<span>{esc(card.time_range)}</span></div>'
                    f'<div class="title">{esc(card.title)}</div>'
                    f'<div class="person">{instructor_text}</div>'
                    f'<div class="room">{esc(card.resource_name)}{equip}</div>'
                    f"</div>"
                )
        col_html_parts.append(
            f'<td valign="top">'
            f'<div class="day-hdr">{esc(col.day_name)} '
            f'<small>({col.session_count} sessions)</small></div>'
            f'{"".join(cards_html)}'
            f"</td>"
        )

    unscheduled_section = ""
    if unscheduled:
        items = "".join(
            f"<li><strong>{esc(a.title)}</strong> ({esc(a.id)}) — {a.duration_slots * 30} min</li>"
            for a in unscheduled
        )
        unscheduled_section = (
            f"<h3>Unscheduled Catalog Activities ({len(unscheduled)})</h3><ul>{items}</ul>"
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>ZeroClash Printable Timetable — Rev #{state.revision_number}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; color: #0F172A; margin: 24px; }}
  h1 {{ font-size: 20px; margin: 0 0 4px 0; }}
  .sub {{ font-size: 13px; color: #475569; margin-bottom: 16px; }}
  table {{ width: 100%; border-collapse: collapse; table-layout: fixed; }}
  td {{ border: 1px solid #CBD5E1; padding: 8px; width: 20%; }}
  .day-hdr {{ font-weight: 700; font-size: 14px; border-bottom: 2px solid #E2E8F0; padding-bottom: 6px; margin-bottom: 8px; }}
  .card {{ border: 1px solid #CBD5E1; border-left: 4px solid #1D4ED8; border-radius: 6px; padding: 6px 8px; margin-bottom: 8px; page-break-inside: avoid; }}
  .meta {{ font-size: 11px; color: #475569; display: flex; justify-content: space-between; margin-bottom: 3px; }}
  .grp {{ font-weight: 700; color: #1E40AF; }}
  .title {{ font-weight: 700; font-size: 13px; margin-bottom: 2px; }}
  .person, .room {{ font-size: 11px; color: #334155; }}
  .jummah {{ background: #ECFDF5; border: 1px dashed #059669; color: #065F46; border-radius: 6px; padding: 6px; margin-bottom: 8px; font-size: 11px; text-align: center; page-break-inside: avoid; }}
  @media print {{ body {{ margin: 8px; }} }}
</style>
</head>
<body>
  <h1>{esc(_export_heading(state))}</h1>
  <div class="sub">Revision #{state.revision_number} · Timezone: {esc(state.timezone)} · Updated: {esc(updated_str)} · Scheduled: {len(state.assignments)}/{len(state.activities)}</div>
  <table><tr>{"".join(col_html_parts)}</tr></table>
  {unscheduled_section}
</body>
</html>
"""


def is_demo_workspace(state: ScheduleState) -> bool:
    """Return True for the shipped CS department demonstration workspace."""
    return not state.subject_requirements and state.profile == InstitutionProfile()


def workspace_origin_label(state: ScheduleState) -> str:
    """Say whether the active workspace is shipped sample data or the user's own.

    The sample college is recognised by its name; renaming it makes it the user's own.
    """
    if is_demo_workspace(state) or state.profile.name == SAMPLE_COLLEGE_NAME:
        return "Loaded Demo Workspace"
    return "Your Institution"


def example_requests(state: ScheduleState) -> list[tuple[str, str, str]]:
    """Return `(key, chip_label, prompt_text)` examples that name real workspace entries."""
    group = state.groups[0].name if state.groups else "[section name]"
    teacher_id = state.activities[0].person_id if state.activities else ""
    teacher = next(
        (p.name for p in state.people if p.id == teacher_id),
        state.people[0].name if state.people else "[teacher name]",
    )
    days = list(state.profile.working_days)
    day = DAY_DISPLAY_NAMES[DayOfWeek.WED if DayOfWeek.WED in days else days[0]]
    return [
        (
            "roman_add",
            "Roman Urdu: add a class",
            f"{group} ke liye {day} ko {teacher} ki ek 90-minute extra lecture add kar "
            "dein, lekin doosri classes ko move na karein.",
        ),
        (
            "absence",
            "Teacher absence recovery",
            f"{teacher} {day} ko available nahi hain. Unki affected classes reschedule "
            "kar dein, lekin doosri classes ko move na karein.",
        ),
        (
            "new_college",
            "Create new college timetable",
            "Create a new intermediate college timetable for a Monday to Saturday week. "
            "Before creating it, ask me for any missing sections, teacher availability, "
            "rooms and subjects.",
        ),
    ]


def _export_heading(state: ScheduleState) -> str:
    """Return the printable heading for the active institution."""
    if is_demo_workspace(state):
        return f"{INSTITUTION_NAME} — {DEPARTMENT_NAME}"
    return state.profile.name


def build_slot_options() -> list[tuple[int, str]]:
    """Return `(slot_index, 'Slot N (HH:MM)')` pairs for slots 0..19."""
    return [(s, f"Slot {s:02d} ({format_slot_time(s)})") for s in range(SLOTS_PER_DAY)]


def format_activity_summary_table(state: ScheduleState) -> list[dict[str, Any]]:
    """Build display rows for the department course/lab catalog table."""
    people_by_id = {p.id: p for p in state.people}
    groups_by_id = {g.id: g for g in state.groups}
    resources_by_id = {r.id: r for r in state.resources}
    assign_by_act = {a.activity_id: a for a in state.assignments}

    rows: list[dict[str, Any]] = []
    for act in state.activities:
        assign = assign_by_act.get(act.id)
        person = people_by_id.get(act.person_id)
        group = groups_by_id.get(act.group_id)
        prim = resources_by_id.get(assign.resource_id) if assign else None
        add_names = (
            [resources_by_id[r].name if r in resources_by_id else r for r in assign.additional_resource_ids]
            if assign
            else []
        )
        _, row_co_names = _co_instructor_names(act, people_by_id)
        rows.append(
            {
                "Activity ID": act.id,
                "Course / Lab Title": act.title,
                "Section": group.name if group else act.group_id,
                "Instructor": person.name if person else act.person_id,
                "Co-Instructors": ", ".join(row_co_names) or "—",
                "Duration": f"{act.duration_slots * 30} min ({act.duration_slots} slots)",
                "Required Room Type": act.required_resource_type.value,
                "Equipment": ", ".join(rt.value for rt in act.additional_resource_types) or "—",
                "Current Placement": (
                    format_day_time(assign.day, assign.start_slot, assign.end_slot)
                    if assign
                    else "Unscheduled"
                ),
                "Assigned Room": (
                    f"{prim.name}" + (f" + {', '.join(add_names)}" if add_names else "")
                    if prim
                    else ("Unassigned" if assign is None else assign.resource_id)
                ),
            }
        )
    return rows
