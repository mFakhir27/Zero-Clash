"""Two-stage lexicographic OR-Tools CP-SAT scheduling engine.

Completely independent of Streamlit, Gemini, and Firestore.
"""

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
import time
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from ortools.sat.python import cp_model

from zeroclash.domain.disruption import (
    detect_affected_activity_ids,
    expand_windows,
    has_unavailability_entries,
    parse_extra_unavailability,
)
from zeroclash.domain.exceptions import EntityNotFoundError, ScheduleValidationError
from zeroclash.domain.models import (
    DAY_ORDER,
    SLOTS_PER_DAY,
    Activity,
    Assignment,
    DayOfWeek,
    Group,
    InstitutionProfile,
    OperationType,
    Person,
    Resource,
    ScheduleState,
    activity_instructor_ids,
    is_additional_resource_compatible,
    is_primary_resource_compatible,
    workload_violations,
)
from zeroclash.domain.requests import RepairScheduleRequest
from zeroclash.solver.status import (
    SolverOutcomeStatus,
    SolverResult,
    describe_solver_status,
    map_ortools_status,
)

DAY_TO_INDEX: dict[DayOfWeek, int] = {day: idx for idx, day in enumerate(DAY_ORDER)}
SLOT_STRIDE = 24  # Padded daily stride prevents cross-day interval overlap.

# Stage 2 preference weights (used only after Stage 1 fixes minimum disruption).
WEIGHT_ACTIVITY_DAY_PREF = 10
WEIGHT_PERSON_DAY_PREF = 5
WEIGHT_ACTIVITY_START_PREF = 10
WEIGHT_PERSON_WINDOW_PREF = 6
WEIGHT_PREFERRED_PRIMARY_RESOURCE = 12
WEIGHT_PREFERRED_ADDITIONAL_RESOURCE = 12
WEIGHT_TARGET_STABILITY = 1

# Stage 2 penalties for repeated weekly sessions of one subject for one group, applied per
# pair of sessions. The same-day penalty outweighs the largest day-dependent preference
# bonus (activity day + instructor day + instructor window = 21), so a shared preferred
# day does not pile every session onto it.
PENALTY_REPEAT_SAME_DAY = 25
PENALTY_REPEAT_BACK_TO_BACK = 15

# Stage 2 academic pacing penalties (soft optimization only; never weaken hard constraints).
PENALTY_SECTION_OVER_3_CONSECUTIVE = 28
PENALTY_TEACHER_ZERO_FREE_PERIODS = 24


@dataclass
class _ActivityVars:
    activity: Activity
    day_var: cp_model.IntVar
    start_var: cp_model.IntVar
    week_start_var: cp_model.IntVar
    primary_bools: dict[str, cp_model.IntVar]
    additional_bools: list[dict[str, cp_model.IntVar]]
    valid_day_start_pairs: list[tuple[int, int]]
    time_pref_table: list[tuple[int, int, int]]


@dataclass
class _BuiltModel:
    model: cp_model.CpModel
    activity_vars: dict[str, _ActivityVars]
    moved_vars: dict[str, cp_model.IntVar]
    time_pref_vars: dict[str, cp_model.IntVar]
    resource_pref_terms: list[cp_model.IntVar]
    repeat_penalty_terms: list[cp_model.LinearExpr]
    pacing_penalty_terms: list[cp_model.LinearExpr]
    target_stability_term: cp_model.IntVar | None = None


def _validate_timezone_state(state: ScheduleState) -> None:
    """Verify the schedule timezone matches the institution profile and loads cleanly.

    The default Pakistani profile declares Asia/Karachi, so behavior for it is unchanged.
    """
    if state.timezone != state.profile.timezone:
        raise ScheduleValidationError(
            [
                f"Institution timezone must be '{state.profile.timezone}' (the "
                f"institution profile's configured timezone), got '{state.timezone}'."
            ]
        )
    try:
        ZoneInfo(state.timezone)
    except ZoneInfoNotFoundError as exc:
        raise ScheduleValidationError(
            [f"Unknown IANA timezone identifier '{state.timezone}'."]
        ) from exc


def _resolve_operation_policy(
    state: ScheduleState,
    operation: OperationType | None,
    locked_activity_ids: set[str] | Iterable[str] | None,
    target_activity_id: str | None,
    affected_activity_ids: set[str] | Iterable[str] | None,
    allow_move_others: bool,
    extra_unavailability: RepairScheduleRequest | Mapping[str, Any] | None,
    baseline_map: dict[str, Assignment],
) -> tuple[set[str], set[str], set[str], SolverResult | None]:
    """Resolve locked IDs, disruption-tracked IDs, affected IDs, or early NO_CHANGES_NEEDED."""
    activities_by_id = {a.id: a for a in state.activities}

    if operation is None:
        locked = set(locked_activity_ids or ())
        return locked, set(baseline_map.keys()), set(), None

    if operation == OperationType.ADD:
        # ADD never moves any pre-existing scheduled activity regardless of allow_move_others.
        return set(baseline_map.keys()), set(baseline_map.keys()), set(), None

    if operation == OperationType.GENERATE:
        # Complete generation solves every activity in `state` together. Out-of-scope
        # activities are passed in `locked_activity_ids` and stay pinned to their baseline
        # placement; in-scope activities are placed freely so Stage 2 can optimize the
        # whole timetable instead of inheriting the previous one.
        locked = set(locked_activity_ids or ())
        for act_id in locked:
            if act_id not in activities_by_id:
                raise EntityNotFoundError("activity", act_id)
        tracked = locked & set(baseline_map.keys())
        return locked, tracked, set(), None

    if operation == OperationType.UPDATE:
        if not target_activity_id or target_activity_id not in activities_by_id:
            raise EntityNotFoundError("activity", str(target_activity_id))
        locked = set() if allow_move_others else (set(baseline_map.keys()) - {target_activity_id})
        # Exclude target activity from Stage 1 move count so target updates/preferences take effect.
        tracked = set(baseline_map.keys()) - {target_activity_id}
        return locked, tracked, {target_activity_id}, None

    # OperationType.REPAIR
    blocked_people, blocked_resources, blocked_groups = parse_extra_unavailability(
        extra_unavailability
    )
    has_disruption = has_unavailability_entries(
        blocked_people, blocked_resources, blocked_groups
    )

    if affected_activity_ids is not None:
        resolved_affected = set(affected_activity_ids)
    else:
        resolved_affected = detect_affected_activity_ids(state, extra_unavailability)
        if isinstance(extra_unavailability, RepairScheduleRequest) and extra_unavailability.affected_activity_ids:
            resolved_affected |= set(extra_unavailability.affected_activity_ids)

    for act_id in resolved_affected:
        if act_id not in activities_by_id:
            raise EntityNotFoundError("activity", act_id)

    if not has_disruption and not resolved_affected:
        raise ScheduleValidationError(
            [
                "REPAIR requires disruption information (extra_unavailability) "
                "or explicit affected_activity_ids."
            ]
        )

    if has_disruption and not resolved_affected:
        early_result = SolverResult(
            status=SolverOutcomeStatus.NO_CHANGES_NEEDED,
            assignments=[],
            affected_activity_ids=[],
            moved_activity_ids=[],
            solve_time_ms=0.0,
            message=describe_solver_status(SolverOutcomeStatus.NO_CHANGES_NEEDED),
        )
        return set(), set(), set(), early_result

    locked = set() if allow_move_others else (set(baseline_map.keys()) - resolved_affected)
    return locked, set(baseline_map.keys()), resolved_affected, None


def _compute_valid_day_start_pairs(
    activity: Activity,
    persons: Sequence[Person],
    group: Group,
    person_avail: set[tuple[DayOfWeek, int]],
    group_avail: set[tuple[DayOfWeek, int]],
    profile: InstitutionProfile,
    required_days: set[DayOfWeek] | None = None,
    required_start_slots: set[int] | None = None,
) -> tuple[list[tuple[int, int]], list[tuple[int, int, int]]]:
    """Precompute feasible (day_idx, start_slot) pairs and Stage 2 time-preference weights.

    `persons` is every instructor assigned to the activity (primary plus co-instructors),
    and `person_avail` must already be the INTERSECTION of their availability sets, so a
    (day, slot) pair is feasible only when all of them are simultaneously free.

    Stage 2 instructor preferences are scored by UNANIMITY rather than by summing: the day
    bonus is awarded once only if every instructor lists that day in `preferred_days`, and
    the window bonus once only if every instructor has preferred windows that all cover the
    activity's whole span. An instructor who states no preference does not "prefer" the slot
    and therefore withholds the bonus. With a single instructor both rules reduce exactly to
    the previous behavior, so existing optimal solutions and preference scores are unchanged.

    `required_days`/`required_start_slots`, when given, are explicit hard requirements
    (e.g. an unambiguous "on Tuesday" request) and filter out every other day/slot
    entirely, so Stage 1 disruption minimization cannot keep an old placement that
    violates them.
    """
    valid_pairs: list[tuple[int, int]] = []
    pref_table: list[tuple[int, int, int]] = []

    person_pref_window_sets = [expand_windows(p.preferred_windows) for p in persons]
    person_pref_window_slots: set[tuple[DayOfWeek, int]] = (
        set.intersection(*person_pref_window_sets)
        if person_pref_window_sets and all(person_pref_window_sets)
        else set()
    )
    person_pref_day_sets = [set(p.preferred_days) for p in persons]
    person_pref_days: set[DayOfWeek] = (
        set.intersection(*person_pref_day_sets) if person_pref_day_sets else set()
    )
    act_pref_days = set(activity.preferred_days)
    act_pref_starts = set(activity.preferred_start_slots)

    for day_idx, day in enumerate(DAY_ORDER):
        # Hard institution working week: a day the institution does not operate on is
        # not schedulable at all.
        if not profile.is_working_day(day):
            continue
        if required_days is not None and day not in required_days:
            continue
        for start_slot in range(0, SLOTS_PER_DAY - activity.duration_slots + 1):
            if required_start_slots is not None and start_slot not in required_start_slots:
                continue
            end_slot = start_slot + activity.duration_slots
            slots_range = range(start_slot, end_slot)

            # Hard institution operating window and every declared break window
            # (the default Pakistani profile declares the Friday 13:00-14:30 Jummah
            # prayer break, so this is identical to the previous behavior for it).
            if not profile.permits_placement(day, start_slot, activity.duration_slots):
                continue

            if not all((day, s) in person_avail and (day, s) in group_avail for s in slots_range):
                continue

            valid_pairs.append((day_idx, start_slot))

            score = 0
            if day in act_pref_days:
                score += WEIGHT_ACTIVITY_DAY_PREF
            if day in person_pref_days:
                score += WEIGHT_PERSON_DAY_PREF
            if start_slot in act_pref_starts:
                score += WEIGHT_ACTIVITY_START_PREF
            if person_pref_window_slots and all(
                (day, s) in person_pref_window_slots for s in slots_range
            ):
                score += WEIGHT_PERSON_WINDOW_PREF
            pref_table.append((day_idx, start_slot, score))

    return valid_pairs, pref_table


def _working_day_indices(profile: InstitutionProfile) -> list[int]:
    """Return the canonical day indices the institution actually operates on."""
    return sorted(DAY_TO_INDEX[day] for day in profile.working_days)


def _profile_forbidden_pairs(
    profile: InstitutionProfile, duration_slots: int
) -> list[tuple[int, int]]:
    """Return every (day_idx, start_slot) pair the institution profile forbids outright.

    This covers starts outside the daily operating window and any placement
    intersecting a declared break window. It is stated to CP-SAT as an explicit
    forbidden-assignment table in ADDITION to the allowed-assignment table, so a
    profile violation is impossible even if the allowed table were ever widened.

    Non-working days are excluded from `day_var`'s domain outright rather than listed
    here, which keeps the search space of a five-day institution exactly as small as it
    was before Saturday existed.
    """
    forbidden: list[tuple[int, int]] = []
    for day_idx in _working_day_indices(profile):
        day = DAY_ORDER[day_idx]
        for start_slot in range(SLOTS_PER_DAY):
            if not profile.permits_placement(day, start_slot, duration_slots):
                forbidden.append((day_idx, start_slot))
    return forbidden


def _institution_policy_label(profile: InstitutionProfile) -> str:
    """Describe the institution's own time policy for an infeasibility explanation."""
    parts = [
        f"the {'/'.join(d.value for d in profile.working_days)} working week",
        (
            f"the {profile.day_start_slot}-{profile.day_end_slot} daily operating "
            "window (slot indices)"
        ),
    ]
    if profile.breaks:
        parts.append(
            "the break window(s) "
            + ", ".join(f"{b.name} on {b.day.value}" for b in profile.breaks)
        )
    return ", ".join(parts)


def _build_unchanged_var(
    model: cp_model.CpModel,
    activity: Activity,
    base_a: Assignment,
    day_var: cp_model.IntVar,
    start_var: cp_model.IntVar,
    primary_bools: Mapping[str, cp_model.IntVar],
    additional_bools: list[dict[str, cp_model.IntVar]],
    valid_pairs: list[tuple[int, int]],
    prefix: str,
) -> cp_model.IntVar | None:
    """Create a boolean variable that is 1 iff activity keeps its exact baseline placement."""
    d_idx = DAY_TO_INDEX[base_a.day]
    baseline_possible = (
        (d_idx, base_a.start_slot) in valid_pairs
        and base_a.resource_id in primary_bools
        and len(base_a.additional_resource_ids) == len(additional_bools)
        and all(
            add_id in additional_bools[idx]
            for idx, add_id in enumerate(base_a.additional_resource_ids)
        )
    )
    if not baseline_possible:
        return None

    same_day = model.NewBoolVar(f"{prefix}_same_day_{activity.id}")
    model.Add(day_var == d_idx).OnlyEnforceIf(same_day)
    model.Add(day_var != d_idx).OnlyEnforceIf(same_day.Not())

    same_start = model.NewBoolVar(f"{prefix}_same_start_{activity.id}")
    model.Add(start_var == base_a.start_slot).OnlyEnforceIf(same_start)
    model.Add(start_var != base_a.start_slot).OnlyEnforceIf(same_start.Not())

    same_parts: list[cp_model.IntVar] = [
        same_day,
        same_start,
        primary_bools[base_a.resource_id],
    ]
    for idx, add_id in enumerate(base_a.additional_resource_ids):
        same_parts.append(additional_bools[idx][add_id])

    unchanged = model.NewBoolVar(f"{prefix}_unchanged_{activity.id}")
    model.AddBoolAnd(same_parts).OnlyEnforceIf(unchanged)
    model.AddBoolOr([p.Not() for p in same_parts]).OnlyEnforceIf(unchanged.Not())
    return unchanged


def _build_repeat_session_penalties(
    model: cp_model.CpModel,
    activity_vars: Mapping[str, _ActivityVars],
) -> list[cp_model.LinearExpr]:
    """Create SOFT penalty terms for clustered sessions of the same subject and group.

    Sessions are matched by (group_id, subject_requirement_id), never by title; an
    activity without a subject requirement is never matched. Penalizing every same-day
    pair spreads sessions as evenly as the hard constraints allow.

    Each indicator is only forced to 1 when its condition holds. That is sufficient
    because the objective penalizes it, and it adds no hard constraint on placement.
    """
    sessions_by_subject: dict[tuple[str, str], list[_ActivityVars]] = defaultdict(list)
    for avars in activity_vars.values():
        requirement_id = avars.activity.subject_requirement_id
        if requirement_id is not None:
            sessions_by_subject[(avars.activity.group_id, requirement_id)].append(avars)

    terms: list[cp_model.LinearExpr] = []
    for sessions in sessions_by_subject.values():
        for first, second in combinations(sessions, 2):
            pair = f"{first.activity.id}_{second.activity.id}"

            same_day = model.NewBoolVar(f"repeat_same_day_{pair}")
            model.Add(first.day_var != second.day_var).OnlyEnforceIf(same_day.Not())
            terms.append(same_day * PENALTY_REPEAT_SAME_DAY)

            # SLOT_STRIDE leaves a gap between days, so equality implies the same day.
            back_to_back = model.NewBoolVar(f"repeat_adjacent_{pair}")
            for earlier, later in ((first, second), (second, first)):
                model.Add(
                    earlier.week_start_var + earlier.activity.duration_slots
                    != later.week_start_var
                ).OnlyEnforceIf(back_to_back.Not())
            terms.append(back_to_back * PENALTY_REPEAT_BACK_TO_BACK)
    return terms


def _build_academic_pacing_penalties(
    model: cp_model.CpModel,
    state: ScheduleState,
    activity_vars: Mapping[str, _ActivityVars],
    person_avail_map: Mapping[str, set[tuple[DayOfWeek, int]]],
    working_day_indices: Sequence[int],
) -> list[cp_model.LinearExpr]:
    """Build Stage-2 soft penalties for section consecutive overload and zero-free-period teacher days.

    Both rules are strictly soft optimization objectives: they are never encoded as hard
    constraints and only penalize configurations that exceed pacing thresholds, so strict
    feasibility always takes precedence.
    """
    terms: list[cp_model.LinearExpr] = []

    # (a) Penalize any academic section having > 3 consecutive classes on the same day.
    by_group: dict[str, list[_ActivityVars]] = defaultdict(list)
    for avars in activity_vars.values():
        by_group[avars.activity.group_id].append(avars)

    for group_id, g_vars in by_group.items():
        n_group = len(g_vars)
        if n_group <= 3:
            continue

        valid_sets = [set(av.valid_day_start_pairs) for av in g_vars]
        chain_vars = [
            model.NewIntVar(1, n_group, f"chain_{group_id}_{idx}")
            for idx in range(n_group)
        ]
        has_edge = [False] * n_group
        for i in range(n_group):
            dur_i = g_vars[i].activity.duration_slots
            next_starts_i = {(d_idx, s + dur_i) for d_idx, s in valid_sets[i]}
            for j in range(n_group):
                if i == j or not (next_starts_i & valid_sets[j]):
                    continue
                has_edge[i] = True
                has_edge[j] = True
                adj = model.NewBoolVar(f"adj_{group_id}_{i}_{j}")
                model.Add(
                    g_vars[i].week_start_var + dur_i == g_vars[j].week_start_var
                ).OnlyEnforceIf(adj)
                model.Add(
                    g_vars[i].week_start_var + dur_i != g_vars[j].week_start_var
                ).OnlyEnforceIf(adj.Not())
                model.Add(chain_vars[j] >= chain_vars[i] + 1).OnlyEnforceIf(adj)

        for idx in range(n_group):
            if not has_edge[idx]:
                continue
            excess = model.NewIntVar(0, n_group - 3, f"consec_excess_{group_id}_{idx}")
            model.Add(excess >= chain_vars[idx] - 3)
            terms.append(excess * PENALTY_SECTION_OVER_3_CONSECUTIVE)

    # (b) Penalize any teacher having zero free periods on a day where they teach.
    profile = state.profile
    by_person: dict[str, list[_ActivityVars]] = defaultdict(list)
    for avars in activity_vars.values():
        for person_id in activity_instructor_ids(avars.activity):
            by_person[person_id].append(avars)

    for person in state.people:
        p_vars = by_person.get(person.id, [])
        if not p_vars:
            continue
        p_avail = person_avail_map.get(person.id, set())
        for d_idx in working_day_indices:
            day = DAY_ORDER[d_idx]
            day_avars = [
                av for av in p_vars if any(d == d_idx for d, _ in av.valid_day_start_pairs)
            ]
            if not day_avars:
                continue

            open_day_slots = profile.open_slots_for_day(day)
            avail_slot_count = sum(1 for slot in open_day_slots if (day, slot) in p_avail)
            if avail_slot_count <= 0:
                continue

            min_dur = min(av.activity.duration_slots for av in day_avars)
            min_free_slots = min(max(1, profile.default_period_slots), min_dur)
            max_comfortable_slots = avail_slot_count - min_free_slots
            possible_day_slots = sum(av.activity.duration_slots for av in day_avars)
            if possible_day_slots <= max_comfortable_slots:
                continue

            is_on_day_vars: list[cp_model.IntVar] = []
            for av in day_avars:
                on_day = model.NewBoolVar(f"pday_{person.id}_{d_idx}_{av.activity.id}")
                model.Add(av.day_var == d_idx).OnlyEnforceIf(on_day)
                model.Add(av.day_var != d_idx).OnlyEnforceIf(on_day.Not())
                is_on_day_vars.append(on_day)

            teaches_on_day = model.NewBoolVar(f"teaches_{person.id}_{d_idx}")
            model.AddMaxEquality(teaches_on_day, is_on_day_vars)

            scheduled_slots_expr = sum(
                av.activity.duration_slots * on_day
                for av, on_day in zip(day_avars, is_on_day_vars)
            )
            zero_free = model.NewBoolVar(f"zero_free_{person.id}_{d_idx}")
            model.Add(scheduled_slots_expr <= max_comfortable_slots).OnlyEnforceIf(
                [teaches_on_day, zero_free.Not()]
            )
            terms.append(zero_free * PENALTY_TEACHER_ZERO_FREE_PERIODS)

    return terms


def _build_cp_model(
    state: ScheduleState,
    people_by_id: Mapping[str, Person],
    groups_by_id: Mapping[str, Group],
    person_avail_map: Mapping[str, set[tuple[DayOfWeek, int]]],
    group_avail_map: Mapping[str, set[tuple[DayOfWeek, int]]],
    resource_avail_map: Mapping[str, set[tuple[DayOfWeek, int]]],
    locked_ids: set[str],
    disruption_tracked_ids: set[str],
    baseline_map: Mapping[str, Assignment],
    stability_target_id: str | None = None,
    required_days_map: Mapping[str, set[DayOfWeek]] | None = None,
    required_start_slots_map: Mapping[str, set[int]] | None = None,
    include_pacing_penalties: bool = False,
) -> tuple[_BuiltModel | None, str | None]:
    """Construct a fresh CP-SAT model encoding all hard constraints and move indicators."""
    profile = state.profile
    working_day_indices = _working_day_indices(profile)
    model = cp_model.CpModel()
    activity_vars: dict[str, _ActivityVars] = {}
    moved_vars: dict[str, cp_model.IntVar] = {}
    time_pref_vars: dict[str, cp_model.IntVar] = {}
    resource_pref_terms: list[cp_model.IntVar] = []
    target_stability_term: cp_model.IntVar | None = None

    person_intervals: dict[str, list[cp_model.IntervalVar]] = defaultdict(list)
    group_intervals: dict[str, list[cp_model.IntervalVar]] = defaultdict(list)
    resource_intervals: dict[str, list[cp_model.IntervalVar]] = defaultdict(list)

    for activity in state.activities:
        instructor_ids = activity_instructor_ids(activity)
        missing_instructors = [pid for pid in instructor_ids if pid not in people_by_id]
        if missing_instructors:
            return None, (
                f"Activity '{activity.id}' references unknown instructor(s) "
                f"{sorted(missing_instructors)}."
            )
        instructors = [people_by_id[pid] for pid in instructor_ids]
        group = groups_by_id[activity.group_id]

        compat_primary = [
            r
            for r in state.resources
            if is_primary_resource_compatible(r, activity.required_resource_type, group.size)
        ]
        if not compat_primary:
            return None, (
                f"No primary resource matches type '{activity.required_resource_type.value}' "
                f"and capacity >= {group.size} for activity '{activity.id}'."
            )

        compat_additional: list[list[Resource]] = []
        for idx, add_type in enumerate(activity.additional_resource_types):
            matching = [
                r for r in state.resources if is_additional_resource_compatible(r, (add_type,))
            ]
            if not matching:
                return None, (
                    f"No additional resource matches type '{add_type.value}' "
                    f"(slot {idx}) for activity '{activity.id}'."
                )
            compat_additional.append(matching)

        req_days = (required_days_map or {}).get(activity.id)
        req_slots = (required_start_slots_map or {}).get(activity.id)
        # Every instructor must be simultaneously free, so intersect their availability.
        simultaneous_person_avail = set.intersection(
            *[person_avail_map[pid] for pid in instructor_ids]
        )
        valid_pairs, pref_table = _compute_valid_day_start_pairs(
            activity=activity,
            persons=instructors,
            group=group,
            person_avail=simultaneous_person_avail,
            group_avail=group_avail_map[group.id],
            profile=profile,
            required_days=req_days,
            required_start_slots=req_slots,
        )
        if not valid_pairs:
            instructor_label = (
                f"instructor '{instructors[0].name}'"
                if len(instructors) == 1
                else (
                    f"all {len(instructors)} instructors ("
                    + ", ".join(p.name for p in instructors)
                    + ") simultaneously"
                )
            )
            policy_label = _institution_policy_label(profile)
            if req_days or req_slots:
                return None, (
                    "No feasible day/time window satisfies the explicit required "
                    f"day(s) {sorted(d.value for d in req_days) if req_days else 'any'} "
                    f"and/or start slot(s) {sorted(req_slots) if req_slots else 'any'} "
                    f"given the availability of {instructor_label}, the student group, "
                    f"and {policy_label} for activity '{activity.id}'."
                )
            return None, (
                "No feasible day/time window respects the availability of "
                f"{instructor_label}, the student group, and {policy_label} "
                f"for activity '{activity.id}'."
            )

        # day_var ranges over the institution's working days only: a non-working day is
        # not merely forbidden, it is absent from the domain.
        day_var = model.NewIntVarFromDomain(
            cp_model.Domain.FromValues(working_day_indices), f"day_{activity.id}"
        )
        start_var = model.NewIntVar(0, SLOTS_PER_DAY - 1, f"start_{activity.id}")

        # Explicit daily bound: start_slot + duration_slots <= 20.
        model.Add(start_var + activity.duration_slots <= SLOTS_PER_DAY)

        # Explicit institution working-week, operating-window, and break forbidden
        # assignments.
        forbidden_pairs = _profile_forbidden_pairs(profile, activity.duration_slots)
        if forbidden_pairs:
            model.AddForbiddenAssignments([day_var, start_var], forbidden_pairs)

        model.AddAllowedAssignments([day_var, start_var], valid_pairs)

        max_score = max(row[2] for row in pref_table)
        time_pref_var = model.NewIntVar(0, max(0, max_score), f"tpref_{activity.id}")
        model.AddAllowedAssignments([day_var, start_var, time_pref_var], pref_table)
        time_pref_vars[activity.id] = time_pref_var

        week_start = model.NewIntVar(
            0, (max(working_day_indices) + 1) * SLOT_STRIDE - 1, f"wstart_{activity.id}"
        )
        model.Add(week_start == day_var * SLOT_STRIDE + start_var)

        # One no-overlap interval per instructor: a co-instructor's other class blocks
        # this slot exactly as the primary instructor's does.
        for instructor_id in instructor_ids:
            person_intervals[instructor_id].append(
                model.NewIntervalVar(
                    week_start,
                    activity.duration_slots,
                    week_start + activity.duration_slots,
                    f"p_int_{activity.id}_{instructor_id}",
                )
            )
        group_intervals[group.id].append(
            model.NewIntervalVar(
                week_start,
                activity.duration_slots,
                week_start + activity.duration_slots,
                f"g_int_{activity.id}",
            )
        )

        # Collect all boolean choices per resource_id within this activity to forbid duplicates.
        per_activity_res_bools: dict[str, list[cp_model.IntVar]] = defaultdict(list)

        primary_bools: dict[str, cp_model.IntVar] = {}
        pref_primary_set = set(activity.preferred_resource_ids)
        for res in compat_primary:
            bvar = model.NewBoolVar(f"prim_{activity.id}_{res.id}")
            primary_bools[res.id] = bvar
            per_activity_res_bools[res.id].append(bvar)

            resource_intervals[res.id].append(
                model.NewOptionalIntervalVar(
                    week_start,
                    activity.duration_slots,
                    week_start + activity.duration_slots,
                    bvar,
                    f"r_prim_int_{activity.id}_{res.id}",
                )
            )
            res_avail = resource_avail_map[res.id]
            invalid_res_pairs = [
                (d_idx, s, 1)
                for d_idx, s in valid_pairs
                if not all(
                    (DAY_ORDER[d_idx], slot) in res_avail
                    for slot in range(s, s + activity.duration_slots)
                )
            ]
            if invalid_res_pairs:
                model.AddForbiddenAssignments([day_var, start_var, bvar], invalid_res_pairs)

            if res.id in pref_primary_set:
                resource_pref_terms.append(bvar * WEIGHT_PREFERRED_PRIMARY_RESOURCE)

        model.AddExactlyOne(list(primary_bools.values()))

        additional_bools: list[dict[str, cp_model.IntVar]] = []
        pref_add_set = set(activity.preferred_additional_resource_ids)
        for idx, matching_resources in enumerate(compat_additional):
            slot_bools: dict[str, cp_model.IntVar] = {}
            for res in matching_resources:
                bvar = model.NewBoolVar(f"add_{activity.id}_{idx}_{res.id}")
                slot_bools[res.id] = bvar
                per_activity_res_bools[res.id].append(bvar)

                resource_intervals[res.id].append(
                    model.NewOptionalIntervalVar(
                        week_start,
                        activity.duration_slots,
                        week_start + activity.duration_slots,
                        bvar,
                        f"r_add_int_{activity.id}_{idx}_{res.id}",
                    )
                )
                res_avail = resource_avail_map[res.id]
                invalid_res_pairs = [
                    (d_idx, s, 1)
                    for d_idx, s in valid_pairs
                    if not all(
                        (DAY_ORDER[d_idx], slot) in res_avail
                        for slot in range(s, s + activity.duration_slots)
                    )
                ]
                if invalid_res_pairs:
                    model.AddForbiddenAssignments([day_var, start_var, bvar], invalid_res_pairs)

                if res.id in pref_add_set:
                    resource_pref_terms.append(bvar * WEIGHT_PREFERRED_ADDITIONAL_RESOURCE)

            model.AddExactlyOne(list(slot_bools.values()))
            additional_bools.append(slot_bools)

        # Forbid assigning the same resource twice within one activity.
        for bool_list in per_activity_res_bools.values():
            if len(bool_list) > 1:
                model.AddAtMostOne(bool_list)

        activity_vars[activity.id] = _ActivityVars(
            activity=activity,
            day_var=day_var,
            start_var=start_var,
            week_start_var=week_start,
            primary_bools=primary_bools,
            additional_bools=additional_bools,
            valid_day_start_pairs=valid_pairs,
            time_pref_table=pref_table,
        )

        # Apply locking constraint if activity is frozen.
        if activity.id in locked_ids and activity.id in baseline_map:
            base_a = baseline_map[activity.id]
            d_idx = DAY_TO_INDEX[base_a.day]
            if (d_idx, base_a.start_slot) not in valid_pairs:
                return None, (
                    f"Locked activity '{activity.id}' violates availability or Jummah constraints "
                    f"at {base_a.day.value} slot {base_a.start_slot}."
                )
            if base_a.resource_id not in primary_bools:
                return None, (
                    f"Locked activity '{activity.id}' primary resource '{base_a.resource_id}' "
                    "is incompatible."
                )
            if len(base_a.additional_resource_ids) != len(additional_bools):
                return None, (
                    f"Locked activity '{activity.id}' additional resource count does not match "
                    "activity definition."
                )

            model.Add(day_var == d_idx)
            model.Add(start_var == base_a.start_slot)
            model.Add(primary_bools[base_a.resource_id] == 1)
            for idx, add_id in enumerate(base_a.additional_resource_ids):
                if add_id not in additional_bools[idx]:
                    return None, (
                        f"Locked activity '{activity.id}' additional resource '{add_id}' "
                        f"at slot {idx} is incompatible."
                    )
                model.Add(additional_bools[idx][add_id] == 1)

        # Build disruption indicator for Stage 1 minimization.
        if activity.id in disruption_tracked_ids and activity.id in baseline_map:
            base_a = baseline_map[activity.id]
            unchanged = _build_unchanged_var(
                model=model,
                activity=activity,
                base_a=base_a,
                day_var=day_var,
                start_var=start_var,
                primary_bools=primary_bools,
                additional_bools=additional_bools,
                valid_pairs=valid_pairs,
                prefix="disrupt",
            )
            moved_var = model.NewBoolVar(f"moved_{activity.id}")
            if unchanged is None:
                model.Add(moved_var == 1)
            else:
                model.Add(moved_var + unchanged == 1)

            moved_vars[activity.id] = moved_var

        if stability_target_id == activity.id and activity.id in baseline_map:
            target_stability_term = _build_unchanged_var(
                model=model,
                activity=activity,
                base_a=baseline_map[activity.id],
                day_var=day_var,
                start_var=start_var,
                primary_bools=primary_bools,
                additional_bools=additional_bools,
                valid_pairs=valid_pairs,
                prefix="target",
            )

    # Global NoOverlap constraints for people, student sections, and every room/equipment resource.
    for intervals in person_intervals.values():
        if len(intervals) > 1:
            model.AddNoOverlap(intervals)
    for intervals in group_intervals.values():
        if len(intervals) > 1:
            model.AddNoOverlap(intervals)
    for intervals in resource_intervals.values():
        if len(intervals) > 1:
            model.AddNoOverlap(intervals)

    pacing_penalty_terms = (
        _build_academic_pacing_penalties(
            model=model,
            state=state,
            activity_vars=activity_vars,
            person_avail_map=person_avail_map,
            working_day_indices=working_day_indices,
        )
        if include_pacing_penalties
        else []
    )

    return (
        _BuiltModel(
            model=model,
            activity_vars=activity_vars,
            moved_vars=moved_vars,
            time_pref_vars=time_pref_vars,
            resource_pref_terms=resource_pref_terms,
            repeat_penalty_terms=_build_repeat_session_penalties(model, activity_vars),
            pacing_penalty_terms=pacing_penalty_terms,
            target_stability_term=target_stability_term,
        ),
        None,
    )


def _extract_assignments(
    solver: cp_model.CpSolver,
    built: _BuiltModel,
) -> list[Assignment]:
    """Materialize concrete Assignment objects from a solved CP-SAT instance."""
    assignments: list[Assignment] = []
    for act_id, avars in built.activity_vars.items():
        day = DAY_ORDER[solver.Value(avars.day_var)]
        start_slot = solver.Value(avars.start_var)
        end_slot = start_slot + avars.activity.duration_slots

        primary_id = next(
            res_id for res_id, bvar in avars.primary_bools.items() if solver.Value(bvar) == 1
        )
        additional_ids = [
            next(res_id for res_id, bvar in slot_bools.items() if solver.Value(bvar) == 1)
            for slot_bools in avars.additional_bools
        ]

        assignments.append(
            Assignment(
                activity_id=act_id,
                day=day,
                start_slot=start_slot,
                end_slot=end_slot,
                resource_id=primary_id,
                additional_resource_ids=additional_ids,
            )
        )
    return assignments


def _apply_hints(
    built: _BuiltModel,
    solution_assignments: list[Assignment],
) -> None:
    """Warm-start Stage 2 model with the valid solution found in Stage 1."""
    sol_by_id = {a.activity_id: a for a in solution_assignments}
    for act_id, avars in built.activity_vars.items():
        sol = sol_by_id.get(act_id)
        if sol is None:
            continue
        built.model.AddHint(avars.day_var, DAY_TO_INDEX[sol.day])
        built.model.AddHint(avars.start_var, sol.start_slot)
        for res_id, bvar in avars.primary_bools.items():
            built.model.AddHint(bvar, 1 if res_id == sol.resource_id else 0)
        for idx, slot_bools in enumerate(avars.additional_bools):
            chosen = sol.additional_resource_ids[idx]
            for res_id, bvar in slot_bools.items():
                built.model.AddHint(bvar, 1 if res_id == chosen else 0)


def _compute_moved_activity_ids(
    assignments: list[Assignment],
    baseline_map: Mapping[str, Assignment],
) -> list[str]:
    """Identify baseline activities whose concrete placement changed."""
    moved: list[str] = []
    for assignment in assignments:
        base = baseline_map.get(assignment.activity_id)
        if base is not None and assignment.placement_signature() != base.placement_signature():
            moved.append(assignment.activity_id)
    return moved


def _compute_preference_score(
    solver: cp_model.CpSolver,
    built: _BuiltModel,
) -> int:
    """Evaluate total Stage 2 preference score on a solved CP-SAT model."""
    total = sum(solver.Value(var) for var in built.time_pref_vars.values())
    for term in built.resource_pref_terms:
        total += solver.Value(term)
    return int(total)


def solve_schedule(
    state: ScheduleState,
    operation: OperationType | None = None,
    locked_activity_ids: set[str] | Iterable[str] | None = None,
    target_activity_id: str | None = None,
    affected_activity_ids: set[str] | Iterable[str] | None = None,
    allow_move_others: bool = False,
    extra_unavailability: RepairScheduleRequest | Mapping[str, Any] | None = None,
    baseline_assignments: Mapping[str, Assignment] | None = None,
    timeout_seconds: float = 5.0,
    required_days: Iterable[DayOfWeek] | None = None,
    required_start_slots: Iterable[int] | None = None,
    required_days_by_activity: Mapping[str, Iterable[DayOfWeek]] | None = None,
    required_start_slots_by_activity: Mapping[str, Iterable[int]] | None = None,
) -> SolverResult:
    """Solve schedule using hard constraints and two-stage lexicographic optimization.

    `required_days`/`required_start_slots`, when given alongside `target_activity_id`,
    are explicit hard requirements applied only to that one activity (e.g. an ADD/UPDATE
    request that unambiguously says "on Tuesday") and are enforced as a hard CP-SAT
    filter in both stages, so Stage 1 disruption minimization cannot keep an old
    placement that violates them.

    `required_days_by_activity`/`required_start_slots_by_activity` express the same hard
    requirements for several activities at once (used by complete timetable generation,
    where there is no single target activity). Per-activity entries take precedence over
    the single-target `required_days`/`required_start_slots` for the same activity.
    """
    wall_start = time.perf_counter()
    _validate_timezone_state(state)

    baseline_map = (
        dict(baseline_assignments)
        if baseline_assignments is not None
        else {a.activity_id: a for a in state.assignments}
    )

    required_days_set = set(required_days) if required_days else None
    required_start_slots_set = set(required_start_slots) if required_start_slots else None
    required_days_map: dict[str, set[DayOfWeek]] = (
        {target_activity_id: required_days_set}
        if target_activity_id and required_days_set
        else {}
    )
    required_start_slots_map: dict[str, set[int]] = (
        {target_activity_id: required_start_slots_set}
        if target_activity_id and required_start_slots_set
        else {}
    )
    for act_id, days in (required_days_by_activity or {}).items():
        day_set = set(days)
        if day_set:
            required_days_map[act_id] = day_set
    for act_id, slots in (required_start_slots_by_activity or {}).items():
        slot_set = set(slots)
        if slot_set:
            required_start_slots_map[act_id] = slot_set

    locked_ids, disruption_tracked_ids, affected_ids, early_result = _resolve_operation_policy(
        state=state,
        operation=operation,
        locked_activity_ids=locked_activity_ids,
        target_activity_id=target_activity_id,
        affected_activity_ids=affected_activity_ids,
        allow_move_others=allow_move_others,
        extra_unavailability=extra_unavailability,
        baseline_map=baseline_map,
    )
    if early_result is not None:
        early_result.solve_time_ms = (time.perf_counter() - wall_start) * 1000.0
        return early_result

    if not state.activities:
        return SolverResult(
            status=SolverOutcomeStatus.OPTIMAL,
            assignments=[],
            affected_activity_ids=sorted(affected_ids),
            moved_activity_ids=[],
            stage1_status=SolverOutcomeStatus.OPTIMAL,
            stage2_status=SolverOutcomeStatus.OPTIMAL,
            stage1_moved_count=0,
            preference_score=0,
            solve_time_ms=(time.perf_counter() - wall_start) * 1000.0,
            message=describe_solver_status(SolverOutcomeStatus.OPTIMAL),
        )

    people_by_id = {p.id: p for p in state.people}
    groups_by_id = {g.id: g for g in state.groups}
    for activity in state.activities:
        for instructor_id in activity_instructor_ids(activity):
            if instructor_id not in people_by_id:
                raise EntityNotFoundError("person", instructor_id)
        if activity.group_id not in groups_by_id:
            raise EntityNotFoundError("group", activity.group_id)

    # Instructor assignments are fixed inputs to this model, so a recorded weekly limit
    # is decided by arithmetic: no placement of these classes could satisfy it.
    overloaded = workload_violations(state.people, state.activities)
    if overloaded:
        return SolverResult(
            status=SolverOutcomeStatus.INFEASIBLE,
            assignments=[],
            affected_activity_ids=sorted(affected_ids),
            moved_activity_ids=[],
            solve_time_ms=(time.perf_counter() - wall_start) * 1000.0,
            message=" ".join(overloaded),
        )

    blocked_people, blocked_resources, blocked_groups = parse_extra_unavailability(
        extra_unavailability
    )
    person_avail_map = {
        p.id: expand_windows(p.availability) - blocked_people.get(p.id, set())
        for p in state.people
    }
    group_avail_map = {
        g.id: expand_windows(g.availability) - blocked_groups.get(g.id, set())
        for g in state.groups
    }
    resource_avail_map = {
        r.id: expand_windows(r.operating_hours) - blocked_resources.get(r.id, set())
        for r in state.resources
    }

    safe_timeout = max(0.0, timeout_seconds)
    stage1_timeout = safe_timeout * 0.5
    stage2_timeout = max(0.0, safe_timeout - stage1_timeout)

    # ---------------- STAGE 1: Minimize existing activities moved ----------------
    stability_id = target_activity_id if operation == OperationType.UPDATE else None
    built1, build_err = _build_cp_model(
        state=state,
        people_by_id=people_by_id,
        groups_by_id=groups_by_id,
        person_avail_map=person_avail_map,
        group_avail_map=group_avail_map,
        resource_avail_map=resource_avail_map,
        locked_ids=locked_ids,
        disruption_tracked_ids=disruption_tracked_ids,
        baseline_map=baseline_map,
        stability_target_id=stability_id,
        required_days_map=required_days_map,
        required_start_slots_map=required_start_slots_map,
    )
    if built1 is None:
        return SolverResult(
            status=SolverOutcomeStatus.INFEASIBLE,
            assignments=[],
            affected_activity_ids=sorted(affected_ids),
            moved_activity_ids=[],
            stage1_status=SolverOutcomeStatus.INFEASIBLE,
            solve_time_ms=(time.perf_counter() - wall_start) * 1000.0,
            message=build_err or describe_solver_status(SolverOutcomeStatus.INFEASIBLE),
        )

    if built1.moved_vars:
        built1.model.Minimize(sum(built1.moved_vars.values()))

    solver1 = cp_model.CpSolver()
    solver1.parameters.max_time_in_seconds = stage1_timeout
    raw_status1 = solver1.Solve(built1.model)
    stage1_status = map_ortools_status(raw_status1)

    if stage1_status not in (SolverOutcomeStatus.OPTIMAL, SolverOutcomeStatus.FEASIBLE):
        return SolverResult(
            status=stage1_status,
            assignments=[],
            affected_activity_ids=sorted(affected_ids),
            moved_activity_ids=[],
            stage1_status=stage1_status,
            solve_time_ms=(time.perf_counter() - wall_start) * 1000.0,
            message=describe_solver_status(stage1_status),
        )

    stage1_assignments = _extract_assignments(solver1, built1)
    stage1_moved_count = sum(solver1.Value(var) for var in built1.moved_vars.values())

    # ---------------- STAGE 2: Optimize preferences within moved bound -----------
    built2, _ = _build_cp_model(
        state=state,
        people_by_id=people_by_id,
        groups_by_id=groups_by_id,
        person_avail_map=person_avail_map,
        group_avail_map=group_avail_map,
        resource_avail_map=resource_avail_map,
        locked_ids=locked_ids,
        disruption_tracked_ids=disruption_tracked_ids,
        baseline_map=baseline_map,
        stability_target_id=stability_id,
        required_days_map=required_days_map,
        required_start_slots_map=required_start_slots_map,
        include_pacing_penalties=True,
    )
    assert built2 is not None  # Identical hard constraints to built1.

    _apply_hints(built2, stage1_assignments)

    if built2.moved_vars:
        total_moved_expr = sum(built2.moved_vars.values())
        if stage1_status == SolverOutcomeStatus.OPTIMAL:
            built2.model.Add(total_moved_expr == stage1_moved_count)
        else:
            # Stage 1 was only FEASIBLE: cap moved count at incumbent and never claim global optimality.
            built2.model.Add(total_moved_expr <= stage1_moved_count)

    pref_expr = sum(built2.time_pref_vars.values()) + sum(built2.resource_pref_terms)
    if built2.target_stability_term is not None:
        pref_expr = pref_expr + built2.target_stability_term * WEIGHT_TARGET_STABILITY
    pref_expr = pref_expr - sum(built2.repeat_penalty_terms) - sum(built2.pacing_penalty_terms)
    if stage1_status == SolverOutcomeStatus.FEASIBLE and built2.moved_vars:
        built2.model.Maximize(pref_expr - 1000 * sum(built2.moved_vars.values()))
    else:
        built2.model.Maximize(pref_expr)

    solver2 = cp_model.CpSolver()
    solver2.parameters.max_time_in_seconds = stage2_timeout
    raw_status2 = solver2.Solve(built2.model)
    stage2_status = map_ortools_status(raw_status2)

    if stage2_status in (SolverOutcomeStatus.OPTIMAL, SolverOutcomeStatus.FEASIBLE):
        final_assignments = _extract_assignments(solver2, built2)
        pref_score = _compute_preference_score(solver2, built2)
        if (
            stage1_status == SolverOutcomeStatus.OPTIMAL
            and stage2_status == SolverOutcomeStatus.OPTIMAL
        ):
            final_status = SolverOutcomeStatus.OPTIMAL
        else:
            final_status = SolverOutcomeStatus.FEASIBLE
        message = describe_solver_status(final_status)
    else:
        # Stage 2 hit timeout/UNKNOWN without returning a new solution; preserve Stage 1 solution.
        final_assignments = stage1_assignments
        pref_score = _compute_preference_score(solver1, built1)
        final_status = SolverOutcomeStatus.FEASIBLE
        message = (
            "Stage 1 found a valid schedule, while Stage 2 preference optimization "
            f"ended with {stage2_status.value}; returning Stage 1 solution as FEASIBLE."
        )

    moved_ids = _compute_moved_activity_ids(final_assignments, baseline_map)
    return SolverResult(
        status=final_status,
        assignments=final_assignments,
        affected_activity_ids=sorted(affected_ids),
        moved_activity_ids=moved_ids,
        stage1_status=stage1_status,
        stage2_status=stage2_status,
        stage1_moved_count=stage1_moved_count,
        preference_score=pref_score,
        solve_time_ms=(time.perf_counter() - wall_start) * 1000.0,
        message=message,
    )
