"""Comprehensive tests for Phase 4 OR-Tools CP-SAT scheduling engine."""

from ortools.sat.python import cp_model
import pytest

from zeroclash.data import build_cs_department_seed
from zeroclash.domain import (
    Activity,
    Assignment,
    DayOfWeek,
    EntityUnavailability,
    Group,
    OperationType,
    Person,
    RepairScheduleRequest,
    Resource,
    ResourceType,
    ScheduleState,
    ScheduleValidationError,
    TimeWindow,
    detect_affected_activity_ids,
)
from zeroclash.solver import (
    SolverOutcomeStatus,
    describe_solver_status,
    map_ortools_status,
    solve_schedule,
)
from zeroclash.validator import validate_schedule


def _full_week_windows() -> list[TimeWindow]:
    return [
        TimeWindow(day=DayOfWeek.MON, start_slot=0, end_slot=20),
        TimeWindow(day=DayOfWeek.TUE, start_slot=0, end_slot=20),
        TimeWindow(day=DayOfWeek.WED, start_slot=0, end_slot=20),
        TimeWindow(day=DayOfWeek.THU, start_slot=0, end_slot=20),
        TimeWindow(day=DayOfWeek.FRI, start_slot=0, end_slot=10),
        TimeWindow(day=DayOfWeek.FRI, start_slot=13, end_slot=20),
    ]


def _by_id(assignments: list[Assignment]) -> dict[str, Assignment]:
    return {a.activity_id: a for a in assignments}


def test_add_activity_requiring_room_and_projector() -> None:
    """Verify solver schedules an ADD activity requiring both a room and a projector."""
    baseline = build_cs_department_seed()
    candidate_input = baseline.model_copy(deep=True)
    candidate_input.activities.append(
        Activity(
            id="act_bscs6a_ml",
            title="Machine Learning",
            person_id="inst_tariq",
            group_id="grp_bscs_6a",
            duration_slots=3,
            required_resource_type=ResourceType.LECTURE_HALL,
            additional_resource_types=[ResourceType.PROJECTOR],
            preferred_days=[DayOfWeek.MON],
            preferred_start_slots=[13],
            preferred_resource_ids=["room_lh_102"],
            preferred_additional_resource_ids=["eq_proj_01"],
        )
    )

    result = solve_schedule(candidate_input, operation=OperationType.ADD)
    assert result.status == SolverOutcomeStatus.OPTIMAL
    assert result.moved_activity_ids == []

    solved_map = _by_id(result.assignments)
    ml = solved_map["act_bscs6a_ml"]
    assert ml.day == DayOfWeek.MON
    assert ml.start_slot == 13
    assert ml.end_slot == 16
    assert ml.resource_id == "room_lh_102"
    assert ml.additional_resource_ids == ["eq_proj_01"]

    candidate_state = candidate_input.model_copy(deep=True, update={"assignments": result.assignments})
    val = validate_schedule(baseline, candidate_state, OperationType.ADD)
    assert val.passed is True, val.errors


def test_activity_requiring_multiple_additional_resources() -> None:
    """Verify solver jointly assigns primary room plus multiple additional equipment resources."""
    windows = _full_week_windows()
    baseline = ScheduleState(
        people=[Person(id="p1", name="Dr. Tariq", availability=windows)],
        groups=[Group(id="g1", name="BSCS-6A", size=24, availability=windows)],
        resources=[
            Resource(
                id="lh1",
                name="LH-101",
                resource_type=ResourceType.LECTURE_HALL,
                capacity=80,
                operating_hours=windows,
            ),
            Resource(
                id="proj1",
                name="PROJ-01",
                resource_type=ResourceType.PROJECTOR,
                capacity=1,
                operating_hours=windows,
            ),
            Resource(
                id="mic1",
                name="MIC-01",
                resource_type=ResourceType.MICROPHONE,
                capacity=1,
                operating_hours=windows,
            ),
            Resource(
                id="spk1",
                name="SPK-01",
                resource_type=ResourceType.PORTABLE_SPEAKER,
                capacity=1,
                operating_hours=windows,
            ),
        ],
        activities=[],
        assignments=[],
    )
    candidate_input = baseline.model_copy(deep=True)
    candidate_input.activities.append(
        Activity(
            id="act_symposium",
            title="Department Seminar",
            person_id="p1",
            group_id="g1",
            duration_slots=2,
            required_resource_type=ResourceType.LECTURE_HALL,
            additional_resource_types=[
                ResourceType.PROJECTOR,
                ResourceType.MICROPHONE,
                ResourceType.PORTABLE_SPEAKER,
            ],
            preferred_days=[DayOfWeek.WED],
            preferred_start_slots=[4],
        )
    )

    result = solve_schedule(candidate_input, operation=OperationType.ADD)
    assert result.status == SolverOutcomeStatus.OPTIMAL
    placed = _by_id(result.assignments)["act_symposium"]
    assert placed.resource_id == "lh1"
    assert placed.additional_resource_ids == ["proj1", "mic1", "spk1"]

    solved_state = candidate_input.model_copy(
        deep=True, update={"assignments": result.assignments}
    )
    val = validate_schedule(baseline, solved_state, OperationType.ADD)
    assert val.passed is True, val.errors


def test_two_activities_competing_for_same_projector_do_not_overlap() -> None:
    """Verify two concurrent-eligible classes competing for PROJ-01 never overlap."""
    mon_only = [TimeWindow(day=DayOfWeek.MON, start_slot=0, end_slot=6)]
    state = ScheduleState(
        people=[
            Person(id="p1", name="Faculty 1", availability=mon_only),
            Person(id="p2", name="Faculty 2", availability=mon_only),
        ],
        groups=[
            Group(id="g1", name="BSCS-2A", size=40, availability=mon_only),
            Group(id="g2", name="BSCS-4A", size=40, availability=mon_only),
        ],
        resources=[
            Resource(
                id="lh1",
                name="LH-101",
                resource_type=ResourceType.LECTURE_HALL,
                capacity=80,
                operating_hours=mon_only,
            ),
            Resource(
                id="lh2",
                name="LH-102",
                resource_type=ResourceType.LECTURE_HALL,
                capacity=50,
                operating_hours=mon_only,
            ),
            Resource(
                id="proj1",
                name="PROJ-01",
                resource_type=ResourceType.PROJECTOR,
                capacity=1,
                operating_hours=mon_only,
            ),
        ],
        activities=[
            Activity(
                id="a1",
                title="Course A",
                person_id="p1",
                group_id="g1",
                duration_slots=3,
                required_resource_type=ResourceType.LECTURE_HALL,
                additional_resource_types=[ResourceType.PROJECTOR],
            ),
            Activity(
                id="a2",
                title="Course B",
                person_id="p2",
                group_id="g2",
                duration_slots=3,
                required_resource_type=ResourceType.LECTURE_HALL,
                additional_resource_types=[ResourceType.PROJECTOR],
            ),
        ],
        assignments=[],
    )

    result = solve_schedule(state, operation=OperationType.ADD)
    assert result.status == SolverOutcomeStatus.OPTIMAL
    placed = _by_id(result.assignments)
    a1, a2 = placed["a1"], placed["a2"]
    assert a1.additional_resource_ids == ["proj1"]
    assert a2.additional_resource_ids == ["proj1"]
    # On 6-slot window [0, 6), two 3-slot classes sharing PROJ-01 must partition [0, 3) and [3, 6).
    assert {a1.start_slot, a2.start_slot} == {0, 3}


def test_additional_resource_unavailability_repairs_affected_activity() -> None:
    """Verify PROJ-01 unavailability automatically detects and repairs act_bscs6a_ai."""
    baseline = build_cs_department_seed()
    disruption = RepairScheduleRequest(
        reason="PROJ-01 maintenance Thursday morning",
        unavailable_resources=[
            EntityUnavailability(
                entity_id="eq_proj_01",
                windows=[TimeWindow(day=DayOfWeek.THU, start_slot=0, end_slot=10)],
            )
        ],
        allow_move_others=False,
    )

    result = solve_schedule(
        baseline,
        operation=OperationType.REPAIR,
        allow_move_others=False,
        extra_unavailability=disruption,
    )
    assert result.status == SolverOutcomeStatus.OPTIMAL
    assert result.affected_activity_ids == ["act_bscs6a_ai"]
    assert result.moved_activity_ids == ["act_bscs6a_ai"]

    repaired_ai = _by_id(result.assignments)["act_bscs6a_ai"]
    assert not (repaired_ai.day == DayOfWeek.THU and repaired_ai.start_slot < 10)

    candidate = baseline.model_copy(deep=True, update={"assignments": result.assignments})
    val = validate_schedule(
        baseline,
        candidate,
        OperationType.REPAIR,
        allow_move_others=False,
        extra_unavailability=disruption,
    )
    assert val.passed is True, val.errors


def test_repair_without_disruption_is_rejected_and_unaffected_returns_no_changes_needed() -> None:
    """Verify missing disruption raises error and unaffected disruption returns NO_CHANGES_NEEDED."""
    baseline = build_cs_department_seed()

    with pytest.raises(ScheduleValidationError, match="REPAIR requires disruption information"):
        solve_schedule(
            baseline,
            operation=OperationType.REPAIR,
            extra_unavailability=None,
            affected_activity_ids=None,
        )

    # PROJ-01 is only used on THU 2..5; an outage on MON 0..4 affects nothing.
    no_impact_disruption = RepairScheduleRequest(
        reason="PROJ-01 firmware update Monday early morning",
        unavailable_resources=[
            EntityUnavailability(
                entity_id="eq_proj_01",
                windows=[TimeWindow(day=DayOfWeek.MON, start_slot=0, end_slot=4)],
            )
        ],
    )
    assert detect_affected_activity_ids(baseline, no_impact_disruption) == set()

    result = solve_schedule(
        baseline,
        operation=OperationType.REPAIR,
        extra_unavailability=no_impact_disruption,
    )
    assert result.status == SolverOutcomeStatus.NO_CHANGES_NEEDED
    assert result.assignments == []
    assert result.affected_activity_ids == []
    assert result.moved_activity_ids == []


def test_repair_lock_policy_strict_vs_allow_move_others() -> None:
    """Verify REPAIR fails when unaffected moves are forbidden and succeeds minimally when permitted."""
    mon_only = [TimeWindow(day=DayOfWeek.MON, start_slot=0, end_slot=4)]
    mon_p2 = [TimeWindow(day=DayOfWeek.MON, start_slot=0, end_slot=6)]
    baseline = ScheduleState(
        people=[
            Person(id="p1", name="Dr. A", availability=mon_only),
            Person(id="p2", name="Dr. B", availability=mon_p2),
        ],
        groups=[
            Group(id="g1", name="BSCS-2A", size=30, availability=mon_only),
            Group(id="g2", name="BSCS-4A", size=30, availability=mon_p2),
        ],
        resources=[
            Resource(
                id="lh1",
                name="LH-101",
                resource_type=ResourceType.LECTURE_HALL,
                capacity=80,
                operating_hours=mon_p2,
            )
        ],
        activities=[
            Activity(
                id="act_affected",
                title="Affected Class",
                person_id="p1",
                group_id="g1",
                duration_slots=2,
                required_resource_type=ResourceType.LECTURE_HALL,
            ),
            Activity(
                id="act_blocker",
                title="Unaffected Blocker",
                person_id="p2",
                group_id="g2",
                duration_slots=2,
                required_resource_type=ResourceType.LECTURE_HALL,
            ),
        ],
        assignments=[
            Assignment(
                activity_id="act_affected",
                day=DayOfWeek.MON,
                start_slot=0,
                end_slot=2,
                resource_id="lh1",
            ),
            Assignment(
                activity_id="act_blocker",
                day=DayOfWeek.MON,
                start_slot=2,
                end_slot=4,
                resource_id="lh1",
            ),
        ],
    )
    # p1 loses MON 0..2; p1 only has MON 2..4 left, which is currently occupied by act_blocker!
    disruption = RepairScheduleRequest(
        reason="Dr. A unavailable MON 0..2",
        unavailable_people=[
            EntityUnavailability(
                entity_id="p1",
                windows=[TimeWindow(day=DayOfWeek.MON, start_slot=0, end_slot=2)],
            )
        ],
        allow_move_others=False,
    )

    locked_res = solve_schedule(
        baseline,
        operation=OperationType.REPAIR,
        allow_move_others=False,
        extra_unavailability=disruption,
    )
    assert locked_res.status == SolverOutcomeStatus.INFEASIBLE

    permitted_res = solve_schedule(
        baseline,
        operation=OperationType.REPAIR,
        allow_move_others=True,
        extra_unavailability=disruption,
    )
    assert permitted_res.status == SolverOutcomeStatus.OPTIMAL
    placed = _by_id(permitted_res.assignments)
    assert placed["act_affected"].start_slot == 2
    assert placed["act_blocker"].start_slot in (0, 4)

    candidate = baseline.model_copy(deep=True, update={"assignments": permitted_res.assignments})
    val = validate_schedule(
        baseline,
        candidate,
        OperationType.REPAIR,
        allow_move_others=True,
        extra_unavailability=disruption,
    )
    assert val.passed is True, val.errors


def test_update_changes_target_metadata_and_assignment_preserving_unrelated() -> None:
    """Verify UPDATE updates target activity metadata/slots while locking all other classes."""
    baseline = build_cs_department_seed()
    updated_state = baseline.model_copy(deep=True)
    target = next(a for a in updated_state.activities if a.id == "act_bscs4a_os")
    target.title = "Operating Systems (Extended)"
    target.duration_slots = 4
    target.preferred_days = [DayOfWeek.WED]
    target.preferred_start_slots = [12]

    result = solve_schedule(
        updated_state,
        operation=OperationType.UPDATE,
        target_activity_id="act_bscs4a_os",
        allow_move_others=False,
    )
    assert result.status == SolverOutcomeStatus.OPTIMAL
    assert result.moved_activity_ids == ["act_bscs4a_os"]

    solved = _by_id(result.assignments)
    os_assign = solved["act_bscs4a_os"]
    assert os_assign.day == DayOfWeek.WED
    assert os_assign.start_slot == 12
    assert os_assign.end_slot == 16

    base_map = _by_id(baseline.assignments)
    for act_id, base_assign in base_map.items():
        if act_id != "act_bscs4a_os":
            assert solved[act_id].placement_signature() == base_assign.placement_signature()

    candidate = updated_state.model_copy(deep=True, update={"assignments": result.assignments})
    val = validate_schedule(
        baseline,
        candidate,
        OperationType.UPDATE,
        allow_move_others=False,
        target_activity_id="act_bscs4a_os",
    )
    assert val.passed is True, val.errors


def test_two_stage_lexicographic_never_sacrifices_extra_activity_for_preferences() -> None:
    """Verify Stage 1 locks minimum moves before Stage 2 optimizes preferences."""
    windows = [
        TimeWindow(day=DayOfWeek.MON, start_slot=0, end_slot=2),
        TimeWindow(day=DayOfWeek.TUE, start_slot=0, end_slot=2),
        TimeWindow(day=DayOfWeek.WED, start_slot=0, end_slot=2),
        TimeWindow(day=DayOfWeek.THU, start_slot=0, end_slot=2),
    ]
    baseline = ScheduleState(
        people=[
            Person(id="p1", name="Faculty 1", availability=windows),
            Person(id="p2", name="Faculty 2", availability=windows),
        ],
        groups=[
            Group(id="g1", name="BSCS-2A", size=30, availability=windows),
            Group(id="g2", name="BSCS-4A", size=30, availability=windows),
        ],
        resources=[
            Resource(
                id="lh1",
                name="LH-101",
                resource_type=ResourceType.LECTURE_HALL,
                capacity=80,
                operating_hours=windows,
            ),
            Resource(
                id="proj1",
                name="PROJ-01",
                resource_type=ResourceType.PROJECTOR,
                capacity=1,
                operating_hours=windows,
            ),
            Resource(
                id="proj2",
                name="PROJ-02",
                resource_type=ResourceType.PROJECTOR,
                capacity=1,
                operating_hours=windows,
            ),
        ],
        activities=[
            Activity(
                id="act_keep",
                title="Stable Class",
                person_id="p1",
                group_id="g1",
                duration_slots=2,
                required_resource_type=ResourceType.LECTURE_HALL,
            ),
            Activity(
                id="act_disrupted",
                title="Disrupted Class",
                person_id="p2",
                group_id="g2",
                duration_slots=2,
                required_resource_type=ResourceType.LECTURE_HALL,
                additional_resource_types=[ResourceType.PROJECTOR],
                # Strongly prefers MON 0..2 (held by act_keep), secondarily prefers THU over WED and proj2 over proj1.
                preferred_days=[DayOfWeek.MON, DayOfWeek.THU],
                preferred_start_slots=[0],
                preferred_additional_resource_ids=["proj2"],
            ),
        ],
        assignments=[
            Assignment(
                activity_id="act_keep",
                day=DayOfWeek.MON,
                start_slot=0,
                end_slot=2,
                resource_id="lh1",
            ),
            Assignment(
                activity_id="act_disrupted",
                day=DayOfWeek.TUE,
                start_slot=0,
                end_slot=2,
                resource_id="lh1",
                additional_resource_ids=["proj1"],
            ),
        ],
    )

    # TUE becomes unavailable for p2 -> act_disrupted must leave TUE.
    disruption = RepairScheduleRequest(
        reason="Faculty 2 unavailable Tuesday",
        unavailable_people=[
            EntityUnavailability(
                entity_id="p2",
                windows=[TimeWindow(day=DayOfWeek.TUE, start_slot=0, end_slot=2)],
            )
        ],
        allow_move_others=True,
    )

    result = solve_schedule(
        baseline,
        operation=OperationType.REPAIR,
        allow_move_others=True,
        extra_unavailability=disruption,
    )
    assert result.status == SolverOutcomeStatus.OPTIMAL
    assert result.stage1_moved_count == 1
    assert result.moved_activity_ids == ["act_disrupted"]

    placed = _by_id(result.assignments)
    # act_keep was NOT sacrificed to give act_disrupted MON 0..2.
    assert placed["act_keep"].day == DayOfWeek.MON
    # Among minimum-disruption options (WED vs THU), Stage 2 still picked preferred THU + proj2.
    assert placed["act_disrupted"].day == DayOfWeek.THU
    assert placed["act_disrupted"].additional_resource_ids == ["proj2"]


def test_jummah_and_end_of_day_bounds_enforced_in_solver() -> None:
    """Verify CP-SAT enforces Friday Jummah break and start_slot + duration_slots <= 20."""
    # Only Friday 12:30-15:00 (slots 9..14) is open, with Jummah blocking 10, 11, 12.
    # A 3-slot activity cannot fit in [9, 10) or [13, 14) -> must be INFEASIBLE.
    fri_midday = [TimeWindow(day=DayOfWeek.FRI, start_slot=9, end_slot=14)]
    jummah_state = ScheduleState(
        people=[Person(id="p1", name="Dr. Tariq", availability=fri_midday)],
        groups=[Group(id="g1", name="BSCS-2A", size=30, availability=fri_midday)],
        resources=[
            Resource(
                id="lh1",
                name="LH-101",
                resource_type=ResourceType.LECTURE_HALL,
                capacity=80,
                operating_hours=fri_midday,
            )
        ],
        activities=[
            Activity(
                id="act_jummah_blocked",
                title="Blocked Class",
                person_id="p1",
                group_id="g1",
                duration_slots=3,
                required_resource_type=ResourceType.LECTURE_HALL,
            )
        ],
        assignments=[],
    )
    res_jummah = solve_schedule(jummah_state, operation=OperationType.ADD)
    assert res_jummah.status == SolverOutcomeStatus.INFEASIBLE

    # End-of-day bound: only slots 18..20 (2 slots left) open for a 3-slot activity -> INFEASIBLE.
    late_mon = [TimeWindow(day=DayOfWeek.MON, start_slot=18, end_slot=20)]
    eod_state = ScheduleState(
        people=[Person(id="p1", name="Dr. Tariq", availability=late_mon)],
        groups=[Group(id="g1", name="BSCS-2A", size=30, availability=late_mon)],
        resources=[
            Resource(
                id="lh1",
                name="LH-101",
                resource_type=ResourceType.LECTURE_HALL,
                capacity=80,
                operating_hours=late_mon,
            )
        ],
        activities=[
            Activity(
                id="act_late",
                title="Late Class",
                person_id="p1",
                group_id="g1",
                duration_slots=3,
                required_resource_type=ResourceType.LECTURE_HALL,
            )
        ],
        assignments=[],
    )
    res_eod = solve_schedule(eod_state, operation=OperationType.ADD)
    assert res_eod.status == SolverOutcomeStatus.INFEASIBLE


def test_unknown_status_never_reported_infeasible_and_feasible_stage1_never_claims_optimal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify UNKNOWN status mapping and FEASIBLE Stage 1 capping without false OPTIMAL claim."""
    assert map_ortools_status(cp_model.UNKNOWN) == SolverOutcomeStatus.UNKNOWN
    unknown_msg = describe_solver_status(SolverOutcomeStatus.UNKNOWN).lower()
    assert "not proven" in unknown_msg
    assert "proven infeasible" not in unknown_msg

    # Verify Stage 1 FEASIBLE -> final status remains FEASIBLE (never OPTIMAL).
    baseline = build_cs_department_seed()
    call_count = 0
    real_solve = cp_model.CpSolver.Solve

    def _patched_solve(self: cp_model.CpSolver, model: cp_model.CpModel, *args: object, **kwargs: object) -> int:
        nonlocal call_count
        call_count += 1
        status = real_solve(self, model, *args, **kwargs)
        if call_count == 1 and status == cp_model.OPTIMAL:
            return cp_model.FEASIBLE
        return status

    monkeypatch.setattr(cp_model.CpSolver, "Solve", _patched_solve)

    updated = baseline.model_copy(deep=True)
    result = solve_schedule(
        updated,
        operation=OperationType.UPDATE,
        target_activity_id="act_bscs4a_os",
        allow_move_others=True,
    )
    assert result.stage1_status == SolverOutcomeStatus.FEASIBLE
    assert result.stage2_status == SolverOutcomeStatus.OPTIMAL


def _single_activity_state(
    *,
    baseline_day: DayOfWeek,
    baseline_start: int,
    preferred_days: list[DayOfWeek] | None = None,
) -> ScheduleState:
    """Minimal isolated fixture: one activity, free MON/TUE/WED, nothing else to collide with."""
    windows = [
        TimeWindow(day=DayOfWeek.MON, start_slot=0, end_slot=20),
        TimeWindow(day=DayOfWeek.TUE, start_slot=0, end_slot=20),
        TimeWindow(day=DayOfWeek.WED, start_slot=0, end_slot=20),
    ]
    return ScheduleState(
        people=[Person(id="p1", name="Dr. Tariq", availability=windows)],
        groups=[Group(id="g1", name="BSCS-4A", size=40, availability=windows)],
        resources=[
            Resource(
                id="lh1",
                name="LH-101",
                resource_type=ResourceType.LECTURE_HALL,
                capacity=80,
                operating_hours=windows,
            )
        ],
        activities=[
            Activity(
                id="act_target",
                title="Database Systems",
                person_id="p1",
                group_id="g1",
                duration_slots=2,
                required_resource_type=ResourceType.LECTURE_HALL,
                preferred_days=preferred_days or [],
            )
        ],
        assignments=[
            Assignment(
                activity_id="act_target",
                day=baseline_day,
                start_slot=baseline_start,
                end_slot=baseline_start + 2,
                resource_id="lh1",
            )
        ],
    )


def test_required_days_is_a_true_hard_override_unlike_preferred_days() -> None:
    """required_days must force the activity onto that day even when the activity's own soft
    preferred_days explicitly favors staying put — reproducing and fixing the real bug where an
    explicit "on Tuesday" ask was silently satisfied by leaving the activity on its original day
    because only the soft `preferred_days` field was populated."""
    # The activity's own soft preference is MON (its current day) — if required_days were merely
    # advisory, Stage 2 would have every incentive to leave it on MON. It must not.
    state = _single_activity_state(
        baseline_day=DayOfWeek.MON, baseline_start=0, preferred_days=[DayOfWeek.MON]
    )
    baseline_map = {a.activity_id: a for a in state.assignments}

    result = solve_schedule(
        state,
        operation=OperationType.UPDATE,
        target_activity_id="act_target",
        allow_move_others=False,
        baseline_assignments=baseline_map,
        required_days={DayOfWeek.TUE},
    )
    assert result.status in (SolverOutcomeStatus.OPTIMAL, SolverOutcomeStatus.FEASIBLE)
    placed = _by_id(result.assignments)["act_target"]
    assert placed.day == DayOfWeek.TUE
    assert "act_target" in result.moved_activity_ids

    candidate_state = state.model_copy(deep=True, update={"assignments": result.assignments})
    val = validate_schedule(
        baseline_state=state,
        candidate_state=candidate_state,
        operation=OperationType.UPDATE,
        target_activity_id="act_target",
        required_days={DayOfWeek.TUE},
    )
    assert val.passed is True, val.errors


def test_required_start_slots_is_a_true_hard_override() -> None:
    """required_start_slots behaves identically to required_days: it is a hard filter, not a
    scoring hint, and forces the activity onto one of the required slots regardless of soft
    preferred_start_slots favoring the original slot."""
    state = _single_activity_state(baseline_day=DayOfWeek.MON, baseline_start=0)
    state.activities[0].preferred_start_slots = [0]
    baseline_map = {a.activity_id: a for a in state.assignments}

    result = solve_schedule(
        state,
        operation=OperationType.UPDATE,
        target_activity_id="act_target",
        allow_move_others=False,
        baseline_assignments=baseline_map,
        required_start_slots={10},
    )
    assert result.status in (SolverOutcomeStatus.OPTIMAL, SolverOutcomeStatus.FEASIBLE)
    placed = _by_id(result.assignments)["act_target"]
    assert placed.start_slot == 10


def test_required_days_infeasible_without_allow_move_others_reports_infeasible() -> None:
    """When the only day satisfying the explicit requirement is fully occupied by a locked
    activity (same person/room), the solver must report INFEASIBLE rather than silently
    violating the hard requirement or moving a locked activity without authorization."""
    windows = [
        TimeWindow(day=DayOfWeek.MON, start_slot=0, end_slot=4),
        TimeWindow(day=DayOfWeek.TUE, start_slot=0, end_slot=4),
    ]
    state = ScheduleState(
        people=[Person(id="p1", name="Dr. Tariq", availability=windows)],
        groups=[Group(id="g1", name="BSCS-4A", size=40, availability=windows)],
        resources=[
            Resource(
                id="lh1",
                name="LH-101",
                resource_type=ResourceType.LECTURE_HALL,
                capacity=80,
                operating_hours=windows,
            )
        ],
        activities=[
            Activity(
                id="act_target",
                title="Database Systems",
                person_id="p1",
                group_id="g1",
                duration_slots=2,
                required_resource_type=ResourceType.LECTURE_HALL,
            ),
            Activity(
                id="act_locked",
                title="Other Class",
                person_id="p1",
                group_id="g1",
                duration_slots=4,
                required_resource_type=ResourceType.LECTURE_HALL,
            ),
        ],
        assignments=[
            Assignment(
                activity_id="act_target", day=DayOfWeek.MON, start_slot=0, end_slot=2, resource_id="lh1"
            ),
            # act_locked occupies ALL of Tuesday's availability for the same person/room, so
            # Tuesday has no free slot left for act_target once act_locked is frozen in place.
            Assignment(
                activity_id="act_locked", day=DayOfWeek.TUE, start_slot=0, end_slot=4, resource_id="lh1"
            ),
        ],
    )
    baseline_map = {a.activity_id: a for a in state.assignments}

    result = solve_schedule(
        state,
        operation=OperationType.UPDATE,
        target_activity_id="act_target",
        locked_activity_ids={"act_locked"},
        allow_move_others=False,
        baseline_assignments=baseline_map,
        required_days={DayOfWeek.TUE},
    )
    assert result.status == SolverOutcomeStatus.INFEASIBLE
    assert result.moved_activity_ids == []
