"""Comprehensive tests for Phase 6 UPDATE operation."""

import json
from pathlib import Path

from pydantic import ValidationError
import pytest

from zeroclash.data import build_cs_department_seed
from zeroclash.domain import (
    Activity,
    Assignment,
    DayOfWeek,
    EntityNotFoundError,
    Group,
    JUMMA_BREAK_DAY,
    JUMMA_BREAK_SLOTS,
    OperationType,
    Person,
    ProposalStatus,
    Resource,
    ResourceType,
    ScheduleState,
    ScheduleValidationError,
    StaleProposalError,
    TimeWindow,
    UpdateActivityRequest,
    compute_schedule_state_fingerprint,
)
from zeroclash.repository import LocalJsonRepository
from zeroclash.services import SchedulerService
from zeroclash.solver import SolverOutcomeStatus, SolverResult, describe_solver_status
from zeroclash.validator import validate_schedule


def _make_service(
    tmp_path: Path,
    *,
    seed: ScheduleState | None = None,
) -> tuple[LocalJsonRepository, SchedulerService]:
    repo = LocalJsonRepository(tmp_path / "schedule_store.json")
    repo.initialize_if_empty(seed or build_cs_department_seed())
    return repo, SchedulerService(repository=repo)


def _make_tight_collision_seed() -> ScheduleState:
    """Deterministic tight fixture where updating act_target requires moving act_blocker."""
    mon_0_4 = [TimeWindow(day=DayOfWeek.MON, start_slot=0, end_slot=4)]
    mon_0_6 = [TimeWindow(day=DayOfWeek.MON, start_slot=0, end_slot=6)]
    mon_2_4 = [TimeWindow(day=DayOfWeek.MON, start_slot=2, end_slot=4)]
    return ScheduleState(
        people=[
            Person(id="p1", name="Dr. Tariq", availability=mon_0_4),
            Person(id="p2", name="Dr. Ayesha", availability=mon_2_4),
            Person(id="p3", name="Prof. Kamran", availability=mon_0_6),
            Person(id="p4", name="Ms. Sana", availability=mon_0_6),
        ],
        groups=[
            Group(id="g1", name="BSCS-2A", size=40, availability=mon_0_6),
            Group(id="g2", name="BSCS-4A", size=40, availability=mon_0_6),
            Group(id="g3", name="BSCS-6A", size=20, availability=mon_0_6),
        ],
        resources=[
            Resource(
                id="lh1",
                name="LH-101",
                resource_type=ResourceType.LECTURE_HALL,
                capacity=80,
                operating_hours=mon_0_6,
            ),
            Resource(
                id="sem1",
                name="SEM-201",
                resource_type=ResourceType.SEMINAR_ROOM,
                capacity=25,
                operating_hours=mon_0_6,
            ),
        ],
        activities=[
            Activity(
                id="act_target",
                title="Target Course",
                person_id="p1",
                group_id="g1",
                duration_slots=2,
                required_resource_type=ResourceType.LECTURE_HALL,
            ),
            Activity(
                id="act_blocker",
                title="Blocker Course",
                person_id="p3",
                group_id="g2",
                duration_slots=2,
                required_resource_type=ResourceType.LECTURE_HALL,
            ),
            Activity(
                id="act_unrelated",
                title="Unrelated Seminar",
                person_id="p4",
                group_id="g3",
                duration_slots=2,
                required_resource_type=ResourceType.SEMINAR_ROOM,
            ),
        ],
        assignments=[
            Assignment(
                activity_id="act_target",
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
            Assignment(
                activity_id="act_unrelated",
                day=DayOfWeek.MON,
                start_slot=0,
                end_slot=2,
                resource_id="sem1",
            ),
        ],
    )


def test_update_metadata_duration_instructor_room_and_day_time(tmp_path: Path) -> None:
    """Scenarios 1-6: Update title, duration, instructor, room/equipment, and day/time cleanly."""
    repo, service = _make_service(tmp_path)
    baseline = repo.get_active_schedule()

    # 1. Metadata-only update (title) keeps all placements intact and preserves target ID.
    title_prop = service.propose_update(
        UpdateActivityRequest(
            activity_id="act_bscs4a_os",
            title="Operating Systems & Concurrency",
        )
    )
    assert title_prop.status == ProposalStatus.PENDING
    assert title_prop.validation_passed is True
    assert title_prop.moved_activity_ids == []
    assert title_prop.moved_non_target_count == 0
    assert len(title_prop.proposed_state.activities) == 10
    target_diff = next(d for d in title_prop.diffs if d.activity_id == "act_bscs4a_os")
    assert target_diff.change_type == "MODIFIED"
    assert target_diff.changed_fields == ["title"]
    assert target_diff.day_time_changed is False
    assert target_diff.primary_resource_changed is False
    assert target_diff.additional_resources_changed is False

    # 2 & 5. Update duration and preferred day/time on act_bscs4a_os (allow_move_others=False).
    dur_time_prop = service.propose_update(
        UpdateActivityRequest(
            activity_id="act_bscs4a_os",
            duration_slots=4,
            preferred_days=[DayOfWeek.WED],
            preferred_start_slots=[12],
        )
    )
    assert dur_time_prop.status == ProposalStatus.PENDING
    assert dur_time_prop.validation_passed is True
    assert dur_time_prop.moved_non_target_count == 0
    dt_diff = next(d for d in dur_time_prop.diffs if d.activity_id == "act_bscs4a_os")
    assert dt_diff.day_time_changed is True
    assert dt_diff.new_assignment is not None
    assert dt_diff.new_assignment.end_slot - dt_diff.new_assignment.start_slot == 4
    assert dt_diff.new_assignment.day == DayOfWeek.WED
    assert dt_diff.new_assignment.start_slot == 12

    # 3. Change instructor from Prof. Kamran to Dr. Tariq when a valid slot exists.
    inst_prop = service.propose_update(
        UpdateActivityRequest(
            activity_id="act_bscs4a_os",
            person_id="inst_tariq",
        )
    )
    assert inst_prop.status == ProposalStatus.PENDING
    assert inst_prop.validation_passed is True
    assert inst_prop.moved_non_target_count == 0
    inst_diff = next(d for d in inst_prop.diffs if d.activity_id == "act_bscs4a_os")
    assert inst_diff.person_id == "inst_tariq"
    assert inst_diff.person_name == "Dr. Tariq Mahmood"

    # 4. Change primary room type & additional equipment on act_bscs6a_ai (allow_move_others=False).
    room_prop = service.propose_update(
        UpdateActivityRequest(
            activity_id="act_bscs6a_ai",
            required_resource_type=ResourceType.COMPUTER_LAB,
            additional_resource_types=[],
            preferred_resource_ids=["room_lab_a"],
            preferred_additional_resource_ids=[],
        )
    )
    assert room_prop.status == ProposalStatus.PENDING
    assert room_prop.validation_passed is True
    assert room_prop.moved_non_target_count == 0
    room_diff = next(d for d in room_prop.diffs if d.activity_id == "act_bscs6a_ai")
    assert room_diff.primary_resource_changed is True
    assert room_diff.additional_resources_changed is True
    assert room_diff.new_assignment is not None
    assert room_diff.new_assignment.resource_id == "room_lab_a"
    assert room_diff.new_assignment.additional_resource_ids == []

    # Scenario 6: Every non-target assignment in all proposals stayed completely unchanged.
    base_assigns = {a.activity_id: a for a in baseline.assignments}
    for prop, target_id in (
        (title_prop, "act_bscs4a_os"),
        (dur_time_prop, "act_bscs4a_os"),
        (inst_prop, "act_bscs4a_os"),
        (room_prop, "act_bscs6a_ai"),
    ):
        cand_assigns = {a.activity_id: a for a in prop.proposed_state.assignments}
        for act_id, prev_assign in base_assigns.items():
            if act_id != target_id:
                assert cand_assigns[act_id].placement_signature() == prev_assign.placement_signature()
                diff_item = next(d for d in prop.diffs if d.activity_id == act_id)
                assert diff_item.change_type == "UNCHANGED"


def test_update_conflicting_requires_permission_and_minimizes_moves(tmp_path: Path) -> None:
    """Scenarios 7, 8, 9: Tight conflict fails when allow_move_others=False and succeeds minimally when True."""
    repo, service = _make_service(tmp_path, seed=_make_tight_collision_seed())

    # Switching act_target to p2 (only available MON 2..4) collides with act_blocker in LH-101.
    disallowed = service.propose_update(
        UpdateActivityRequest(
            activity_id="act_target",
            person_id="p2",
            allow_move_others=False,
        )
    )
    assert disallowed.solver_status == SolverOutcomeStatus.INFEASIBLE.value
    assert disallowed.validation_passed is False
    assert disallowed.status == ProposalStatus.REJECTED
    assert "allow_move_others=False" in disallowed.summary
    assert repo.get_active_schedule().revision_number == 1

    # With allow_move_others=True, act_blocker moves minimally while act_unrelated stays untouched.
    permitted = service.propose_update(
        UpdateActivityRequest(
            activity_id="act_target",
            person_id="p2",
            allow_move_others=True,
        )
    )
    assert permitted.status == ProposalStatus.PENDING
    assert permitted.validation_passed is True
    assert permitted.solver_status == SolverOutcomeStatus.OPTIMAL.value
    assert permitted.moved_activity_ids == ["act_blocker"]
    assert permitted.moved_non_target_count == 1

    diffs_by_id = {d.activity_id: d for d in permitted.diffs}
    assert diffs_by_id["act_target"].change_type == "MODIFIED"
    assert diffs_by_id["act_target"].day_time_changed is True
    assert diffs_by_id["act_blocker"].change_type == "MOVED"
    assert diffs_by_id["act_unrelated"].change_type == "UNCHANGED"


def test_update_rejects_invalid_targets_fields_and_noop_requests(tmp_path: Path) -> None:
    """Scenarios 10, 11, 12: Reject nonexistent target, invalid entities/fields, and no-op updates."""
    _, service = _make_service(tmp_path)

    # 10. Nonexistent target activity
    with pytest.raises(EntityNotFoundError, match="act_missing"):
        service.propose_update(
            UpdateActivityRequest(activity_id="act_missing", title="New Title")
        )

    # 11. Unknown instructor / group / resource
    with pytest.raises(EntityNotFoundError, match="inst_missing"):
        service.propose_update(
            UpdateActivityRequest(activity_id="act_bscs4a_os", person_id="inst_missing")
        )

    with pytest.raises(EntityNotFoundError, match="grp_missing"):
        service.propose_update(
            UpdateActivityRequest(activity_id="act_bscs4a_os", group_id="grp_missing")
        )

    with pytest.raises(EntityNotFoundError, match="room_missing"):
        service.propose_update(
            UpdateActivityRequest(
                activity_id="act_bscs4a_os",
                preferred_resource_ids=["room_missing"],
            )
        )

    # 11b. Incompatible preferred room (wrong type or undersized)
    with pytest.raises(ScheduleValidationError, match="does not match required type"):
        service.propose_update(
            UpdateActivityRequest(
                activity_id="act_bscs4a_os",
                preferred_resource_ids=["room_lab_a"],
            )
        )

    with pytest.raises(ScheduleValidationError, match="cannot accommodate"):
        service.propose_update(
            UpdateActivityRequest(
                activity_id="act_bscs2a_pf",
                preferred_resource_ids=["room_lh_102"],
            )
        )

    # 11c. Unsupported extra fields and invalid resource types rejected at schema level
    with pytest.raises(ValidationError):
        UpdateActivityRequest(activity_id="act_bscs4a_os", unsupported_field="bad")  # type: ignore[call-arg]

    with pytest.raises(ValidationError):
        UpdateActivityRequest(
            activity_id="act_bscs4a_os",
            required_resource_type="stadium",  # type: ignore[arg-type]
        )

    # 11d. Impossible resource type / capacity (BSCS-2A size 65 in computer_lab) -> non-approvable INFEASIBLE
    infeasible_cap = service.propose_update(
        UpdateActivityRequest(
            activity_id="act_bscs2a_pf",
            required_resource_type=ResourceType.COMPUTER_LAB,
        )
    )
    assert infeasible_cap.solver_status == SolverOutcomeStatus.INFEASIBLE.value
    assert infeasible_cap.validation_passed is False
    assert infeasible_cap.status == ProposalStatus.REJECTED

    # 12. Update with no fields specified -> ValidationError
    with pytest.raises(ValidationError, match="at least one activity field"):
        UpdateActivityRequest(activity_id="act_bscs4a_os")

    # 12b. Update specifying exact same existing value -> ScheduleValidationError
    with pytest.raises(ScheduleValidationError, match="no actual changes"):
        service.propose_update(
            UpdateActivityRequest(
                activity_id="act_bscs4a_os",
                title="Operating Systems",
            )
        )


def test_update_infeasible_unknown_and_failed_validation_never_approvable(
    tmp_path: Path,
) -> None:
    """Scenarios 13, 14: UNKNOWN solver status and failed deterministic validation cannot be approved."""
    repo = LocalJsonRepository(tmp_path / "schedule_store.json")
    seed = repo.initialize_if_empty(build_cs_department_seed())

    def _unknown_solver(*args: object, **kwargs: object) -> SolverResult:
        return SolverResult(
            status=SolverOutcomeStatus.UNKNOWN,
            assignments=[],
            solve_time_ms=5000.0,
            message=describe_solver_status(SolverOutcomeStatus.UNKNOWN),
        )

    unknown_service = SchedulerService(repository=repo, solver_fn=_unknown_solver)
    unknown_prop = unknown_service.propose_update(
        UpdateActivityRequest(activity_id="act_bscs4a_os", title="OS Advanced")
    )
    assert unknown_prop.solver_status == SolverOutcomeStatus.UNKNOWN.value
    assert unknown_prop.validation_passed is False
    assert unknown_prop.status == ProposalStatus.REJECTED
    assert "not proven" in unknown_prop.summary.lower()
    with pytest.raises(EntityNotFoundError):
        repo.get_proposal(unknown_prop.proposal_id)

    # Stub solver placing target inside Friday Jummah and moving another class illegally.
    def _invalid_solver(*args: object, **kwargs: object) -> SolverResult:
        bad_assignments = [a.model_copy(deep=True) for a in seed.assignments]
        for item in bad_assignments:
            if item.activity_id == "act_bscs4a_os":
                item.day = JUMMA_BREAK_DAY
                item.start_slot = min(JUMMA_BREAK_SLOTS)
                item.end_slot = item.start_slot + 3
        return SolverResult(
            status=SolverOutcomeStatus.OPTIMAL,
            assignments=bad_assignments,
            solve_time_ms=1.0,
            message="Simulated invalid update",
        )

    bad_service = SchedulerService(repository=repo, solver_fn=_invalid_solver)
    bad_prop = bad_service.propose_update(
        UpdateActivityRequest(activity_id="act_bscs4a_os", title="OS Jummah Invalid")
    )
    assert bad_prop.validation_passed is False
    assert bad_prop.status == ProposalStatus.REJECTED
    assert any("Jummah" in err for err in bad_prop.validation_errors)
    with pytest.raises(EntityNotFoundError):
        repo.get_proposal(bad_prop.proposal_id)


def test_update_required_days_hard_constraint_and_noop_guard(tmp_path: Path) -> None:
    """Reproduces and proves the fix for the exact reported bug: an explicit "on Tuesday" ask
    passed as required_days must force a real move, and if a (buggy) solver still returns a
    no-op that leaves the explicit requirement unsatisfied, the independent validator must
    reject it before autonomous commit -- it must never auto-commit the unsatisfied revision."""
    repo, service = _make_service(tmp_path)

    # 1. A soft preferred_days alone is NOT guaranteed to move the activity (existing, correct
    # soft-constraint behavior) -- only required_days is a true hard override.
    hard_prop = service.propose_update(
        UpdateActivityRequest(activity_id="act_bscs4a_db", required_days=[DayOfWeek.TUE])
    )
    assert hard_prop.status == ProposalStatus.PENDING
    assert hard_prop.validation_passed is True
    hard_assign = next(
        a for a in hard_prop.proposed_state.assignments if a.activity_id == "act_bscs4a_db"
    )
    assert hard_assign.day == DayOfWeek.TUE
    assert "act_bscs4a_db" not in hard_prop.moved_activity_ids  # target excluded, not a "move"

    # 2. A request specifying ONLY required_days (no other field) is a valid, non-no-op update.
    committed = service.approve_proposal(hard_prop.proposal_id, actor="hod_cs")
    assert committed.revision_number == 2
    final_assign = next(a for a in committed.assignments if a.activity_id == "act_bscs4a_db")
    assert final_assign.day == DayOfWeek.TUE

    # 3. Simulate a solver that ignores required_days entirely and returns the exact unchanged
    # current placement (now TUE, after step 1-2) while the new request requires WED -- the same
    # bug pattern as the reported incident (Stage 1 kept the old day, 0 moved). Even though the
    # solver reports OPTIMAL, the independent validator must catch the unsatisfied explicit
    # requirement and reject -- autonomous mode must never commit this intermediate revision.
    active_before_stub = repo.get_active_schedule()

    def _stub_solver_ignoring_required_days(working_state, **kwargs: object) -> SolverResult:
        return SolverResult(
            status=SolverOutcomeStatus.OPTIMAL,
            assignments=[a.model_copy(deep=True) for a in active_before_stub.assignments],
            moved_activity_ids=[],
            solve_time_ms=1.0,
            message="Simulated solver that ignores required_days (reproduces the reported bug).",
        )

    stub_service = SchedulerService(repository=repo, solver_fn=_stub_solver_ignoring_required_days)
    noop_prop = stub_service.propose_update(
        UpdateActivityRequest(activity_id="act_bscs4a_db", required_days=[DayOfWeek.WED])
    )
    assert noop_prop.status == ProposalStatus.REJECTED
    assert noop_prop.validation_passed is False
    assert any(
        "explicit hard requirement" in err and "act_bscs4a_db" in err
        for err in noop_prop.validation_errors
    )
    # Active schedule must remain exactly as it was before this rejected attempt.
    assert repo.get_active_schedule().revision_number == 2
    assert repo.get_active_schedule() == active_before_stub

    # 4. A legitimate "confirm/preserve" request -- required_days already satisfied by the
    # current placement -- must NOT be rejected as a no-op; this is the correct outcome.
    confirm_prop = stub_service.propose_update(
        UpdateActivityRequest(activity_id="act_bscs4a_db", required_days=[DayOfWeek.TUE])
    )
    assert confirm_prop.status == ProposalStatus.PENDING
    assert confirm_prop.validation_passed is True


def test_update_approval_rejection_and_stale_proposal_handling(tmp_path: Path) -> None:
    """Scenarios 15, 16, 17: Approval commits revision, rejection leaves unchanged, stale raises."""
    repo, service = _make_service(tmp_path)

    # Reject flow leaves active schedule at revision 1.
    prop_reject = service.propose_update(
        UpdateActivityRequest(
            activity_id="act_bscs4a_os",
            title="Operating Systems (Rejected Edit)",
        )
    )
    rejected = service.reject_proposal(prop_reject.proposal_id)
    assert rejected.status == ProposalStatus.REJECTED
    assert repo.get_active_schedule().revision_number == 1
    assert (
        next(a for a in repo.get_active_schedule().activities if a.id == "act_bscs4a_os").title
        == "Operating Systems"
    )

    # Create two concurrent pending UPDATE proposals at revision 1.
    prop_1 = service.propose_update(
        UpdateActivityRequest(
            activity_id="act_bscs4a_os",
            title="Operating Systems (Updated)",
            preferred_days=[DayOfWeek.WED],
            preferred_start_slots=[12],
        )
    )
    prop_2 = service.propose_update(
        UpdateActivityRequest(
            activity_id="act_bscs6a_ai",
            title="Applied Artificial Intelligence",
        )
    )
    assert repo.get_active_schedule().revision_number == 1

    committed = service.approve_proposal(prop_1.proposal_id, actor="hod_cs")
    assert committed.revision_number == 2
    updated_act = next(a for a in committed.activities if a.id == "act_bscs4a_os")
    assert updated_act.title == "Operating Systems (Updated)"
    assert repo.get_proposal(prop_1.proposal_id).status == ProposalStatus.APPROVED

    history = repo.list_history()
    assert history[-1].revision_number == 2
    assert history[-1].operation == OperationType.UPDATE
    assert history[-1].actor == "hod_cs"
    assert history[-1].moved_activity_ids == []

    # Concurrent prop_2 built against revision 1 is now stale.
    with pytest.raises(StaleProposalError) as exc_info:
        service.approve_proposal(prop_2.proposal_id, actor="hod_cs")
    assert exc_info.value.expected_revision == 1
    assert exc_info.value.actual_revision == 2
    assert repo.get_active_schedule().revision_number == 2


def test_update_filters_incompatible_omitted_preferences_and_keeps_compatible_ones(
    tmp_path: Path,
) -> None:
    """Verify UPDATE drops incompatible omitted preferences while preserving compatible ones."""
    # Case 1: Changing required_resource_type=COMPUTER_LAB without preferred_resource_ids drops LH-102
    # while preserving compatible additional preference eq_proj_01.
    _, service = _make_service(tmp_path / "case1")
    req_lab = UpdateActivityRequest(
        activity_id="act_bscs6a_ai",
        required_resource_type=ResourceType.COMPUTER_LAB,
    )
    prop_lab = service.propose_update(req_lab)
    assert prop_lab.status == ProposalStatus.PENDING
    assert prop_lab.validation_passed is True
    updated_ai = next(
        a for a in prop_lab.proposed_state.activities if a.id == "act_bscs6a_ai"
    )
    assert updated_ai.required_resource_type == ResourceType.COMPUTER_LAB
    assert updated_ai.preferred_resource_ids == []
    assert updated_ai.preferred_additional_resource_ids == ["eq_proj_01"]
    ai_assign = next(
        a for a in prop_lab.proposed_state.assignments if a.activity_id == "act_bscs6a_ai"
    )
    assert ai_assign.resource_id in {"room_lab_a", "room_lab_b"}
    assert "eq_proj_01" in ai_assign.additional_resource_ids
    ai_diff = next(d for d in prop_lab.diffs if d.activity_id == "act_bscs6a_ai")
    assert set(ai_diff.changed_fields) == {
        "required_resource_type",
        "preferred_resource_ids",
    }

    # Case 2: Changing group_id to larger section (size 55) keeps LH-101 (80) and drops LH-102 (50).
    custom_seed = build_cs_department_seed()
    custom_seed.resources.append(
        Resource(
            id="eq_mic_01",
            name="MIC-01",
            resource_type=ResourceType.MICROPHONE,
            capacity=1,
            operating_hours=list(custom_seed.resources[4].operating_hours),
        )
    )
    target_act = next(a for a in custom_seed.activities if a.id == "act_bscs6a_ai")
    target_act.preferred_resource_ids = ["room_lh_101", "room_lh_102"]
    target_act.additional_resource_types = [
        ResourceType.PROJECTOR,
        ResourceType.MICROPHONE,
    ]
    target_act.preferred_additional_resource_ids = ["eq_proj_01", "eq_mic_01"]
    target_assign = next(
        a for a in custom_seed.assignments if a.activity_id == "act_bscs6a_ai"
    )
    target_assign.additional_resource_ids = ["eq_proj_01", "eq_mic_01"]

    _, custom_service = _make_service(tmp_path / "case2", seed=custom_seed)
    prop_group_and_eq = custom_service.propose_update(
        UpdateActivityRequest(
            activity_id="act_bscs6a_ai",
            group_id="grp_bscs_2a",  # size 55: LH-102 (50) no longer fits, LH-101 (80) still fits
            additional_resource_types=[ResourceType.PROJECTOR],  # drops eq_mic_01, keeps eq_proj_01
        )
    )
    assert prop_group_and_eq.status == ProposalStatus.PENDING
    assert prop_group_and_eq.validation_passed is True
    updated_custom = next(
        a for a in prop_group_and_eq.proposed_state.activities if a.id == "act_bscs6a_ai"
    )
    assert updated_custom.preferred_resource_ids == ["room_lh_101"]
    assert updated_custom.preferred_additional_resource_ids == ["eq_proj_01"]
    custom_assign = next(
        a for a in prop_group_and_eq.proposed_state.assignments if a.activity_id == "act_bscs6a_ai"
    )
    assert custom_assign.resource_id == "room_lh_101"
    assert custom_assign.additional_resource_ids == ["eq_proj_01"]

    # Case 3: Clearing additional_resource_types=[] drops eq_proj_01 automatically,
    # and explicit preferred_resource_ids=[] explicitly clears primary preference.
    _, service_clear = _make_service(tmp_path / "case3")
    prop_cleared = service_clear.propose_update(
        UpdateActivityRequest(
            activity_id="act_bscs6a_ai",
            additional_resource_types=[],
            preferred_resource_ids=[],
        )
    )
    assert prop_cleared.status == ProposalStatus.PENDING
    cleared_act = next(
        a for a in prop_cleared.proposed_state.activities if a.id == "act_bscs6a_ai"
    )
    assert cleared_act.additional_resource_types == []
    assert cleared_act.preferred_additional_resource_ids == []
    assert cleared_act.preferred_resource_ids == []


def test_update_request_edge_cases_whitespace_dedupe_and_invalid_combinations(
    tmp_path: Path,
) -> None:
    """Verify request normalization, duplicate preservation rules, and invalid combinations."""
    with pytest.raises(ValidationError):
        UpdateActivityRequest(activity_id="act_bscs4a_os", unknown_field="nope")

    with pytest.raises(ValidationError):
        UpdateActivityRequest(
            activity_id="act_bscs4a_os",
            additional_resource_types=[],
            preferred_additional_resource_ids=["eq_proj_01"],
        )

    with pytest.raises(ValidationError):
        UpdateActivityRequest(activity_id="act_bscs4a_os", preferred_start_slots=[20])

    with pytest.raises(ValidationError):
        UpdateActivityRequest(
            activity_id="act_bscs4a_os", preferred_resource_ids=["   "]
        )

    normalized = UpdateActivityRequest(
        activity_id="  act_bscs4a_os ",
        title="  Operating Systems  ",
        additional_resource_types=[ResourceType.PROJECTOR, ResourceType.PROJECTOR],
        preferred_days=[DayOfWeek.MON, DayOfWeek.MON, DayOfWeek.WED],
        preferred_start_slots=[4, 4, 8],
        preferred_resource_ids=[" room_lh_102 ", "room_lh_102", "room_lh_101"],
    )
    assert normalized.activity_id == "act_bscs4a_os"
    assert normalized.title == "Operating Systems"
    assert normalized.additional_resource_types == [
        ResourceType.PROJECTOR,
        ResourceType.PROJECTOR,
    ]
    assert normalized.preferred_days == [DayOfWeek.MON, DayOfWeek.WED]
    assert normalized.preferred_start_slots == [4, 8]
    assert normalized.preferred_resource_ids == ["room_lh_102", "room_lh_101"]

    _, service = _make_service(tmp_path)
    # Specifying preferred_additional_resource_ids when existing activity requires none fails.
    with pytest.raises(ScheduleValidationError, match="additional_resource_types"):
        service.propose_update(
            UpdateActivityRequest(
                activity_id="act_bscs4a_os",
                preferred_additional_resource_ids=["eq_proj_01"],
            )
        )

    # Assigning BSCS-2A (size 55) to seminar room (max cap 30) yields infeasible rejected proposal.
    infeasible_cap = service.propose_update(
        UpdateActivityRequest(
            activity_id="act_bscs2a_pf",
            required_resource_type=ResourceType.SEMINAR_ROOM,
        )
    )
    assert infeasible_cap.status == ProposalStatus.REJECTED
    assert infeasible_cap.solver_status == SolverOutcomeStatus.INFEASIBLE.value
    assert infeasible_cap.validation_passed is False


def test_update_solver_model_invalid_and_lifecycle_tampering_guards(
    tmp_path: Path,
) -> None:
    """Verify MODEL_INVALID, double-approve/rejected guards, and candidate tampering protection."""
    store_path = tmp_path / "schedule_store.json"
    repo = LocalJsonRepository(store_path)
    repo.initialize_if_empty(build_cs_department_seed())

    def _model_invalid_solver(working_state: ScheduleState, **kwargs: object) -> SolverResult:
        return SolverResult(
            status=SolverOutcomeStatus.MODEL_INVALID,
            message="Simulated CP-SAT model validation failure.",
            solve_time_ms=0.5,
        )

    bad_model_service = SchedulerService(repository=repo, solver_fn=_model_invalid_solver)
    bad_prop = bad_model_service.propose_update(
        UpdateActivityRequest(activity_id="act_bscs4a_os", duration_slots=4)
    )
    assert bad_prop.status == ProposalStatus.REJECTED
    assert bad_prop.solver_status == SolverOutcomeStatus.MODEL_INVALID.value
    assert bad_prop.validation_passed is False
    assert repo.get_active_schedule().revision_number == 1

    # Tampered on-disk proposed_state must fail re-validation at approve_proposal time.
    service = SchedulerService(repository=repo)
    valid_prop = service.propose_update(
        UpdateActivityRequest(
            activity_id="act_bscs4a_os",
            title="Operating Systems (Tamper Check)",
        )
    )
    raw = json.loads(store_path.read_text(encoding="utf-8"))
    for assign in raw["proposals"][valid_prop.proposal_id]["proposed_state"]["assignments"]:
        if assign["activity_id"] == "act_bscs4a_os":
            assign["day"] = DayOfWeek.FRI.value
            assign["start_slot"] = 10
            assign["end_slot"] = 13
    store_path.write_text(json.dumps(raw, indent=2), encoding="utf-8")

    with pytest.raises(ScheduleValidationError):
        service.approve_proposal(valid_prop.proposal_id, actor="hod_cs")
    assert repo.get_active_schedule().revision_number == 1

    # Rejected or already-approved proposals cannot be approved.
    fresh_prop = service.propose_update(
        UpdateActivityRequest(
            activity_id="act_bscs4a_os",
            title="Operating Systems II",
        )
    )
    rejected = service.reject_proposal(fresh_prop.proposal_id)
    assert rejected.status == ProposalStatus.REJECTED
    with pytest.raises(ScheduleValidationError):
        service.approve_proposal(fresh_prop.proposal_id)

    prop_approve = service.propose_update(
        UpdateActivityRequest(
            activity_id="act_bscs4a_os",
            title="Operating Systems III",
        )
    )
    committed = service.approve_proposal(prop_approve.proposal_id, actor="hod_cs")
    assert committed.revision_number == 2
    with pytest.raises(ScheduleValidationError):
        service.approve_proposal(prop_approve.proposal_id, actor="hod_cs")


def test_update_diff_combinations_and_allow_move_others_history(tmp_path: Path) -> None:
    """Verify metadata-only diff accuracy, partial preservation, and history moved_activity_ids."""
    _, service_meta = _make_service(tmp_path / "meta")
    before = service_meta.repository.get_active_schedule()
    before_os = next(a for a in before.activities if a.id == "act_bscs4a_os")

    prop_meta = service_meta.propose_update(
        UpdateActivityRequest(
            activity_id="act_bscs4a_os",
            title="Operating Systems & Kernel Design",
        )
    )
    assert prop_meta.status == ProposalStatus.PENDING
    assert prop_meta.moved_activity_ids == []
    after_os = next(
        a for a in prop_meta.proposed_state.activities if a.id == "act_bscs4a_os"
    )
    assert after_os.person_id == before_os.person_id
    assert after_os.group_id == before_os.group_id
    assert after_os.duration_slots == before_os.duration_slots
    assert after_os.required_resource_type == before_os.required_resource_type
    assert after_os.preferred_days == before_os.preferred_days
    assert after_os.preferred_start_slots == before_os.preferred_start_slots
    assert after_os.preferred_resource_ids == before_os.preferred_resource_ids

    os_diff = next(d for d in prop_meta.diffs if d.activity_id == "act_bscs4a_os")
    assert os_diff.change_type == "MODIFIED"
    assert os_diff.changed_fields == ["title"]
    assert os_diff.day_time_changed is False
    assert os_diff.primary_resource_changed is False
    assert os_diff.additional_resources_changed is False
    assert all(
        d.change_type == "UNCHANGED"
        for d in prop_meta.diffs
        if d.activity_id != "act_bscs4a_os"
    )

    # Tight collision with allow_move_others=True records moved non-target IDs in history.
    tight_repo, tight_service = _make_service(
        tmp_path / "tight", seed=_make_tight_collision_seed()
    )
    prop_move = tight_service.propose_update(
        UpdateActivityRequest(
            activity_id="act_target",
            duration_slots=4,
            allow_move_others=True,
        )
    )
    assert prop_move.status == ProposalStatus.PENDING
    assert prop_move.moved_activity_ids == ["act_blocker"]
    target_diff = next(d for d in prop_move.diffs if d.activity_id == "act_target")
    blocker_diff = next(d for d in prop_move.diffs if d.activity_id == "act_blocker")
    assert target_diff.change_type == "MODIFIED"
    assert target_diff.changed_fields == ["duration_slots"]
    assert blocker_diff.change_type == "MOVED"
    assert blocker_diff.day_time_changed is True
    assert blocker_diff.primary_resource_changed is False

    committed = tight_service.approve_proposal(prop_move.proposal_id, actor="hod_cs")
    assert committed.revision_number == 2
    assert tight_repo.list_history()[-1].moved_activity_ids == ["act_blocker"]
    val = validate_schedule(
        baseline_state=_make_tight_collision_seed(),
        candidate_state=committed,
        operation=OperationType.UPDATE,
        allow_move_others=True,
        target_activity_id="act_target",
    )
    assert val.passed is True, val.errors


def test_update_approval_rejects_valid_but_tampered_metadata_and_resource_states(
    tmp_path: Path,
) -> None:
    """Prove approval commits only the exact validated state, rejecting valid-but-altered states."""

    def _run_tamper_scenario(
        name: str,
        request: UpdateActivityRequest,
        mutate_raw_proposed_state,
    ) -> None:
        store_path = tmp_path / name / "schedule_store.json"
        repo = LocalJsonRepository(store_path)
        baseline = repo.initialize_if_empty(build_cs_department_seed())
        service = SchedulerService(repository=repo)

        proposal = service.propose_update(request)
        assert proposal.status == ProposalStatus.PENDING
        assert proposal.validated_state_hash == compute_schedule_state_fingerprint(
            proposal.proposed_state
        )
        original_hash = proposal.validated_state_hash

        # Mutate proposed_state directly in on-disk JSON without changing integrity fields.
        raw = json.loads(store_path.read_text(encoding="utf-8"))
        raw_prop = raw["proposals"][proposal.proposal_id]
        mutate_raw_proposed_state(raw_prop["proposed_state"])
        assert raw_prop["validated_state_hash"] == original_hash
        store_path.write_text(json.dumps(raw, indent=2), encoding="utf-8")

        # Confirm the tampered candidate is still mathematically valid per deterministic validator.
        tampered_prop = repo.get_proposal(proposal.proposal_id)
        assert tampered_prop.validated_state_hash == original_hash
        tampered_validation = validate_schedule(
            baseline_state=baseline,
            candidate_state=tampered_prop.proposed_state,
            operation=OperationType.UPDATE,
            allow_move_others=False,
            target_activity_id=request.activity_id,
        )
        assert tampered_validation.passed is True, tampered_validation.errors

        # Neither service.approve_proposal nor direct repository.commit_proposal may commit it.
        with pytest.raises(ScheduleValidationError, match="integrity|validated|diff"):
            service.approve_proposal(proposal.proposal_id, actor="hod_cs")
        with pytest.raises(ScheduleValidationError, match="integrity"):
            repo.commit_proposal(proposal.proposal_id, actor="hod_cs")

        after = repo.get_active_schedule()
        assert after.revision_number == 1
        assert after == baseline

    # 1a. Valid target metadata alteration (title altered after validation).
    def _alter_title(state_dict: dict) -> None:
        for act in state_dict["activities"]:
            if act["id"] == "act_bscs4a_os":
                act["title"] = "Operating Systems (Tampered Valid Title)"

    _run_tamper_scenario(
        "meta_title",
        UpdateActivityRequest(
            activity_id="act_bscs4a_os",
            title="Operating Systems (Original Validated)",
        ),
        _alter_title,
    )

    # 1b. Subtle target preference alteration (preferred_days changed cleanly without altering diffs).
    def _alter_preferred_days(state_dict: dict) -> None:
        for act in state_dict["activities"]:
            if act["id"] == "act_bscs4a_os":
                act["preferred_days"] = [DayOfWeek.MON.value]

    _run_tamper_scenario(
        "meta_pref_days",
        UpdateActivityRequest(
            activity_id="act_bscs4a_os",
            preferred_days=[DayOfWeek.THU],
        ),
        _alter_preferred_days,
    )

    # 2a. Valid target primary resource alteration (validated LH-101 -> tampered back to valid LH-102 at FRI 4..7).
    def _alter_room(state_dict: dict) -> None:
        for assign in state_dict["assignments"]:
            if assign["activity_id"] == "act_bscs4a_os":
                assign["resource_id"] = "room_lh_102"

    _run_tamper_scenario(
        "valid_room_swap",
        UpdateActivityRequest(
            activity_id="act_bscs4a_os",
            preferred_resource_ids=["room_lh_101"],
        ),
        _alter_room,
    )

    # 2b. Valid target instructor alteration (inst_tariq -> available free inst_ayesha at FRI 4..7).
    def _alter_instructor(state_dict: dict) -> None:
        for act in state_dict["activities"]:
            if act["id"] == "act_bscs4a_os":
                act["person_id"] = "inst_ayesha"

    _run_tamper_scenario(
        "valid_instructor_swap",
        UpdateActivityRequest(
            activity_id="act_bscs4a_os",
            person_id="inst_tariq",
        ),
        _alter_instructor,
    )


def test_legacy_pending_proposal_without_fingerprint_is_readable_but_unapprovable(
    tmp_path: Path,
) -> None:
    """Verify legacy pre-fingerprint UPDATE proposals deserialize for inspection but cannot commit."""
    store_path = tmp_path / "schedule_store.json"
    repo = LocalJsonRepository(store_path)
    baseline = repo.initialize_if_empty(build_cs_department_seed())
    before_history = repo.list_history()
    service = SchedulerService(repository=repo)

    prop = service.propose_update(
        UpdateActivityRequest(
            activity_id="act_bscs4a_os",
            title="Operating Systems (Legacy Pending)",
        )
    )

    # Strip validated_state_hash to simulate a PENDING proposal written prior to fingerprinting.
    raw = json.loads(store_path.read_text(encoding="utf-8"))
    del raw["proposals"][prop.proposal_id]["validated_state_hash"]
    store_path.write_text(json.dumps(raw, indent=2), encoding="utf-8")

    # Readable, deserializable, and inspectable alongside accessible history.
    reloaded = repo.get_proposal(prop.proposal_id)
    assert reloaded.status == ProposalStatus.PENDING
    assert reloaded.validated_state_hash is None
    assert reloaded.summary == prop.summary
    assert (
        next(a for a in reloaded.proposed_state.activities if a.id == "act_bscs4a_os").title
        == "Operating Systems (Legacy Pending)"
    )
    assert repo.list_history() == before_history

    # Both service approval and direct repository commit must reject without creating a fingerprint.
    with pytest.raises(
        ScheduleValidationError,
        match=r"integrity fingerprint.*recreated",
    ):
        service.approve_proposal(prop.proposal_id, actor="hod_cs")

    with pytest.raises(
        ScheduleValidationError,
        match=r"integrity fingerprint.*recreated",
    ):
        repo.commit_proposal(prop.proposal_id, actor="hod_cs")

    assert repo.get_proposal(prop.proposal_id).validated_state_hash is None
    assert repo.get_proposal(prop.proposal_id).status == ProposalStatus.PENDING
    after = repo.get_active_schedule()
    assert after.revision_number == 1
    assert after == baseline
    assert repo.list_history() == before_history
