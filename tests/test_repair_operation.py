"""Comprehensive tests for Phase 7 REPAIR operation, disruption detection, and integrity."""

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
    EntityUnavailability,
    Group,
    OperationType,
    Person,
    ProposalStatus,
    RepairProposalContext,
    RepairRequest,
    RepairScheduleRequest,
    Resource,
    ResourceType,
    ScheduleState,
    ScheduleValidationError,
    StaleProposalError,
    TimeWindow,
    compute_repair_context_fingerprint,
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


def _make_tight_repair_seed() -> ScheduleState:
    """Create a tight fixture where repairing act_affected requires moving act_blocker."""
    mon_0_4 = [TimeWindow(day=DayOfWeek.MON, start_slot=0, end_slot=4)]
    mon_0_6 = [TimeWindow(day=DayOfWeek.MON, start_slot=0, end_slot=6)]
    mon_6_8 = [TimeWindow(day=DayOfWeek.MON, start_slot=6, end_slot=8)]
    return ScheduleState(
        people=[
            Person(id="p1", name="Dr. A", availability=mon_0_4),
            Person(id="p2", name="Dr. B", availability=mon_0_6),
            Person(id="p3", name="Dr. C", availability=mon_6_8),
        ],
        groups=[
            Group(id="g1", name="BSCS-2A", size=30, availability=mon_0_4),
            Group(id="g2", name="BSCS-4A", size=30, availability=mon_0_6),
            Group(id="g3", name="BSCS-6A", size=30, availability=mon_6_8),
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
                id="lh2",
                name="LH-102",
                resource_type=ResourceType.LECTURE_HALL,
                capacity=80,
                operating_hours=mon_6_8,
            ),
        ],
        activities=[
            Activity(
                id="act_affected",
                title="Affected Course",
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
            Activity(
                id="act_idle",
                title="Unaffected Idle Class",
                person_id="p3",
                group_id="g3",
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
            Assignment(
                activity_id="act_idle",
                day=DayOfWeek.MON,
                start_slot=6,
                end_slot=8,
                resource_id="lh2",
            ),
        ],
    )


def test_repair_teacher_and_group_unavailability_auto_detects_and_preserves_unaffected(
    tmp_path: Path,
) -> None:
    """Scenarios 1-5: Teacher/group outages auto-detect affected classes and leave others fixed."""
    repo, service = _make_service(tmp_path / "faculty")
    baseline = repo.get_active_schedule()
    base_assign = {a.activity_id: a for a in baseline.assignments}

    # inst_kamran teaches act_bscs4a_os (FRI 4..7) and act_bscs4a_dsa_lab (TUE 5..9).
    # Marking him unavailable Friday morning affects only act_bscs4a_os.
    req = RepairRequest(
        reason="Prof. Kamran attending HEC accreditation meeting Friday morning",
        unavailable_people=[
            EntityUnavailability(
                entity_id="inst_kamran",
                windows=[TimeWindow(day=DayOfWeek.FRI, start_slot=0, end_slot=10)],
            )
        ],
        allow_move_others=False,
    )
    prop = service.propose_repair(req)

    assert prop.status == ProposalStatus.PENDING
    assert prop.operation == OperationType.REPAIR
    assert prop.solver_status == SolverOutcomeStatus.OPTIMAL.value
    assert prop.validation_passed is True
    assert prop.affected_activity_ids == ["act_bscs4a_os"]
    assert prop.moved_activity_ids == ["act_bscs4a_os"]
    assert prop.moved_affected_activity_ids == ["act_bscs4a_os"]
    assert prop.moved_unaffected_activity_ids == []
    assert prop.moved_unaffected_count == 0
    assert prop.validated_state_hash == compute_schedule_state_fingerprint(prop.proposed_state)
    assert prop.repair_context is not None
    assert prop.validated_context_hash == compute_repair_context_fingerprint(prop.repair_context)

    new_assign = {a.activity_id: a for a in prop.proposed_state.assignments}
    os_after = new_assign["act_bscs4a_os"]
    assert not (os_after.day == DayOfWeek.FRI and os_after.start_slot < 10)
    for act_id, orig in base_assign.items():
        if act_id != "act_bscs4a_os":
            assert new_assign[act_id].placement_signature() == orig.placement_signature()

    diff_os = next(d for d in prop.diffs if d.activity_id == "act_bscs4a_os")
    assert diff_os.change_type == "MOVED"
    assert diff_os.affected_by_disruption is True
    assert repo.get_active_schedule().revision_number == 1

    # Student group unavailability also auto-detects and resolves cleanly.
    _, group_service = _make_service(tmp_path / "group")
    group_prop = group_service.propose_repair(
        RepairScheduleRequest(
            reason="BSCS-6A industry seminar Thursday morning",
            unavailable_groups=[
                EntityUnavailability(
                    entity_id="grp_bscs_6a",
                    windows=[TimeWindow(day=DayOfWeek.THU, start_slot=0, end_slot=10)],
                )
            ],
        )
    )
    assert group_prop.status == ProposalStatus.PENDING
    assert group_prop.affected_activity_ids == ["act_bscs6a_ai"]
    group_ai = next(
        a for a in group_prop.proposed_state.assignments if a.activity_id == "act_bscs6a_ai"
    )
    assert not (group_ai.day == DayOfWeek.THU and group_ai.start_slot < 10)


def test_repair_room_lab_and_projector_disruptions(tmp_path: Path) -> None:
    """Scenarios 6-9: Primary room, lab closure, and projector outages resolve with constraints intact."""
    # 6. Primary lecture hall unavailability (LH-102 closed TUE morning -> repairs act_bscs4a_dsa).
    _, lh_service = _make_service(tmp_path / "lh")
    lh_prop = lh_service.propose_repair(
        RepairScheduleRequest(
            reason="LH-102 electrical maintenance Tuesday morning",
            unavailable_resources=[
                EntityUnavailability(
                    entity_id="room_lh_102",
                    windows=[TimeWindow(day=DayOfWeek.TUE, start_slot=0, end_slot=10)],
                )
            ],
        )
    )
    assert lh_prop.status == ProposalStatus.PENDING
    assert lh_prop.affected_activity_ids == ["act_bscs4a_dsa"]
    dsa_after = next(
        a for a in lh_prop.proposed_state.assignments if a.activity_id == "act_bscs4a_dsa"
    )
    assert not (
        dsa_after.resource_id == "room_lh_102"
        and dsa_after.day == DayOfWeek.TUE
        and dsa_after.start_slot < 10
    )

    # 7. Computer lab closure (LAB-A closed Wednesday morning -> moves act_bscs6a_cn_lab to LAB-B).
    _, lab_service = _make_service(tmp_path / "lab")
    lab_prop = lab_service.propose_repair(
        RepairScheduleRequest(
            reason="LAB-A network outage Wednesday morning",
            unavailable_resources=[
                EntityUnavailability(
                    entity_id="room_lab_a",
                    windows=[TimeWindow(day=DayOfWeek.WED, start_slot=0, end_slot=10)],
                )
            ],
        )
    )
    assert lab_prop.status == ProposalStatus.PENDING
    assert lab_prop.affected_activity_ids == ["act_bscs6a_cn_lab"]
    cn_after = next(
        a for a in lab_prop.proposed_state.assignments if a.activity_id == "act_bscs6a_cn_lab"
    )
    assert cn_after.resource_id == "room_lab_b"

    # 8 & 9. Projector unavailability with two classes sharing PROJ-01 on MON/THU resolves clash.
    seed = build_cs_department_seed()
    seed.activities.append(
        Activity(
            id="act_bscs2a_se",
            title="Software Engineering",
            person_id="inst_tariq",
            group_id="grp_bscs_2a",
            duration_slots=3,
            required_resource_type=ResourceType.LECTURE_HALL,
            additional_resource_types=[ResourceType.PROJECTOR],
        )
    )
    seed.assignments.append(
        Assignment(
            activity_id="act_bscs2a_se",
            day=DayOfWeek.THU,
            start_slot=6,
            end_slot=9,
            resource_id="room_lh_101",
            additional_resource_ids=["eq_proj_01"],
        )
    )
    _, proj_service = _make_service(tmp_path / "proj", seed=seed)
    proj_prop = proj_service.propose_repair(
        RepairScheduleRequest(
            reason="PROJ-01 lamp replacement Thursday 08:00-13:00",
            unavailable_resources=[
                EntityUnavailability(
                    entity_id="eq_proj_01",
                    windows=[TimeWindow(day=DayOfWeek.THU, start_slot=0, end_slot=10)],
                )
            ],
        )
    )
    assert proj_prop.status == ProposalStatus.PENDING
    assert set(proj_prop.affected_activity_ids) == {"act_bscs6a_ai", "act_bscs2a_se"}
    res_map = {r.id: r for r in proj_prop.proposed_state.resources}
    for act_id in proj_prop.affected_activity_ids:
        assign = next(
            a for a in proj_prop.proposed_state.assignments if a.activity_id == act_id
        )
        assert assign.additional_resource_ids == ["eq_proj_01"]
        assert not (assign.day == DayOfWeek.THU and assign.start_slot < 10)
        assert res_map[assign.resource_id].resource_type == ResourceType.LECTURE_HALL


def test_repair_movement_policies_locked_vs_permitted_and_lexicographic(
    tmp_path: Path,
) -> None:
    """Scenarios 10-14: allow_move_others=False blocks ripple moves; True minimizes moves."""
    # Disrupted p1 loses MON 0..2; p1 only has MON 2..4 remaining, occupied by act_blocker.
    locked_req = RepairScheduleRequest(
        reason="Dr. A unavailable MON 0..2",
        unavailable_people=[
            EntityUnavailability(
                entity_id="p1",
                windows=[TimeWindow(day=DayOfWeek.MON, start_slot=0, end_slot=2)],
            )
        ],
        allow_move_others=False,
    )
    repo, service = _make_service(tmp_path / "tight", seed=_make_tight_repair_seed())
    locked_prop = service.propose_repair(locked_req)

    assert locked_prop.status == ProposalStatus.REJECTED
    assert locked_prop.solver_status == SolverOutcomeStatus.INFEASIBLE.value
    assert locked_prop.validation_passed is False
    assert locked_prop.validated_state_hash is None
    assert locked_prop.validated_context_hash is None
    assert "allow_move_others=False" in locked_prop.validation_errors[0]
    assert repo.get_active_schedule().revision_number == 1

    # Now permit moving unaffected activities -> Stage 1 moves ONLY act_affected + act_blocker,
    # keeping act_idle completely untouched at MON 6..8.
    permitted_req = RepairScheduleRequest(
        reason="Dr. A unavailable MON 0..2",
        unavailable_people=[
            EntityUnavailability(
                entity_id="p1",
                windows=[TimeWindow(day=DayOfWeek.MON, start_slot=0, end_slot=2)],
            )
        ],
        allow_move_others=True,
    )
    permitted_prop = service.propose_repair(permitted_req)

    assert permitted_prop.status == ProposalStatus.PENDING
    assert permitted_prop.solver_status == SolverOutcomeStatus.OPTIMAL.value
    assert permitted_prop.affected_activity_ids == ["act_affected"]
    assert set(permitted_prop.moved_activity_ids) == {"act_affected", "act_blocker"}
    assert permitted_prop.moved_affected_activity_ids == ["act_affected"]
    assert permitted_prop.moved_unaffected_activity_ids == ["act_blocker"]
    assert permitted_prop.moved_existing_count == 2
    assert permitted_prop.moved_unaffected_count == 1
    assert permitted_prop.moved_non_target_count == 1

    by_diff = {d.activity_id: d for d in permitted_prop.diffs}
    assert by_diff["act_affected"].change_type == "MOVED"
    assert by_diff["act_affected"].affected_by_disruption is True
    assert by_diff["act_blocker"].change_type == "MOVED"
    assert by_diff["act_blocker"].affected_by_disruption is False
    assert by_diff["act_idle"].change_type == "UNCHANGED"
    assert by_diff["act_idle"].affected_by_disruption is False

    # Approving allow_move_others=True REPAIR records both moved IDs accurately in history.
    committed = service.approve_proposal(permitted_prop.proposal_id, actor="hod_cs")
    assert committed.revision_number == 2
    hist_entry = repo.list_history()[-1]
    assert hist_entry.operation == OperationType.REPAIR
    assert set(hist_entry.moved_activity_ids) == {"act_affected", "act_blocker"}

    # Explicit affected_activity_ids without downtime windows also supported and approvable cleanly.
    exp_repo, exp_service = _make_service(tmp_path / "explicit")
    explicit_prop = exp_service.propose_repair(
        RepairScheduleRequest(
            reason="Optimize AI course placement explicitly",
            affected_activity_ids=["act_bscs6a_ai"],
            allow_move_others=False,
        )
    )
    assert explicit_prop.status == ProposalStatus.PENDING
    assert explicit_prop.affected_activity_ids == ["act_bscs6a_ai"]
    exp_committed = exp_service.approve_proposal(explicit_prop.proposal_id, actor="hod_cs")
    assert exp_committed.revision_number == 2


def test_repair_request_validation_and_malformed_inputs(tmp_path: Path) -> None:
    """Scenarios 15-19: Missing disruptions and nonexistent or malformed references are rejected."""
    with pytest.raises(ValidationError):
        RepairScheduleRequest(reason="Missing disruption and affected IDs")

    with pytest.raises(ValidationError):
        RepairScheduleRequest(
            reason="   ",
            affected_activity_ids=["act_bscs4a_os"],
        )

    with pytest.raises(ValidationError):
        RepairScheduleRequest(
            reason="Unknown field",
            affected_activity_ids=["act_bscs4a_os"],
            extra_unknown="bad",
        )

    with pytest.raises(ValidationError):
        EntityUnavailability(entity_id="inst_tariq", windows=[])

    with pytest.raises(ValidationError):
        EntityUnavailability(
            entity_id="   ",
            windows=[TimeWindow(day=DayOfWeek.MON, start_slot=0, end_slot=2)],
        )

    solver_called = False

    def _fail_if_called(*args: object, **kwargs: object) -> SolverResult:
        nonlocal solver_called
        solver_called = True
        raise AssertionError("Solver should never be called for invalid REPAIR requests.")

    repo = LocalJsonRepository(tmp_path / "schedule_store.json")
    repo.initialize_if_empty(build_cs_department_seed())
    service = SchedulerService(repository=repo, solver_fn=_fail_if_called)

    # Empty model_construct bypass rejected before solver.
    empty_bypass = RepairScheduleRequest.model_construct(
        reason="Bypassed empty request",
        unavailable_people=[],
        unavailable_resources=[],
        unavailable_groups=[],
        affected_activity_ids=[],
        allow_move_others=False,
    )
    with pytest.raises(ScheduleValidationError):
        service.propose_repair(empty_bypass)

    # Nonexistent activity ID rejected.
    with pytest.raises(EntityNotFoundError):
        service.propose_repair(
            RepairScheduleRequest(
                reason="Missing activity",
                affected_activity_ids=["act_nonexistent"],
            )
        )

    # Nonexistent instructor, resource, and group references rejected.
    win = [TimeWindow(day=DayOfWeek.MON, start_slot=0, end_slot=4)]
    with pytest.raises(EntityNotFoundError):
        service.propose_repair(
            RepairScheduleRequest(
                reason="Missing instructor",
                unavailable_people=[EntityUnavailability(entity_id="inst_missing", windows=win)],
            )
        )
    with pytest.raises(EntityNotFoundError):
        service.propose_repair(
            RepairScheduleRequest(
                reason="Missing resource",
                unavailable_resources=[EntityUnavailability(entity_id="room_missing", windows=win)],
            )
        )
    with pytest.raises(EntityNotFoundError):
        service.propose_repair(
            RepairScheduleRequest(
                reason="Missing group",
                unavailable_groups=[EntityUnavailability(entity_id="grp_missing", windows=win)],
            )
        )

    assert solver_called is False


def test_repair_no_changes_needed_and_honest_status_handling(tmp_path: Path) -> None:
    """Scenarios 20-24: NO_CHANGES_NEEDED, INFEASIBLE, UNKNOWN, MODEL_INVALID, FEASIBLE, and validator guards."""
    # 20. Disruption hitting zero classes returns NO_CHANGES_NEEDED without persisting PENDING proposal.
    solver_invoked = False

    def _never_called_solver(*args: object, **kwargs: object) -> SolverResult:
        nonlocal solver_invoked
        solver_invoked = True
        raise AssertionError("Solver should not run when no activities are affected.")

    repo_ncn = LocalJsonRepository(tmp_path / "ncn" / "store.json")
    repo_ncn.initialize_if_empty(build_cs_department_seed())
    service_ncn = SchedulerService(repository=repo_ncn, solver_fn=_never_called_solver)

    ncn_prop = service_ncn.propose_repair(
        RepairScheduleRequest(
            reason="PROJ-01 early inspection MON 08:00-10:00",
            unavailable_resources=[
                EntityUnavailability(
                    entity_id="eq_proj_01",
                    windows=[TimeWindow(day=DayOfWeek.MON, start_slot=0, end_slot=4)],
                )
            ],
        )
    )
    assert solver_invoked is False
    assert ncn_prop.solver_status == SolverOutcomeStatus.NO_CHANGES_NEEDED.value
    assert ncn_prop.status != ProposalStatus.PENDING
    assert ncn_prop.validation_passed is True
    assert ncn_prop.affected_activity_ids == []
    assert ncn_prop.moved_activity_ids == []
    assert ncn_prop.validated_state_hash is None
    assert repo_ncn.get_active_schedule().revision_number == 1
    with pytest.raises(EntityNotFoundError):
        repo_ncn.get_proposal(ncn_prop.proposal_id)

    # 21. Infeasible recovery (visiting faculty inst_bilal loses all MON & WED hours).
    _, inf_service = _make_service(tmp_path / "inf")
    inf_prop = inf_service.propose_repair(
        RepairScheduleRequest(
            reason="Prof. Bilal on leave all week",
            unavailable_people=[
                EntityUnavailability(
                    entity_id="inst_bilal",
                    windows=[
                        TimeWindow(day=DayOfWeek.MON, start_slot=0, end_slot=9),
                        TimeWindow(day=DayOfWeek.WED, start_slot=0, end_slot=9),
                    ],
                )
            ],
        )
    )
    assert inf_prop.status == ProposalStatus.REJECTED
    assert inf_prop.solver_status == SolverOutcomeStatus.INFEASIBLE.value
    assert inf_prop.validation_passed is False
    assert inf_prop.validated_state_hash is None
    assert inf_prop.validated_context_hash is None

    # 22. UNKNOWN stays distinct from INFEASIBLE.
    repo_unk = LocalJsonRepository(tmp_path / "unk" / "store.json")
    repo_unk.initialize_if_empty(build_cs_department_seed())
    unk_service = SchedulerService(
        repository=repo_unk,
        solver_fn=lambda *args, **kwargs: SolverResult(
            status=SolverOutcomeStatus.UNKNOWN,
            message=describe_solver_status(SolverOutcomeStatus.UNKNOWN),
            solve_time_ms=5000.0,
        ),
    )
    unk_prop = unk_service.propose_repair(
        RepairScheduleRequest(
            reason="Solver timeout test",
            unavailable_resources=[
                EntityUnavailability(
                    entity_id="eq_proj_01",
                    windows=[TimeWindow(day=DayOfWeek.THU, start_slot=0, end_slot=10)],
                )
            ],
        )
    )
    assert unk_prop.status == ProposalStatus.REJECTED
    assert unk_prop.solver_status == SolverOutcomeStatus.UNKNOWN.value
    assert "not proven" in unk_prop.summary.lower()
    assert "proven infeasible" not in unk_prop.summary.lower()

    # 23. MODEL_INVALID surfaced accurately.
    repo_inv = LocalJsonRepository(tmp_path / "minv" / "store.json")
    repo_inv.initialize_if_empty(build_cs_department_seed())
    minv_service = SchedulerService(
        repository=repo_inv,
        solver_fn=lambda *args, **kwargs: SolverResult(
            status=SolverOutcomeStatus.MODEL_INVALID,
            message=describe_solver_status(SolverOutcomeStatus.MODEL_INVALID),
            solve_time_ms=1.0,
        ),
    )
    minv_prop = minv_service.propose_repair(
        RepairScheduleRequest(
            reason="Model invalid test",
            unavailable_resources=[
                EntityUnavailability(
                    entity_id="eq_proj_01",
                    windows=[TimeWindow(day=DayOfWeek.THU, start_slot=0, end_slot=10)],
                )
            ],
        )
    )
    assert minv_prop.status == ProposalStatus.REJECTED
    assert minv_prop.solver_status == SolverOutcomeStatus.MODEL_INVALID.value
    assert minv_prop.validation_passed is False

    # 24. Validator-rejected solver result (e.g. buggy solver ignores outage) never becomes PENDING.
    repo_bad = LocalJsonRepository(tmp_path / "bad" / "store.json")
    seed_bad = repo_bad.initialize_if_empty(build_cs_department_seed())
    bad_service = SchedulerService(
        repository=repo_bad,
        solver_fn=lambda *args, **kwargs: SolverResult(
            status=SolverOutcomeStatus.OPTIMAL,
            assignments=list(seed_bad.assignments),  # Unrepaired! Still on THU 2..5
            solve_time_ms=1.0,
            message="Simulated buggy solver leaving outage unresolved.",
        ),
    )
    bad_prop = bad_service.propose_repair(
        RepairScheduleRequest(
            reason="Buggy solver outage test",
            unavailable_resources=[
                EntityUnavailability(
                    entity_id="eq_proj_01",
                    windows=[TimeWindow(day=DayOfWeek.THU, start_slot=0, end_slot=10)],
                )
            ],
        )
    )
    assert bad_prop.status == ProposalStatus.REJECTED
    assert bad_prop.validation_passed is False
    assert bad_prop.validated_state_hash is None
    assert bad_prop.validated_context_hash is None
    assert any("Additional resource 'PROJ-01' is unavailable" in e for e in bad_prop.validation_errors)
    with pytest.raises(EntityNotFoundError):
        repo_bad.get_proposal(bad_prop.proposal_id)

    # FEASIBLE status distinguishes cleanly from OPTIMAL and produces PENDING when valid.
    _, real_service = _make_service(tmp_path / "feasible_ref")
    real_feasible_cand = real_service.propose_repair(
        RepairScheduleRequest(
            reason="PROJ-01 maintenance",
            unavailable_resources=[
                EntityUnavailability(
                    entity_id="eq_proj_01",
                    windows=[TimeWindow(day=DayOfWeek.THU, start_slot=0, end_slot=10)],
                )
            ],
        )
    )
    repo_feas = LocalJsonRepository(tmp_path / "feas" / "store.json")
    repo_feas.initialize_if_empty(build_cs_department_seed())
    feas_service = SchedulerService(
        repository=repo_feas,
        solver_fn=lambda *args, **kwargs: SolverResult(
            status=SolverOutcomeStatus.FEASIBLE,
            assignments=list(real_feasible_cand.proposed_state.assignments),
            solve_time_ms=10.0,
            message=describe_solver_status(SolverOutcomeStatus.FEASIBLE),
        ),
    )
    feas_prop = feas_service.propose_repair(
        RepairScheduleRequest(
            reason="PROJ-01 maintenance",
            unavailable_resources=[
                EntityUnavailability(
                    entity_id="eq_proj_01",
                    windows=[TimeWindow(day=DayOfWeek.THU, start_slot=0, end_slot=10)],
                )
            ],
        )
    )
    assert feas_prop.status == ProposalStatus.PENDING
    assert feas_prop.solver_status == SolverOutcomeStatus.FEASIBLE.value


def test_repair_proposal_lifecycle_history_stale_and_integrity_protection(
    tmp_path: Path,
) -> None:
    """Scenarios 25-35: Approval, rejection, stale, double-approve, and state/context tampering."""
    # Lifecycle: approve commits rev 2 + OperationType.REPAIR history; reject/stale/double-approve guarded.
    store_path = tmp_path / "lifecycle" / "schedule_store.json"
    repo = LocalJsonRepository(store_path)
    baseline = repo.initialize_if_empty(build_cs_department_seed())
    service = SchedulerService(repository=repo)

    req_lab = RepairScheduleRequest(
        reason="LAB-A Wednesday morning outage",
        unavailable_resources=[
            EntityUnavailability(
                entity_id="room_lab_a",
                windows=[TimeWindow(day=DayOfWeek.WED, start_slot=0, end_slot=10)],
            )
        ],
    )
    prop_1 = service.propose_repair(req_lab)
    prop_2 = service.propose_repair(
        RepairScheduleRequest(
            reason="PROJ-01 Thursday morning outage",
            unavailable_resources=[
                EntityUnavailability(
                    entity_id="eq_proj_01",
                    windows=[TimeWindow(day=DayOfWeek.THU, start_slot=0, end_slot=10)],
                )
            ],
        )
    )
    prop_to_reject = service.propose_repair(req_lab)

    # Active schedule untouched while pending.
    assert repo.get_active_schedule().revision_number == 1
    assert repo.get_active_schedule() == baseline

    # Rejection leaves active schedule, revision, and history unchanged.
    history_before = repo.list_history()
    rejected = service.reject_proposal(prop_to_reject.proposal_id)
    assert rejected.status == ProposalStatus.REJECTED
    assert repo.get_active_schedule().revision_number == 1
    assert repo.list_history() == history_before

    # Approval increments revision 1 -> 2 and records OperationType.REPAIR in history.
    committed = service.approve_proposal(prop_1.proposal_id, actor="chairperson_cs")
    assert committed.revision_number == 2
    assert repo.get_proposal(prop_1.proposal_id).status == ProposalStatus.APPROVED
    history = repo.list_history()
    assert len(history) == 2
    assert history[-1].revision_number == 2
    assert history[-1].operation == OperationType.REPAIR
    assert history[-1].actor == "chairperson_cs"
    assert history[-1].proposal_id == prop_1.proposal_id
    assert history[-1].moved_activity_ids == ["act_bscs6a_cn_lab"]

    # Double approval rejected.
    with pytest.raises(ScheduleValidationError):
        service.approve_proposal(prop_1.proposal_id, actor="chairperson_cs")

    # Stale concurrent proposal rejected.
    with pytest.raises(StaleProposalError) as stale_exc:
        service.approve_proposal(prop_2.proposal_id, actor="chairperson_cs")
    assert stale_exc.value.expected_revision == 1
    assert stale_exc.value.actual_revision == 2

    # Integrity & tampering guards (scenarios 32-35):
    # (a) Valid-but-tampered proposed_state (changing act_bscs4a_os from resolved FRI to another valid FRI room)
    #     keeping hashes untouched must fail BOTH service.approve_proposal() and repo.commit_proposal().
    t_store = tmp_path / "tamper_state" / "schedule_store.json"
    t_repo = LocalJsonRepository(t_store)
    t_base = t_repo.initialize_if_empty(build_cs_department_seed())
    t_service = SchedulerService(repository=t_repo)
    os_prop = t_service.propose_repair(
        RepairScheduleRequest(
            reason="Prof. Kamran Friday morning leave",
            unavailable_people=[
                EntityUnavailability(
                    entity_id="inst_kamran",
                    windows=[TimeWindow(day=DayOfWeek.FRI, start_slot=0, end_slot=10)],
                )
            ],
        )
    )
    os_assign_orig = next(
        a for a in os_prop.proposed_state.assignments if a.activity_id == "act_bscs4a_os"
    )
    alt_room = "room_lh_101" if os_assign_orig.resource_id == "room_lh_102" else "room_lh_102"
    raw = json.loads(t_store.read_text(encoding="utf-8"))
    for a in raw["proposals"][os_prop.proposal_id]["proposed_state"]["assignments"]:
        if a["activity_id"] == "act_bscs4a_os":
            a["resource_id"] = alt_room
    t_store.write_text(json.dumps(raw, indent=2), encoding="utf-8")

    tampered_loaded = t_repo.get_proposal(os_prop.proposal_id)
    alt_val = validate_schedule(
        baseline_state=t_base,
        candidate_state=tampered_loaded.proposed_state,
        operation=OperationType.REPAIR,
        allow_move_others=False,
        affected_activity_ids={"act_bscs4a_os"},
        extra_unavailability=RepairScheduleRequest(
            reason="Prof. Kamran Friday morning leave",
            unavailable_people=[
                EntityUnavailability(
                    entity_id="inst_kamran",
                    windows=[TimeWindow(day=DayOfWeek.FRI, start_slot=0, end_slot=10)],
                )
            ],
        ),
    )
    assert alt_val.passed is True, alt_val.errors

    with pytest.raises(ScheduleValidationError, match="integrity"):
        t_service.approve_proposal(os_prop.proposal_id, actor="chairperson_cs")
    with pytest.raises(ScheduleValidationError, match="integrity"):
        t_repo.commit_proposal(os_prop.proposal_id, actor="chairperson_cs")
    assert t_repo.get_active_schedule().revision_number == 1
    assert t_repo.get_active_schedule() == t_base

    # (b) Tampered repair_context (keeping validated_state_hash and validated_context_hash unchanged)
    #     must fail BOTH service.approve_proposal() and repo.commit_proposal().
    ctx_store = tmp_path / "tamper_ctx" / "schedule_store.json"
    c_repo = LocalJsonRepository(ctx_store)
    c_base = c_repo.initialize_if_empty(build_cs_department_seed())
    c_service = SchedulerService(repository=c_repo)
    ctx_prop = c_service.propose_repair(req_lab)
    raw_ctx = json.loads(ctx_store.read_text(encoding="utf-8"))
    raw_ctx["proposals"][ctx_prop.proposal_id]["repair_context"]["reason"] = "Tampered reason"
    ctx_store.write_text(json.dumps(raw_ctx, indent=2), encoding="utf-8")

    with pytest.raises(ScheduleValidationError, match="repair-context integrity"):
        c_service.approve_proposal(ctx_prop.proposal_id, actor="chairperson_cs")
    with pytest.raises(ScheduleValidationError, match="repair-context integrity"):
        c_repo.commit_proposal(ctx_prop.proposal_id, actor="chairperson_cs")
    assert c_repo.get_active_schedule().revision_number == 1
    assert c_repo.get_active_schedule() == c_base

    # (c) Missing fingerprints rejected by both service and direct repository commit.
    miss_store = tmp_path / "missing_fp" / "schedule_store.json"
    m_repo = LocalJsonRepository(miss_store)
    m_base = m_repo.initialize_if_empty(build_cs_department_seed())
    m_service = SchedulerService(repository=m_repo)
    m_prop = m_service.propose_repair(req_lab)
    raw_miss = json.loads(miss_store.read_text(encoding="utf-8"))
    del raw_miss["proposals"][m_prop.proposal_id]["validated_context_hash"]
    miss_store.write_text(json.dumps(raw_miss, indent=2), encoding="utf-8")

    with pytest.raises(ScheduleValidationError, match="integrity fingerprint"):
        m_service.approve_proposal(m_prop.proposal_id, actor="chairperson_cs")
    with pytest.raises(ScheduleValidationError, match="integrity fingerprint"):
        m_repo.commit_proposal(m_prop.proposal_id, actor="chairperson_cs")
    assert m_repo.get_active_schedule() == m_base

    raw_miss2 = json.loads(miss_store.read_text(encoding="utf-8"))
    del raw_miss2["proposals"][m_prop.proposal_id]["validated_state_hash"]
    miss_store.write_text(json.dumps(raw_miss2, indent=2), encoding="utf-8")

    with pytest.raises(ScheduleValidationError, match="integrity fingerprint"):
        m_service.approve_proposal(m_prop.proposal_id, actor="chairperson_cs")
    with pytest.raises(ScheduleValidationError, match="integrity fingerprint"):
        m_repo.commit_proposal(m_prop.proposal_id, actor="chairperson_cs")
    assert len(m_repo.list_history()) == 1

    # (d) Direct repository commit succeeds on an untouched, validly fingerprinted REPAIR proposal.
    d_repo, d_service = _make_service(tmp_path / "direct_ok")
    d_prop = d_service.propose_repair(req_lab)
    d_committed = d_repo.commit_proposal(d_prop.proposal_id, actor="direct_admin")
    assert d_committed.revision_number == 2
    assert d_repo.list_history()[-1].operation == OperationType.REPAIR
    assert d_repo.list_history()[-1].moved_activity_ids == ["act_bscs6a_cn_lab"]
