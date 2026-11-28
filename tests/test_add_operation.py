"""Comprehensive tests for Phase 5 ADD operation, diff engine, and SchedulerService."""

from pathlib import Path

from pydantic import ValidationError
import pytest

from zeroclash.data import build_cs_department_seed
from zeroclash.domain import (
    Activity,
    AddActivityRequest,
    Assignment,
    DayOfWeek,
    EntityNotFoundError,
    JUMMA_BREAK_DAY,
    JUMMA_BREAK_SLOTS,
    OperationType,
    Person,
    ProposalStatus,
    ResourceType,
    ScheduleProposal,
    ScheduleValidationError,
    StaleProposalError,
    TimeWindow,
    compute_schedule_state_fingerprint,
)
from zeroclash.repository import LocalJsonRepository
from zeroclash.services import SchedulerService, compute_schedule_diff
from zeroclash.solver import SolverOutcomeStatus, SolverResult, describe_solver_status


def _make_service(tmp_path: Path, *, seed=None) -> tuple[LocalJsonRepository, SchedulerService]:
    repo = LocalJsonRepository(tmp_path / "schedule_store.json")
    repo.initialize_if_empty(seed or build_cs_department_seed())
    return repo, SchedulerService(repository=repo)


def test_add_valid_activity_preserves_existing_and_assigns_room_and_projector(
    tmp_path: Path,
) -> None:
    """Scenarios 1-5, 16, 20: Valid ADD with projector, preferences, pending state, and 0 moves."""
    repo, service = _make_service(tmp_path)
    baseline = repo.get_active_schedule()

    request = AddActivityRequest(
        title="Machine Learning",
        person_id="inst_tariq",
        group_id="grp_bscs_6a",
        duration_slots=3,
        required_resource_type=ResourceType.LECTURE_HALL,
        additional_resource_types=[ResourceType.PROJECTOR],
        preferred_days=[DayOfWeek.WED],
        preferred_start_slots=[13],
        preferred_resource_ids=["room_lh_102"],
        preferred_additional_resource_ids=["eq_proj_01"],
    )

    proposal = service.propose_add(request)

    assert proposal.status == ProposalStatus.PENDING
    assert proposal.operation == OperationType.ADD
    assert proposal.base_revision == 1
    assert proposal.validation_passed is True
    assert proposal.validation_errors == []
    assert proposal.solver_status == SolverOutcomeStatus.OPTIMAL.value
    assert proposal.moved_activity_ids == []
    assert proposal.moved_existing_count == 0

    # Active schedule remains untouched until human approval (Scenario 16).
    still_active = repo.get_active_schedule()
    assert still_active.revision_number == 1
    assert len(still_active.activities) == 10
    assert repo.get_proposal(proposal.proposal_id).status == ProposalStatus.PENDING

    # Verify all existing assignments remain identical (Scenario 2).
    base_assigns = {a.activity_id: a for a in baseline.assignments}
    cand_assigns = {a.activity_id: a for a in proposal.proposed_state.assignments}
    for act_id, prev in base_assigns.items():
        assert cand_assigns[act_id].placement_signature() == prev.placement_signature()

    # Verify new activity placement, room, projector, and preferences (Scenarios 3, 4, 5).
    added_items = [d for d in proposal.diffs if d.change_type == "ADDED"]
    unchanged_items = [d for d in proposal.diffs if d.change_type == "UNCHANGED"]
    assert len(added_items) == 1
    assert len(unchanged_items) == 10

    added = added_items[0]
    assert added.new_assignment is not None
    assert added.new_assignment.day == DayOfWeek.WED
    assert added.new_assignment.start_slot == 13
    assert added.new_assignment.end_slot == 16
    assert added.new_assignment.resource_id == "room_lh_102"
    assert added.new_assignment.additional_resource_ids == ["eq_proj_01"]

    # Verify structured diff metadata comes from real models (Scenario 20).
    assert added.person_name == "Dr. Tariq Mahmood"
    assert added.group_name == "BSCS-6A"
    assert added.day_time == "WED 14:30-16:00"
    assert added.primary_resource_name == "LH-102"
    assert added.additional_resource_names == ["PROJ-01"]


def test_add_rejects_unknown_entities_and_duplicate_activity_id(tmp_path: Path) -> None:
    """Scenarios 6, 7, 8: Reject unknown person, unknown group, invalid resource type, duplicate ID."""
    _, service = _make_service(tmp_path)

    with pytest.raises(EntityNotFoundError, match="inst_missing"):
        service.propose_add(
            AddActivityRequest(
                title="Compiler Construction",
                person_id="inst_missing",
                group_id="grp_bscs_6a",
                duration_slots=3,
                required_resource_type=ResourceType.LECTURE_HALL,
            )
        )

    with pytest.raises(EntityNotFoundError, match="grp_missing"):
        service.propose_add(
            AddActivityRequest(
                title="Compiler Construction",
                person_id="inst_tariq",
                group_id="grp_missing",
                duration_slots=3,
                required_resource_type=ResourceType.LECTURE_HALL,
            )
        )

    with pytest.raises(EntityNotFoundError, match="room_missing"):
        service.propose_add(
            AddActivityRequest(
                title="Compiler Construction",
                person_id="inst_tariq",
                group_id="grp_bscs_6a",
                duration_slots=3,
                required_resource_type=ResourceType.LECTURE_HALL,
                preferred_resource_ids=["room_missing"],
            )
        )

    with pytest.raises(ValidationError):
        AddActivityRequest(
            title="Invalid Room Type",
            person_id="inst_tariq",
            group_id="grp_bscs_6a",
            duration_slots=3,
            required_resource_type="auditorium",  # type: ignore[arg-type]
        )

    with pytest.raises(ScheduleValidationError, match="already exists"):
        service.propose_add(
            AddActivityRequest(
                activity_id="act_bscs2a_pf",
                title="Duplicate ID Course",
                person_id="inst_tariq",
                group_id="grp_bscs_6a",
                duration_slots=2,
                required_resource_type=ResourceType.LECTURE_HALL,
            )
        )


def test_add_rejects_missing_resource_type_and_insufficient_capacity(tmp_path: Path) -> None:
    """Scenarios 8, 9, 13: Reject resource type unavailable in dept and undersized labs honestly."""
    repo, service = _make_service(tmp_path)

    # No computer_cart exists in the CS seed dataset -> INFEASIBLE.
    no_cart = service.propose_add(
        AddActivityRequest(
            title="Mobile Dev Cart Session",
            person_id="inst_tariq",
            group_id="grp_bscs_6a",
            duration_slots=2,
            required_resource_type=ResourceType.COMPUTER_CART,
        )
    )
    assert no_cart.solver_status == SolverOutcomeStatus.INFEASIBLE.value
    assert no_cart.validation_passed is False
    assert no_cart.status == ProposalStatus.REJECTED

    # BSCS-2A has 65 students; largest computer_lab (LAB-B) has capacity 50 -> INFEASIBLE.
    undersized = service.propose_add(
        AddActivityRequest(
            title="Large Section Lab",
            person_id="inst_tariq",
            group_id="grp_bscs_2a",
            duration_slots=2,
            required_resource_type=ResourceType.COMPUTER_LAB,
        )
    )
    assert undersized.solver_status == SolverOutcomeStatus.INFEASIBLE.value
    assert undersized.validation_passed is False
    assert undersized.status == ProposalStatus.REJECTED
    assert repo.get_active_schedule().revision_number == 1


def test_add_rejects_unavailable_instructor_and_unfit_duration(tmp_path: Path) -> None:
    """Scenarios 10, 11: Reject instructor with zero availability and durations exceeding day span."""
    seed = build_cs_department_seed()
    seed.people.append(
        Person(
            id="inst_leave",
            name="Dr. Sabbatical",
            role="regular_faculty",
            availability=[],
        )
    )
    _, service = _make_service(tmp_path, seed=seed)

    no_avail = service.propose_add(
        AddActivityRequest(
            title="Cloud Computing",
            person_id="inst_leave",
            group_id="grp_bscs_6a",
            duration_slots=3,
            required_resource_type=ResourceType.LECTURE_HALL,
        )
    )
    assert no_avail.solver_status == SolverOutcomeStatus.INFEASIBLE.value
    assert no_avail.validation_passed is False
    assert no_avail.status == ProposalStatus.REJECTED

    # Dr. Tariq works slots 0..18 (max 18 continuous slots Mon-Thu) -> 19-slot class cannot fit.
    too_long = service.propose_add(
        AddActivityRequest(
            title="Marathon Bootcamp",
            person_id="inst_tariq",
            group_id="grp_bscs_6a",
            duration_slots=19,
            required_resource_type=ResourceType.LECTURE_HALL,
        )
    )
    assert too_long.solver_status == SolverOutcomeStatus.INFEASIBLE.value
    assert too_long.validation_passed is False
    assert too_long.status == ProposalStatus.REJECTED


def test_add_enforces_friday_jummah_break(tmp_path: Path) -> None:
    """Scenario 12: Reject Jummah-only instructor and avoid Friday Jummah even when preferred."""
    seed = build_cs_department_seed()
    seed.people.append(
        Person(
            id="inst_jummah_only",
            name="Dr. Friday Noon",
            role="visiting_faculty",
            availability=[TimeWindow(day=DayOfWeek.FRI, start_slot=10, end_slot=13)],
        )
    )
    _, service = _make_service(tmp_path, seed=seed)

    blocked = service.propose_add(
        AddActivityRequest(
            title="Jummah Conflict Course",
            person_id="inst_jummah_only",
            group_id="grp_bscs_6a",
            duration_slots=3,
            required_resource_type=ResourceType.LECTURE_HALL,
        )
    )
    assert blocked.solver_status == SolverOutcomeStatus.INFEASIBLE.value
    assert blocked.validation_passed is False
    assert blocked.status == ProposalStatus.REJECTED

    # Request preferring Friday slot 10 (Jummah) when other Friday slots are free -> placed outside Jummah.
    rerouted = service.propose_add(
        AddActivityRequest(
            title="Parallel & Distributed Computing",
            person_id="inst_tariq",
            group_id="grp_bscs_6a",
            duration_slots=3,
            required_resource_type=ResourceType.LECTURE_HALL,
            preferred_days=[DayOfWeek.FRI],
            preferred_start_slots=[10],
        )
    )
    assert rerouted.status == ProposalStatus.PENDING
    added = next(d for d in rerouted.diffs if d.change_type == "ADDED")
    assert added.new_assignment is not None
    if added.new_assignment.day == JUMMA_BREAK_DAY:
        occupied = set(range(added.new_assignment.start_slot, added.new_assignment.end_slot))
        assert occupied.isdisjoint(JUMMA_BREAK_SLOTS)


def test_add_handles_unknown_solver_status_honestly(tmp_path: Path) -> None:
    """Scenario 14: Handle UNKNOWN solver outcome without misreporting INFEASIBLE."""
    repo = LocalJsonRepository(tmp_path / "schedule_store.json")
    repo.initialize_if_empty(build_cs_department_seed())

    def _unknown_solver(*args: object, **kwargs: object) -> SolverResult:
        return SolverResult(
            status=SolverOutcomeStatus.UNKNOWN,
            assignments=[],
            solve_time_ms=5000.0,
            message=describe_solver_status(SolverOutcomeStatus.UNKNOWN),
        )

    service = SchedulerService(repository=repo, solver_fn=_unknown_solver)
    proposal = service.propose_add(
        AddActivityRequest(
            title="Quantum Computing",
            person_id="inst_tariq",
            group_id="grp_bscs_6a",
            duration_slots=3,
            required_resource_type=ResourceType.LECTURE_HALL,
        )
    )

    assert proposal.solver_status == SolverOutcomeStatus.UNKNOWN.value
    assert proposal.validation_passed is False
    assert proposal.status == ProposalStatus.REJECTED
    assert "not proven" in proposal.summary.lower()
    assert repo.get_active_schedule().revision_number == 1


def test_invalid_candidate_cannot_be_committed(tmp_path: Path) -> None:
    """Scenario 15: Deterministic validator blocks invalid solver output and approve blocks tampered proposals."""
    repo = LocalJsonRepository(tmp_path / "schedule_store.json")
    seed = repo.initialize_if_empty(build_cs_department_seed())

    def _bad_solver(working_state, *args: object, **kwargs: object) -> SolverResult:
        # Deliberately double-book Dr. Tariq on MON slots 2..5 and move nothing else.
        bad_assignments = list(seed.assignments)
        new_act = working_state.activities[-1]
        bad_assignments.append(
            Assignment(
                activity_id=new_act.id,
                day=DayOfWeek.MON,
                start_slot=2,
                end_slot=5,
                resource_id="room_lh_102",
            )
        )
        return SolverResult(
            status=SolverOutcomeStatus.OPTIMAL,
            assignments=bad_assignments,
            solve_time_ms=1.0,
            message="Simulated buggy solver output.",
        )

    bad_service = SchedulerService(repository=repo, solver_fn=_bad_solver)
    rejected_proposal = bad_service.propose_add(
        AddActivityRequest(
            title="Bad Overlap Course",
            person_id="inst_tariq",
            group_id="grp_bscs_6a",
            duration_slots=3,
            required_resource_type=ResourceType.LECTURE_HALL,
        )
    )
    assert rejected_proposal.validation_passed is False
    assert rejected_proposal.status == ProposalStatus.REJECTED
    assert any("Instructor overlap" in err for err in rejected_proposal.validation_errors)

    # Even if an unvalidated or non-feasible PENDING proposal exists in storage, approve_proposal refuses it.
    tampered = ScheduleProposal(
        proposal_id="prop_tampered_unknown",
        base_revision=1,
        operation=OperationType.ADD,
        summary="Tampered proposal",
        proposed_state=seed.model_copy(deep=True),
        solver_status=SolverOutcomeStatus.UNKNOWN.value,
        validation_passed=True,
        status=ProposalStatus.PENDING,
    )
    repo.save_proposal(tampered)
    with pytest.raises(ScheduleValidationError, match="non-feasible solver status"):
        bad_service.approve_proposal("prop_tampered_unknown", actor="human")

    tampered_failed = ScheduleProposal(
        proposal_id="prop_tampered_invalid",
        base_revision=1,
        operation=OperationType.ADD,
        summary="Invalid proposal",
        proposed_state=seed.model_copy(deep=True),
        solver_status=SolverOutcomeStatus.OPTIMAL.value,
        validation_passed=False,
        validation_errors=["Validation failed"],
        status=ProposalStatus.PENDING,
    )
    repo.save_proposal(tampered_failed)
    with pytest.raises(ScheduleValidationError, match="Validation failed"):
        bad_service.approve_proposal("prop_tampered_invalid", actor="human")


def test_approve_reject_and_stale_proposal_workflows(tmp_path: Path) -> None:
    """Scenarios 17, 18, 19: Approval increments 1->2, rejection preserves rev 1, stale raises error."""
    repo, service = _make_service(tmp_path)

    req_reject = AddActivityRequest(
        title="Software Quality Engineering",
        person_id="inst_tariq",
        group_id="grp_bscs_6a",
        duration_slots=3,
        required_resource_type=ResourceType.LECTURE_HALL,
    )
    prop_to_reject = service.propose_add(req_reject)
    rejected = service.reject_proposal(prop_to_reject.proposal_id)
    assert rejected.status == ProposalStatus.REJECTED
    assert repo.get_active_schedule().revision_number == 1
    assert len(repo.get_active_schedule().activities) == 10

    with pytest.raises(ScheduleValidationError):
        service.approve_proposal(prop_to_reject.proposal_id)

    # Generate two concurrent proposals at revision 1.
    prop_1 = service.propose_add(
        AddActivityRequest(
            title="Human Computer Interaction",
            person_id="inst_ayesha",
            group_id="grp_bscs_6a",
            duration_slots=3,
            required_resource_type=ResourceType.LECTURE_HALL,
        )
    )
    prop_2 = service.propose_add(
        AddActivityRequest(
            title="Theory of Automata",
            person_id="inst_kamran",
            group_id="grp_bscs_4a",
            duration_slots=3,
            required_resource_type=ResourceType.LECTURE_HALL,
        )
    )

    committed = service.approve_proposal(prop_1.proposal_id, actor="chairperson_cs")
    assert committed.revision_number == 2
    assert len(committed.activities) == 11
    assert repo.get_proposal(prop_1.proposal_id).status == ProposalStatus.APPROVED

    history = repo.list_history()
    assert len(history) == 2
    assert history[-1].revision_number == 2
    assert history[-1].actor == "chairperson_cs"
    assert history[-1].operation == OperationType.ADD
    assert history[-1].moved_activity_ids == []

    # Approving prop_2 (built on revision 1) must fail with StaleProposalError.
    with pytest.raises(StaleProposalError) as exc_info:
        service.approve_proposal(prop_2.proposal_id, actor="chairperson_cs")
    assert exc_info.value.expected_revision == 1
    assert exc_info.value.actual_revision == 2
    assert repo.get_active_schedule().revision_number == 2


def test_diff_engine_supports_all_change_types() -> None:
    """Verify compute_schedule_diff classifies ADDED, MODIFIED, MOVED, UNCHANGED, and REMOVED."""
    baseline = build_cs_department_seed()
    candidate = baseline.model_copy(deep=True)

    # 1. MODIFIED: change duration/title of act_bscs4a_os
    os_act = next(a for a in candidate.activities if a.id == "act_bscs4a_os")
    os_act.title = "Operating Systems II"

    # 2. MOVED: move act_bscs6a_ai to WED 13..16
    ai_assign = next(a for a in candidate.assignments if a.activity_id == "act_bscs6a_ai")
    ai_assign.day = DayOfWeek.WED
    ai_assign.start_slot = 13
    ai_assign.end_slot = 16

    # 3. REMOVED: remove act_bscs2a_calc
    candidate.activities = [a for a in candidate.activities if a.id != "act_bscs2a_calc"]
    candidate.assignments = [a for a in candidate.assignments if a.activity_id != "act_bscs2a_calc"]

    # 4. ADDED: add new course
    candidate.activities.append(
        Activity(
            id="act_new_nlp",
            title="Natural Language Processing",
            person_id="inst_ayesha",
            group_id="grp_bscs_6a",
            duration_slots=3,
            required_resource_type=ResourceType.LECTURE_HALL,
        )
    )
    candidate.assignments.append(
        Assignment(
            activity_id="act_new_nlp",
            day=DayOfWeek.MON,
            start_slot=13,
            end_slot=16,
            resource_id="room_lh_102",
        )
    )

    report = compute_schedule_diff(baseline, candidate)
    by_id = {item.activity_id: item for item in report.items}

    assert by_id["act_bscs4a_os"].change_type == "MODIFIED"
    assert by_id["act_bscs6a_ai"].change_type == "MOVED"
    assert by_id["act_bscs2a_calc"].change_type == "REMOVED"
    assert by_id["act_new_nlp"].change_type == "ADDED"
    assert by_id["act_bscs2a_pf"].change_type == "UNCHANGED"
    assert report.moved_existing_count == 1


def test_add_proposal_stores_fingerprint_and_rejects_valid_tampered_state(
    tmp_path: Path,
) -> None:
    """Prove ADD proposals store validated_state_hash and reject altered valid candidate states."""
    import json

    store_path = tmp_path / "schedule_store.json"
    repo = LocalJsonRepository(store_path)
    baseline = repo.initialize_if_empty(build_cs_department_seed())
    service = SchedulerService(repository=repo)

    prop = service.propose_add(
        AddActivityRequest(
            activity_id="act_bscs6a_nlp_audit",
            title="Natural Language Processing",
            person_id="inst_tariq",
            group_id="grp_bscs_6a",
            duration_slots=3,
            required_resource_type=ResourceType.LECTURE_HALL,
            preferred_days=[DayOfWeek.MON],
            preferred_start_slots=[13],
            preferred_resource_ids=["room_lh_102"],
        )
    )
    assert prop.status == ProposalStatus.PENDING
    assert prop.validated_state_hash == compute_schedule_state_fingerprint(prop.proposed_state)

    raw = json.loads(store_path.read_text(encoding="utf-8"))
    for act in raw["proposals"][prop.proposal_id]["proposed_state"]["activities"]:
        if act["id"] == "act_bscs6a_nlp_audit":
            act["title"] = "NLP (Tampered Title)"
    store_path.write_text(json.dumps(raw, indent=2), encoding="utf-8")

    with pytest.raises(ScheduleValidationError, match="integrity|diff"):
        service.approve_proposal(prop.proposal_id, actor="human")
    with pytest.raises(ScheduleValidationError, match="integrity"):
        repo.commit_proposal(prop.proposal_id, actor="human")

    after = repo.get_active_schedule()
    assert after.revision_number == 1
    assert after == baseline


def test_legacy_add_proposal_without_fingerprint_is_readable_but_rejected(
    tmp_path: Path,
) -> None:
    """Verify legacy pre-fingerprint ADD proposals load for inspection but fail approval/commit."""
    import json

    store_path = tmp_path / "schedule_store.json"
    repo = LocalJsonRepository(store_path)
    baseline = repo.initialize_if_empty(build_cs_department_seed())
    before_history = repo.list_history()
    service = SchedulerService(repository=repo)

    prop = service.propose_add(
        AddActivityRequest(
            activity_id="act_bscs6a_legacy_add",
            title="Compiler Construction",
            person_id="inst_tariq",
            group_id="grp_bscs_6a",
            duration_slots=3,
            required_resource_type=ResourceType.LECTURE_HALL,
            preferred_days=[DayOfWeek.MON],
            preferred_start_slots=[13],
            preferred_resource_ids=["room_lh_102"],
        )
    )

    raw = json.loads(store_path.read_text(encoding="utf-8"))
    del raw["proposals"][prop.proposal_id]["validated_state_hash"]
    store_path.write_text(json.dumps(raw, indent=2), encoding="utf-8")

    reloaded = repo.get_proposal(prop.proposal_id)
    assert reloaded.status == ProposalStatus.PENDING
    assert reloaded.validated_state_hash is None
    assert any(a.id == "act_bscs6a_legacy_add" for a in reloaded.proposed_state.activities)

    with pytest.raises(
        ScheduleValidationError,
        match=r"integrity fingerprint.*recreated",
    ):
        service.approve_proposal(prop.proposal_id, actor="human")

    with pytest.raises(
        ScheduleValidationError,
        match=r"integrity fingerprint.*recreated",
    ):
        repo.commit_proposal(prop.proposal_id, actor="human")

    assert repo.get_proposal(prop.proposal_id).validated_state_hash is None
    assert repo.get_active_schedule() == baseline
    assert repo.get_active_schedule().revision_number == 1
    assert repo.list_history() == before_history


def test_add_rejects_ambiguous_duplicate_course_for_same_group(tmp_path: Path) -> None:
    """Reproduces the real bug trigger: an ADD request whose title+group exactly match an
    existing activity (e.g. "Database Systems" already scheduled for BSCS-4A) must fail with a
    clarification request instead of silently creating a duplicate course or being guessed into
    an UPDATE of the existing activity by the caller."""
    _, service = _make_service(tmp_path)

    with pytest.raises(ScheduleValidationError, match="already exists"):
        service.propose_add(
            AddActivityRequest(
                title="Database Systems",
                person_id="inst_tariq",
                group_id="grp_bscs_4a",
                duration_slots=3,
                required_resource_type=ResourceType.LECTURE_HALL,
            )
        )

    # Case-insensitive, whitespace-tolerant match against the existing activity's title.
    with pytest.raises(ScheduleValidationError, match="act_bscs4a_db"):
        service.propose_add(
            AddActivityRequest(
                title="  database systems  ",
                person_id="inst_sana",
                group_id="grp_bscs_4a",
                duration_slots=3,
                required_resource_type=ResourceType.LECTURE_HALL,
            )
        )

    # Same title for a DIFFERENT group is not ambiguous and must succeed normally.
    different_group_prop = service.propose_add(
        AddActivityRequest(
            title="Database Systems",
            person_id="inst_tariq",
            group_id="grp_bscs_6a",
            duration_slots=3,
            required_resource_type=ResourceType.LECTURE_HALL,
        )
    )
    assert different_group_prop.status == ProposalStatus.PENDING

    # A distinguishing title for the SAME group is not ambiguous and must succeed normally.
    distinct_title_prop = service.propose_add(
        AddActivityRequest(
            title="Database Systems Lab",
            person_id="inst_sana",
            group_id="grp_bscs_4a",
            duration_slots=2,
            required_resource_type=ResourceType.COMPUTER_LAB,
        )
    )
    assert distinct_title_prop.status == ProposalStatus.PENDING
