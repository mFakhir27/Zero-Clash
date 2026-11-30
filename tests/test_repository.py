"""Unit tests for Phase 3 LocalJsonRepository persistence and revision control."""

from pathlib import Path

import pytest

from zeroclash.domain import (
    Activity,
    Assignment,
    DayOfWeek,
    EntityNotFoundError,
    Group,
    OperationType,
    Person,
    ProposalStatus,
    Resource,
    ResourceType,
    ScheduleDiffItem,
    ScheduleProposal,
    ScheduleState,
    ScheduleValidationError,
    StaleProposalError,
    TimeWindow,
    compute_schedule_state_fingerprint,
)
from zeroclash.repository import LocalJsonRepository


def _build_seed_state() -> ScheduleState:
    """Create a small deterministic ScheduleState for repository tests."""
    full_mon = TimeWindow(day=DayOfWeek.MON, start_slot=0, end_slot=10)
    person = Person(id="inst_1", name="Dr. Ayesha Siddiqui", availability=[full_mon])
    group = Group(id="grp_1", name="BSCS-2A", size=50, availability=[full_mon])
    room = Resource(
        id="room_1",
        name="LH-101",
        resource_type=ResourceType.LECTURE_HALL,
        capacity=80,
        operating_hours=[full_mon],
    )
    activity = Activity(
        id="act_1",
        title="Programming Fundamentals",
        person_id=person.id,
        group_id=group.id,
        duration_slots=3,
        required_resource_type=ResourceType.LECTURE_HALL,
    )
    assignment = Assignment(
        activity_id=activity.id,
        day=DayOfWeek.MON,
        start_slot=0,
        end_slot=3,
        resource_id=room.id,
    )
    return ScheduleState(
        revision_number=1,
        people=[person],
        groups=[group],
        resources=[room],
        activities=[activity],
        assignments=[assignment],
    )


def _build_add_proposal(
    base_state: ScheduleState,
    *,
    proposal_id: str,
    new_activity_id: str,
    start_slot: int,
    validation_passed: bool = True,
    validation_errors: list[str] | None = None,
) -> ScheduleProposal:
    """Create a ScheduleProposal adding one activity onto base_state."""
    next_state = base_state.model_copy(deep=True)
    new_activity = Activity(
        id=new_activity_id,
        title=f"Course {new_activity_id}",
        person_id="inst_1",
        group_id="grp_1",
        duration_slots=2,
        required_resource_type=ResourceType.LECTURE_HALL,
    )
    new_assignment = Assignment(
        activity_id=new_activity_id,
        day=DayOfWeek.MON,
        start_slot=start_slot,
        end_slot=start_slot + 2,
        resource_id="room_1",
    )
    next_state.activities.append(new_activity)
    next_state.assignments.append(new_assignment)

    return ScheduleProposal(
        proposal_id=proposal_id,
        base_revision=base_state.revision_number,
        operation=OperationType.ADD,
        summary=f"Add {new_activity_id}",
        proposed_state=next_state,
        diffs=[
            ScheduleDiffItem(
                activity_id=new_activity_id,
                title=new_activity.title,
                change_type="ADDED",
                new_assignment=new_assignment,
                summary=f"Placed on MON slots {start_slot}-{start_slot + 2}",
            )
        ],
        moved_activity_ids=[],
        solver_status="OPTIMAL",
        validation_passed=validation_passed,
        validation_errors=validation_errors or [],
        validated_state_hash=compute_schedule_state_fingerprint(next_state),
    )


def test_initialize_save_and_reload_json(tmp_path: Path) -> None:
    """Verify repository initialization, JSON persistence, and reload parity."""
    store_path = tmp_path / "nested" / "schedule_store.json"
    repo = LocalJsonRepository(store_path)

    with pytest.raises(EntityNotFoundError):
        repo.get_active_schedule()

    seed = _build_seed_state()
    initialized = repo.initialize_if_empty(seed)
    assert initialized.revision_number == 1
    assert len(initialized.activities) == 1
    assert store_path.exists()

    # Re-initializing an existing store must not overwrite committed state.
    modified_seed = seed.model_copy(deep=True)
    modified_seed.activities[0].title = "Should Not Overwrite"
    existing = repo.initialize_if_empty(modified_seed)
    assert existing.activities[0].title == "Programming Fundamentals"

    # Reload from disk using a fresh repository instance.
    reloaded_repo = LocalJsonRepository(store_path)
    reloaded = reloaded_repo.get_active_schedule()
    assert reloaded.revision_number == 1
    assert reloaded.activities[0].id == "act_1"

    history = reloaded_repo.list_history()
    assert len(history) == 1
    assert history[0].operation == "SEED"
    assert history[0].revision_number == 1


def test_proposal_lifecycle_commit_and_revision_increment(tmp_path: Path) -> None:
    """Verify saving, rejecting, committing, revision incrementing, and history logging."""
    store_path = tmp_path / "schedule_store.json"
    repo = LocalJsonRepository(store_path)
    seed = repo.initialize_if_empty(_build_seed_state())

    rejected_prop = _build_add_proposal(seed, proposal_id="prop_rej", new_activity_id="act_2", start_slot=3)
    repo.save_proposal(rejected_prop)
    rejected = repo.reject_proposal("prop_rej")
    assert rejected.status == ProposalStatus.REJECTED
    assert repo.get_active_schedule().revision_number == 1

    # Cannot commit an already-rejected proposal.
    with pytest.raises(ScheduleValidationError):
        repo.commit_proposal("prop_rej", actor="judge")

    valid_prop = _build_add_proposal(seed, proposal_id="prop_ok", new_activity_id="act_2", start_slot=4)
    repo.save_proposal(valid_prop)
    fetched = repo.get_proposal("prop_ok")
    assert fetched.status == ProposalStatus.PENDING

    rev2 = repo.commit_proposal("prop_ok", actor="admin")
    assert rev2.revision_number == 2
    assert len(rev2.activities) == 2
    assert repo.get_proposal("prop_ok").status == ProposalStatus.APPROVED

    # Commit a second sequential proposal against revision 2 -> revision 3.
    prop3 = _build_add_proposal(rev2, proposal_id="prop_3", new_activity_id="act_3", start_slot=6)
    repo.save_proposal(prop3)
    rev3 = repo.commit_proposal("prop_3", actor="admin")
    assert rev3.revision_number == 3
    assert len(rev3.activities) == 3

    history = repo.list_history()
    assert [entry.revision_number for entry in history] == [1, 2, 3]
    assert history[1].proposal_id == "prop_ok"
    assert history[2].proposal_id == "prop_3"


def test_stale_proposal_rejection_and_unvalidated_guard(tmp_path: Path) -> None:
    """Verify stale proposals and unvalidated proposals are rejected safely."""
    store_path = tmp_path / "schedule_store.json"
    repo = LocalJsonRepository(store_path)
    seed = repo.initialize_if_empty(_build_seed_state())

    prop_a = _build_add_proposal(seed, proposal_id="prop_a", new_activity_id="act_2", start_slot=4)
    prop_b = _build_add_proposal(seed, proposal_id="prop_b", new_activity_id="act_3", start_slot=6)
    repo.save_proposal(prop_a)
    repo.save_proposal(prop_b)

    # Committing prop_a advances revision to 2 and renders prop_b stale.
    rev2 = repo.commit_proposal("prop_a", actor="human")
    assert rev2.revision_number == 2
    assert repo.get_proposal("prop_b").status == ProposalStatus.STALE

    with pytest.raises(StaleProposalError) as exc_info:
        repo.commit_proposal("prop_b", actor="human")
    assert exc_info.value.expected_revision == 1
    assert exc_info.value.actual_revision == 2

    # Even a newly saved proposal targeting an old base_revision is rejected as stale.
    late_stale_prop = _build_add_proposal(
        seed,
        proposal_id="prop_late_stale",
        new_activity_id="act_4",
        start_slot=8,
    )
    repo.save_proposal(late_stale_prop)
    with pytest.raises(StaleProposalError):
        repo.commit_proposal("prop_late_stale", actor="human")
    assert repo.get_proposal("prop_late_stale").status == ProposalStatus.STALE

    # An unvalidated proposal cannot be committed.
    invalid_prop = _build_add_proposal(
        rev2,
        proposal_id="prop_invalid",
        new_activity_id="act_5",
        start_slot=8,
        validation_passed=False,
        validation_errors=["Jumma prayer break violated"],
    )
    repo.save_proposal(invalid_prop)
    with pytest.raises(ScheduleValidationError, match="Jumma prayer break violated"):
        repo.commit_proposal("prop_invalid", actor="human")

    # A legacy ADD proposal without validated_state_hash cannot be committed.
    history_before = repo.list_history()
    legacy_unhashed = _build_add_proposal(
        rev2,
        proposal_id="prop_legacy_no_hash",
        new_activity_id="act_6",
        start_slot=8,
    ).model_copy(update={"validated_state_hash": None})
    repo.save_proposal(legacy_unhashed)
    assert repo.get_proposal("prop_legacy_no_hash").validated_state_hash is None
    with pytest.raises(ScheduleValidationError, match="integrity fingerprint"):
        repo.commit_proposal("prop_legacy_no_hash", actor="human")
    assert repo.get_active_schedule().revision_number == 2
    assert repo.list_history() == history_before


def test_reset_to_seed_restores_revision_and_invalidates_pending(tmp_path: Path) -> None:
    """Verify reset_to_seed restores revision 1, logs RESET, and marks pending proposals stale."""
    store_path = tmp_path / "schedule_store.json"
    repo = LocalJsonRepository(store_path)
    seed = _build_seed_state()
    rev1 = repo.initialize_if_empty(seed)

    prop_commit = _build_add_proposal(rev1, proposal_id="prop_1", new_activity_id="act_2", start_slot=4)
    repo.save_proposal(prop_commit)
    rev2 = repo.commit_proposal("prop_1", actor="admin")
    assert rev2.revision_number == 2

    pending_prop = _build_add_proposal(rev2, proposal_id="prop_pending", new_activity_id="act_3", start_slot=6)
    repo.save_proposal(pending_prop)

    reset_state = repo.reset_to_seed(seed, actor="judge")
    assert reset_state.revision_number == 1
    assert len(reset_state.activities) == 1
    assert repo.get_proposal("prop_pending").status == ProposalStatus.STALE

    with pytest.raises(StaleProposalError):
        repo.commit_proposal("prop_pending", actor="judge")

    # The change history is append-only: a reset records what it did and must NOT
    # destroy the audit trail of the revisions that preceded it.
    history = repo.list_history()
    assert [entry.operation for entry in history] == ["SEED", OperationType.ADD, "RESET"]
    assert history[0].revision_number == 1
    assert history[1].revision_number == 2
    assert history[1].proposal_id == "prop_1"

    reset_entry = history[-1]
    assert reset_entry.revision_number == 1
    assert reset_entry.operation == "RESET"
    assert reset_entry.actor == "judge"
