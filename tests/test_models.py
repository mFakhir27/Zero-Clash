"""Unit tests for Phase 3 Pydantic domain models, requests, and exceptions."""

from pydantic import ValidationError
import pytest

from zeroclash.domain import (
    Activity,
    AddActivityRequest,
    Assignment,
    ChangeHistoryEntry,
    DayOfWeek,
    EntityNotFoundError,
    EntityUnavailability,
    Group,
    OperationType,
    Person,
    ProposalStatus,
    RepairScheduleRequest,
    Resource,
    ResourceType,
    ScheduleDiffItem,
    ScheduleProposal,
    ScheduleState,
    ScheduleValidationError,
    StaleProposalError,
    TimeWindow,
    UpdateActivityRequest,
)


def _sample_window(
    day: DayOfWeek = DayOfWeek.MON,
    start_slot: int = 0,
    end_slot: int = 4,
) -> TimeWindow:
    return TimeWindow(day=day, start_slot=start_slot, end_slot=end_slot)


def test_valid_domain_models_construction() -> None:
    """Verify valid construction across all core domain models."""
    person = Person(
        id="inst_tariq",
        name="Dr. Tariq Mahmood",
        role="regular_faculty",
        availability=[_sample_window(DayOfWeek.MON, 0, 10)],
        preferred_days=[DayOfWeek.MON],
        preferred_windows=[_sample_window(DayOfWeek.MON, 2, 6)],
    )
    group = Group(
        id="grp_bscs_4a",
        name="BSCS-4A",
        size=45,
        availability=[_sample_window(DayOfWeek.MON, 0, 20)],
    )
    resource = Resource(
        id="room_lh_102",
        name="LH-102",
        resource_type=ResourceType.LECTURE_HALL,
        capacity=50,
        operating_hours=[_sample_window(DayOfWeek.MON, 0, 20)],
    )
    activity = Activity(
        id="act_algo",
        title="Design & Analysis of Algorithms",
        person_id=person.id,
        group_id=group.id,
        duration_slots=3,
        required_resource_type=ResourceType.LECTURE_HALL,
        preferred_days=[DayOfWeek.MON],
        preferred_start_slots=[2],
        preferred_resource_ids=[resource.id],
    )
    assignment = Assignment(
        activity_id=activity.id,
        day=DayOfWeek.MON,
        start_slot=2,
        end_slot=5,
        resource_id=resource.id,
    )
    state = ScheduleState(
        revision_number=1,
        people=[person],
        groups=[group],
        resources=[resource],
        activities=[activity],
        assignments=[assignment],
    )
    diff = ScheduleDiffItem(
        activity_id=activity.id,
        title=activity.title,
        change_type="ADDED",
        previous_assignment=None,
        new_assignment=assignment,
        summary="Scheduled on MON slots 2-5 in LH-102.",
    )
    proposal = ScheduleProposal(
        base_revision=1,
        operation=OperationType.ADD,
        summary="Add Algorithms lecture for BSCS-4A.",
        proposed_state=state,
        diffs=[diff],
        moved_activity_ids=[],
        solver_status="OPTIMAL",
    )
    history = ChangeHistoryEntry(
        revision_number=2,
        operation=OperationType.ADD,
        actor="human",
        summary=proposal.summary,
        proposal_id=proposal.proposal_id,
        moved_activity_ids=[],
    )

    assert state.revision_number == 1
    assert proposal.status == ProposalStatus.PENDING
    assert proposal.validation_passed is True
    assert history.revision_number == 2
    assert _sample_window(DayOfWeek.MON, 0, 10).contains_range(2, 5) is True


@pytest.mark.parametrize(
    ("start_slot", "end_slot"),
    [
        (-1, 2),
        (0, 0),
        (5, 5),
        (8, 6),
        (0, 21),
        (20, 21),
    ],
)
def test_invalid_time_windows_and_assignments_rejected(
    start_slot: int,
    end_slot: int,
) -> None:
    """Verify invalid slot boundaries raise ValidationError for TimeWindow and Assignment."""
    with pytest.raises(ValidationError):
        TimeWindow(day=DayOfWeek.MON, start_slot=start_slot, end_slot=end_slot)

    with pytest.raises(ValidationError):
        Assignment(
            activity_id="act_1",
            day=DayOfWeek.TUE,
            start_slot=start_slot,
            end_slot=end_slot,
            resource_id="room_1",
        )


def test_invalid_duration_capacity_group_size_and_preferred_slots() -> None:
    """Verify positive duration, positive capacity/size, and slot range validation."""
    with pytest.raises(ValidationError):
        Group(id="grp_1", name="BSCS-2A", size=0)

    with pytest.raises(ValidationError):
        Resource(
            id="room_1",
            name="LH-101",
            resource_type=ResourceType.LECTURE_HALL,
            capacity=0,
        )

    with pytest.raises(ValidationError):
        Activity(
            id="act_1",
            title="Operating Systems",
            person_id="p_1",
            group_id="g_1",
            duration_slots=0,
            required_resource_type=ResourceType.LECTURE_HALL,
        )

    with pytest.raises(ValidationError):
        Activity(
            id="act_1",
            title="Operating Systems",
            person_id="p_1",
            group_id="g_1",
            duration_slots=21,
            required_resource_type=ResourceType.LECTURE_HALL,
        )

    with pytest.raises(ValidationError):
        Activity(
            id="act_1",
            title="Operating Systems",
            person_id="p_1",
            group_id="g_1",
            duration_slots=2,
            required_resource_type=ResourceType.LECTURE_HALL,
            preferred_start_slots=[20],
        )


def test_schedule_state_rejects_duplicate_ids() -> None:
    """Verify ScheduleState rejects duplicate entity or assignment identifiers."""
    p = Person(id="p1", name="Faculty 1")
    with pytest.raises(ValidationError, match="Duplicate person id"):
        ScheduleState(people=[p, p])

    a1 = Assignment(
        activity_id="act_1",
        day=DayOfWeek.MON,
        start_slot=0,
        end_slot=2,
        resource_id="r1",
    )
    a2 = Assignment(
        activity_id="act_1",
        day=DayOfWeek.TUE,
        start_slot=0,
        end_slot=2,
        resource_id="r1",
    )
    with pytest.raises(ValidationError, match="Duplicate assignment"):
        ScheduleState(assignments=[a1, a2])


def test_structured_request_models_validation() -> None:
    """Verify Add, Update, and Repair request schemas and permission defaults."""
    add_req = AddActivityRequest(
        title="Computer Networks Lab",
        person_id="inst_1",
        group_id="grp_bscs_4a",
        duration_slots=4,
        required_resource_type=ResourceType.COMPUTER_LAB,
        preferred_days=[DayOfWeek.WED],
        preferred_start_slots=[0, 4],
    )
    assert add_req.duration_slots == 4

    with pytest.raises(ValidationError):
        AddActivityRequest(
            title="Invalid Slot",
            person_id="inst_1",
            group_id="grp_bscs_4a",
            duration_slots=2,
            required_resource_type=ResourceType.LECTURE_HALL,
            preferred_start_slots=[25],
        )

    update_req = UpdateActivityRequest(activity_id="act_1", duration_slots=3)
    assert update_req.allow_move_others is False

    with pytest.raises(ValidationError):
        RepairScheduleRequest(reason="Empty disruption")

    repair_req = RepairScheduleRequest(
        reason="Visiting faculty unavailable on Tuesday morning",
        unavailable_people=[
            EntityUnavailability(
                entity_id="inst_2",
                windows=[TimeWindow(day=DayOfWeek.TUE, start_slot=0, end_slot=8)],
            )
        ],
    )
    assert repair_req.allow_move_others is False


def test_required_days_and_start_slots_fields_validation_and_dedupe() -> None:
    """Verify required_days/required_start_slots hard-constraint fields on Add/Update requests."""
    add_req = AddActivityRequest(
        title="Thesis Defense",
        person_id="inst_1",
        group_id="grp_bscs_4a",
        duration_slots=2,
        required_resource_type=ResourceType.SEMINAR_ROOM,
        required_days=[DayOfWeek.TUE, DayOfWeek.TUE, DayOfWeek.WED],
        required_start_slots=[4, 4, 8],
    )
    assert add_req.required_days == [DayOfWeek.TUE, DayOfWeek.WED]
    assert add_req.required_start_slots == [4, 8]

    # Defaults are empty, not None, matching the preferred_* fields' ADD semantics.
    default_add = AddActivityRequest(
        title="Default Req",
        person_id="inst_1",
        group_id="grp_bscs_4a",
        duration_slots=2,
        required_resource_type=ResourceType.SEMINAR_ROOM,
    )
    assert default_add.required_days == []
    assert default_add.required_start_slots == []

    with pytest.raises(ValidationError):
        AddActivityRequest(
            title="Invalid Required Slot",
            person_id="inst_1",
            group_id="grp_bscs_4a",
            duration_slots=2,
            required_resource_type=ResourceType.SEMINAR_ROOM,
            required_start_slots=[20],
        )

    # UPDATE: omitted required_* fields default to None (no change requested).
    update_req = UpdateActivityRequest(activity_id="act_1", duration_slots=3)
    assert update_req.required_days is None
    assert update_req.required_start_slots is None

    # UPDATE: a request specifying ONLY required_days/required_start_slots is itself a valid
    # update (these are transient hard solve-time constraints, not optional extras layered on
    # top of some other field) -- it must not be rejected by the "at least one field" guard.
    required_only = UpdateActivityRequest(activity_id="act_1", required_days=[DayOfWeek.TUE])
    assert required_only.required_days == [DayOfWeek.TUE]
    assert required_only.preferred_days is None

    deduped_update = UpdateActivityRequest(
        activity_id="act_1",
        required_days=[DayOfWeek.MON, DayOfWeek.MON],
        required_start_slots=[2, 2, 6],
    )
    assert deduped_update.required_days == [DayOfWeek.MON]
    assert deduped_update.required_start_slots == [2, 6]

    with pytest.raises(ValidationError):
        UpdateActivityRequest(activity_id="act_1", required_start_slots=[20])


def test_domain_exceptions_messages() -> None:
    """Verify custom domain exception attributes and readable messages."""
    stale = StaleProposalError("prop_123", expected_revision=1, actual_revision=2)
    assert stale.expected_revision == 1
    assert stale.actual_revision == 2
    assert "stale" in str(stale).lower()

    missing = EntityNotFoundError("activity", "act_999")
    assert "act_999" in str(missing)

    invalid = ScheduleValidationError(["Room capacity exceeded"])
    assert invalid.errors == ["Room capacity exceeded"]
    assert "Room capacity exceeded" in str(invalid)


def test_multiple_resource_bundle_and_duplicate_rejection() -> None:
    """Verify portable equipment ResourceTypes, 1-to-1 bundle fields, and duplicate rejection."""
    proj = Resource(
        id="eq_proj_01",
        name="PROJ-01",
        resource_type=ResourceType.PROJECTOR,
        capacity=1,
    )
    mic = Resource(
        id="eq_mic_01",
        name="MIC-01",
        resource_type=ResourceType.MICROPHONE,
        capacity=1,
    )
    assert proj.resource_type == ResourceType.PROJECTOR
    assert mic.resource_type == ResourceType.MICROPHONE
    assert ResourceType.PORTABLE_SPEAKER.value == "portable_speaker"
    assert ResourceType.COMPUTER_CART.value == "computer_cart"

    act = Activity(
        id="act_multi",
        title="Software Engineering Seminar",
        person_id="inst_1",
        group_id="grp_1",
        duration_slots=2,
        required_resource_type=ResourceType.LECTURE_HALL,
        additional_resource_types=[ResourceType.PROJECTOR, ResourceType.MICROPHONE],
        preferred_additional_resource_ids=["eq_proj_01", "eq_mic_01"],
    )
    assert len(act.additional_resource_types) == 2

    valid_assign = Assignment(
        activity_id="act_multi",
        day=DayOfWeek.MON,
        start_slot=2,
        end_slot=4,
        resource_id="room_lh_101",
        additional_resource_ids=["eq_proj_01", "eq_mic_01"],
    )
    assert valid_assign.all_resource_ids() == ["room_lh_101", "eq_proj_01", "eq_mic_01"]

    with pytest.raises(ValidationError, match="Duplicate resource assignment"):
        Assignment(
            activity_id="act_multi",
            day=DayOfWeek.MON,
            start_slot=2,
            end_slot=4,
            resource_id="room_lh_101",
            additional_resource_ids=["room_lh_101"],
        )

    with pytest.raises(ValidationError, match="Duplicate resource assignment"):
        Assignment(
            activity_id="act_multi",
            day=DayOfWeek.MON,
            start_slot=2,
            end_slot=4,
            resource_id="room_lh_101",
            additional_resource_ids=["eq_proj_01", "eq_proj_01"],
        )
