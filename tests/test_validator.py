"""Exhaustive tests for Phase 8 independent deterministic validator."""

from datetime import datetime, timezone

from zeroclash.data import build_cs_department_seed
from zeroclash.domain import (
    Activity,
    Assignment,
    DayOfWeek,
    EntityUnavailability,
    OperationType,
    RepairScheduleRequest,
    Resource,
    ResourceType,
    TimeWindow,
    UpdateActivityRequest,
    detect_affected_activity_ids,
)
from zeroclash.validator import ValidationResult, validate_schedule


def _find_assignment(assignments: list[Assignment], activity_id: str) -> Assignment:
    for item in assignments:
        if item.activity_id == activity_id:
            return item
    raise AssertionError(f"Assignment not found for '{activity_id}'")


def _make_valid_add_candidate() -> tuple:
    baseline = build_cs_department_seed()
    candidate = baseline.model_copy(deep=True)
    candidate.activities.append(
        Activity(
            id="act_bscs6a_infosec",
            title="Information Security",
            person_id="inst_tariq",
            group_id="grp_bscs_6a",
            duration_slots=3,
            required_resource_type=ResourceType.LECTURE_HALL,
        )
    )
    candidate.assignments.append(
        Assignment(
            activity_id="act_bscs6a_infosec",
            day=DayOfWeek.FRI,
            start_slot=13,
            end_slot=16,
            resource_id="room_lh_102",
        )
    )
    return baseline, candidate


def test_valid_pakistani_bscs_seed_passes_and_returns_structured_result() -> None:
    """Verify the baseline seed validates cleanly when an ADD adds a post-Jummah class."""
    baseline, candidate = _make_valid_add_candidate()
    result = validate_schedule(
        baseline_state=baseline,
        candidate_state=candidate,
        operation=OperationType.ADD,
    )

    assert isinstance(result, ValidationResult)
    assert result.passed is True
    assert result.errors == []
    assert "friday_jummah_break_respected" in result.checked_constraints
    assert "end_of_day_bound_le_20" in result.checked_constraints
    assert "institution_timezone_asia_karachi" in result.checked_constraints

    # Also verify baseline vs baseline passes when validating a clean target update (no-op).
    noop_result = validate_schedule(
        baseline_state=baseline,
        candidate_state=baseline.model_copy(deep=True),
        operation=OperationType.UPDATE,
        target_activity_id="act_bscs4a_os",
    )
    assert noop_result.passed is True


def test_double_booked_instructor_fails() -> None:
    """Verify overlapping assignments for the same instructor fail."""
    baseline, candidate = _make_valid_add_candidate()
    # Dr. Tariq already teaches act_bscs2a_pf on MON slots 2..5.
    new_assign = _find_assignment(candidate.assignments, "act_bscs6a_infosec")
    new_assign.day = DayOfWeek.MON
    new_assign.start_slot = 3
    new_assign.end_slot = 6
    new_assign.resource_id = "room_lh_102"

    result = validate_schedule(baseline, candidate, OperationType.ADD)
    assert result.passed is False
    assert any("Instructor overlap" in err for err in result.errors)


def test_double_booked_room_fails() -> None:
    """Verify overlapping assignments in the same room fail."""
    baseline, candidate = _make_valid_add_candidate()
    # LH-101 is occupied by act_bscs2a_pf (Dr. Tariq) on MON 2..5; assign Dr. Ayesha to LH-101 MON 2..5.
    act = [a for a in candidate.activities if a.id == "act_bscs6a_infosec"][0]
    act.person_id = "inst_ayesha"
    new_assign = _find_assignment(candidate.assignments, "act_bscs6a_infosec")
    new_assign.day = DayOfWeek.MON
    new_assign.start_slot = 2
    new_assign.end_slot = 5
    new_assign.resource_id = "room_lh_101"

    result = validate_schedule(baseline, candidate, OperationType.ADD)
    assert result.passed is False
    assert any("Resource overlap" in err for err in result.errors)


def test_double_booked_student_group_fails() -> None:
    """Verify overlapping assignments for the same student section fail."""
    baseline, candidate = _make_valid_add_candidate()
    # BSCS-6A has act_bscs6a_ai (Dr. Ayesha) on THU 2..5; schedule Tariq + BSCS-6A in LH-101 at THU 2..5.
    new_assign = _find_assignment(candidate.assignments, "act_bscs6a_infosec")
    new_assign.day = DayOfWeek.THU
    new_assign.start_slot = 2
    new_assign.end_slot = 5
    new_assign.resource_id = "room_lh_101"

    result = validate_schedule(baseline, candidate, OperationType.ADD)
    assert result.passed is False
    assert any("Student group overlap" in err for err in result.errors)


def test_invalid_room_capacity_fails() -> None:
    """Verify placing a section in an undersized room fails."""
    baseline = build_cs_department_seed()
    candidate = baseline.model_copy(deep=True)
    # BSCS-2A has 65 students; LH-102 has capacity 50.
    pf_assign = _find_assignment(candidate.assignments, "act_bscs2a_pf")
    pf_assign.resource_id = "room_lh_102"

    result = validate_schedule(
        baseline,
        candidate,
        OperationType.UPDATE,
        target_activity_id="act_bscs2a_pf",
    )
    assert result.passed is False
    assert any("capacity" in err.lower() for err in result.errors)


def test_incorrect_resource_type_fails() -> None:
    """Verify placing a computer_lab activity in a lecture_hall fails."""
    baseline = build_cs_department_seed()
    candidate = baseline.model_copy(deep=True)
    # act_bscs6a_cn_lab requires computer_lab; place in LH-102 (lecture_hall, cap 50 >= 24).
    lab_assign = _find_assignment(candidate.assignments, "act_bscs6a_cn_lab")
    lab_assign.resource_id = "room_lh_102"

    result = validate_schedule(
        baseline,
        candidate,
        OperationType.UPDATE,
        target_activity_id="act_bscs6a_cn_lab",
    )
    assert result.passed is False
    assert any("requires resource type" in err for err in result.errors)


def test_visiting_faculty_availability_violation_fails() -> None:
    """Verify scheduling visiting faculty outside strict availability windows fails."""
    baseline = build_cs_department_seed()
    candidate = baseline.model_copy(deep=True)
    # Engr. Bilal Raza is only available MON/WED slots 0..9; move to THU slots 6..9.
    dld_assign = _find_assignment(candidate.assignments, "act_bscs2a_dld")
    dld_assign.day = DayOfWeek.THU
    dld_assign.start_slot = 6
    dld_assign.end_slot = 9

    result = validate_schedule(
        baseline,
        candidate,
        OperationType.UPDATE,
        target_activity_id="act_bscs2a_dld",
    )
    assert result.passed is False
    assert any("Visiting faculty 'Engr. Bilal Raza' is unavailable" in err for err in result.errors)


def test_activity_outside_operating_hours_fails() -> None:
    """Verify scheduling outside resource/faculty operating hours fails."""
    baseline = build_cs_department_seed()
    candidate = baseline.model_copy(deep=True)
    # Prof. Kamran Qureshi is available starting slot 2 (09:00); slot 0 is outside his window.
    os_assign = _find_assignment(candidate.assignments, "act_bscs4a_os")
    os_assign.day = DayOfWeek.MON
    os_assign.start_slot = 0
    os_assign.end_slot = 3

    result = validate_schedule(
        baseline,
        candidate,
        OperationType.UPDATE,
        target_activity_id="act_bscs4a_os",
    )
    assert result.passed is False
    assert any("unavailable" in err.lower() for err in result.errors)


def test_incorrect_duration_fails() -> None:
    """Verify assignment length mismatch against activity duration fails."""
    baseline = build_cs_department_seed()
    candidate = baseline.model_copy(deep=True)
    # act_bscs4a_os requires 3 slots; give it 2 slots.
    os_assign = _find_assignment(candidate.assignments, "act_bscs4a_os")
    os_assign.end_slot = os_assign.start_slot + 2

    result = validate_schedule(
        baseline,
        candidate,
        OperationType.UPDATE,
        target_activity_id="act_bscs4a_os",
    )
    assert result.passed is False
    assert any("does not match activity duration" in err for err in result.errors)


def test_activity_during_friday_jummah_fails() -> None:
    """Verify any activity touching Friday slots 10, 11, or 12 (13:00-14:30) fails."""
    baseline = build_cs_department_seed()
    candidate = baseline.model_copy(deep=True)
    # Place 3-slot OS class on Friday slots 9..12 (overlaps slots 10 and 11).
    os_assign = _find_assignment(candidate.assignments, "act_bscs4a_os")
    os_assign.day = DayOfWeek.FRI
    os_assign.start_slot = 9
    os_assign.end_slot = 12

    result = validate_schedule(
        baseline,
        candidate,
        OperationType.UPDATE,
        target_activity_id="act_bscs4a_os",
    )
    assert result.passed is False
    assert any("Jummah prayer break" in err for err in result.errors)


def test_activity_exceeding_18_00_fails() -> None:
    """Verify start_slot + duration_slots > 20 fails both via duration mismatch and model_construct."""
    baseline, candidate = _make_valid_add_candidate()
    # Case A: start_slot 18 + duration_slots 3 = 21 > 20 (even with end_slot=20).
    new_assign = _find_assignment(candidate.assignments, "act_bscs6a_infosec")
    new_assign.day = DayOfWeek.MON
    new_assign.start_slot = 18
    new_assign.end_slot = 20

    result = validate_schedule(baseline, candidate, OperationType.ADD)
    assert result.passed is False
    assert any("exceeds 18:00 daily bound" in err for err in result.errors)

    # Case B: Unchecked Assignment constructed with end_slot=21.
    baseline_b, candidate_b = _make_valid_add_candidate()
    candidate_b.assignments = [
        a for a in candidate_b.assignments if a.activity_id != "act_bscs6a_infosec"
    ]
    candidate_b.assignments.append(
        Assignment.model_construct(
            activity_id="act_bscs6a_infosec",
            day=DayOfWeek.MON,
            start_slot=18,
            end_slot=21,
            resource_id="room_lh_102",
        )
    )
    result_b = validate_schedule(baseline_b, candidate_b, OperationType.ADD)
    assert result_b.passed is False
    assert any("invalid slot range" in err for err in result_b.errors)


def test_existing_activity_moved_during_add_fails() -> None:
    """Verify ADD fails if any pre-existing activity moves, even if hard constraints hold."""
    baseline, candidate = _make_valid_add_candidate()
    # Move existing act_bscs4a_os from FRI 4..7 to THU 6..9 (no overlap, still illegal during ADD).
    os_assign = _find_assignment(candidate.assignments, "act_bscs4a_os")
    os_assign.day = DayOfWeek.THU
    os_assign.start_slot = 6
    os_assign.end_slot = 9

    result = validate_schedule(baseline, candidate, OperationType.ADD)
    assert result.passed is False
    assert any("ADD moved existing activity" in err for err in result.errors)


def test_unauthorized_changes_during_update_fail() -> None:
    """Verify UPDATE fails if a non-target activity moves when allow_move_others=False."""
    baseline = build_cs_department_seed()
    candidate = baseline.model_copy(deep=True)
    # Target is act_bscs4a_os, but we also shift act_bscs6a_ai without permission.
    ai_assign = _find_assignment(candidate.assignments, "act_bscs6a_ai")
    ai_assign.day = DayOfWeek.MON
    ai_assign.start_slot = 14
    ai_assign.end_slot = 17

    disallowed = validate_schedule(
        baseline,
        candidate,
        OperationType.UPDATE,
        allow_move_others=False,
        target_activity_id="act_bscs4a_os",
    )
    assert disallowed.passed is False
    assert any("without allow_move_others=True" in err for err in disallowed.errors)

    allowed = validate_schedule(
        baseline,
        candidate,
        OperationType.UPDATE,
        allow_move_others=True,
        target_activity_id="act_bscs4a_os",
    )
    assert allowed.passed is True


def test_unauthorized_changes_during_repair_fail() -> None:
    """Verify REPAIR fails if unaffected activities move when allow_move_others=False."""
    baseline = build_cs_department_seed()
    candidate = baseline.model_copy(deep=True)

    disruption = RepairScheduleRequest(
        reason="LAB-A maintenance on Wednesday morning",
        unavailable_resources=[
            EntityUnavailability(
                entity_id="room_lab_a",
                windows=[TimeWindow(day=DayOfWeek.WED, start_slot=0, end_slot=10)],
            )
        ],
    )
    # Move affected activity act_bscs6a_cn_lab to LAB-B.
    cn_assign = _find_assignment(candidate.assignments, "act_bscs6a_cn_lab")
    cn_assign.resource_id = "room_lab_b"

    # Also move an unaffected class act_bscs4a_os without permission.
    os_assign = _find_assignment(candidate.assignments, "act_bscs4a_os")
    os_assign.day = DayOfWeek.THU
    os_assign.start_slot = 6
    os_assign.end_slot = 9

    disallowed = validate_schedule(
        baseline,
        candidate,
        OperationType.REPAIR,
        allow_move_others=False,
        affected_activity_ids={"act_bscs6a_cn_lab"},
        extra_unavailability=disruption,
    )
    assert disallowed.passed is False
    assert any("REPAIR moved unaffected activity 'act_bscs4a_os'" in err for err in disallowed.errors)

    allowed = validate_schedule(
        baseline,
        candidate,
        OperationType.REPAIR,
        allow_move_others=True,
        affected_activity_ids={"act_bscs6a_cn_lab"},
        extra_unavailability=disruption,
    )
    assert allowed.passed is True


def test_valid_repair_changes_pass() -> None:
    """Verify repairing only affected activities to valid open slots passes cleanly."""
    baseline = build_cs_department_seed()
    candidate = baseline.model_copy(deep=True)

    disruption = RepairScheduleRequest(
        reason="LAB-A maintenance on Wednesday morning",
        unavailable_resources=[
            EntityUnavailability(
                entity_id="room_lab_a",
                windows=[TimeWindow(day=DayOfWeek.WED, start_slot=0, end_slot=10)],
            )
        ],
    )
    # Move only act_bscs6a_cn_lab from LAB-A to LAB-B at the same Wednesday time.
    cn_assign = _find_assignment(candidate.assignments, "act_bscs6a_cn_lab")
    cn_assign.resource_id = "room_lab_b"

    result = validate_schedule(
        baseline,
        candidate,
        OperationType.REPAIR,
        allow_move_others=False,
        extra_unavailability=disruption,
    )
    assert result.passed is True
    assert result.errors == []


def test_non_karachi_timezone_and_utc_warning() -> None:
    """Verify wrong institutional timezone fails and UTC timestamp warns after Asia/Karachi conversion."""
    baseline, candidate = _make_valid_add_candidate()
    bad_tz = candidate.model_copy(deep=True)
    object.__setattr__(bad_tz, "timezone", "UTC")
    res_bad = validate_schedule(baseline, bad_tz, OperationType.ADD)
    assert res_bad.passed is False
    assert any("Asia/Karachi" in err for err in res_bad.errors)

    utc_cand = candidate.model_copy(
        deep=True,
        update={"updated_at": datetime(2026, 11, 26, 4, 0, tzinfo=timezone.utc)},
    )
    res_utc = validate_schedule(baseline, utc_cand, OperationType.ADD)
    assert res_utc.passed is True
    assert any("Asia/Karachi" in w for w in res_utc.warnings)


def test_competing_projector_overlap_fails() -> None:
    """Verify two overlapping activities using PROJ-01 fail validation."""
    baseline = build_cs_department_seed()
    candidate = baseline.model_copy(deep=True)
    # act_bscs6a_ai uses eq_proj_01 on THU 2..5; add another class THU 3..5 using eq_proj_01.
    candidate.activities.append(
        Activity(
            id="act_bscs2a_proj_conflict",
            title="Applied Physics",
            person_id="inst_tariq",
            group_id="grp_bscs_2a",
            duration_slots=2,
            required_resource_type=ResourceType.LECTURE_HALL,
            additional_resource_types=[ResourceType.PROJECTOR],
        )
    )
    candidate.assignments.append(
        Assignment(
            activity_id="act_bscs2a_proj_conflict",
            day=DayOfWeek.THU,
            start_slot=3,
            end_slot=5,
            resource_id="room_lh_101",
            additional_resource_ids=["eq_proj_01"],
        )
    )

    result = validate_schedule(baseline, candidate, OperationType.ADD)
    assert result.passed is False
    assert any("Resource overlap for 'PROJ-01'" in err for err in result.errors)


def test_incorrect_additional_resource_type_and_duplicate_resource_fail() -> None:
    """Verify mismatched additional resource type and duplicate resource IDs fail validation."""
    baseline = build_cs_department_seed()
    candidate = baseline.model_copy(deep=True)
    candidate.resources.append(
        Resource(
            id="eq_mic_01",
            name="MIC-01",
            resource_type=ResourceType.MICROPHONE,
            capacity=1,
            operating_hours=candidate.resources[0].operating_hours,
        )
    )
    # act_bscs6a_ai requires ResourceType.PROJECTOR; assign MICROPHONE instead.
    ai_assign = _find_assignment(candidate.assignments, "act_bscs6a_ai")
    ai_assign.additional_resource_ids = ["eq_mic_01"]

    res_wrong_type = validate_schedule(
        baseline,
        candidate,
        OperationType.UPDATE,
        target_activity_id="act_bscs6a_ai",
    )
    assert res_wrong_type.passed is False
    assert any("Additional resource at position 0" in err for err in res_wrong_type.errors)

    # Bypass Pydantic via model_construct to verify validator catches duplicate resources independently.
    dup_cand = baseline.model_copy(deep=True)
    dup_cand.assignments = [a for a in dup_cand.assignments if a.activity_id != "act_bscs6a_ai"]
    dup_cand.assignments.append(
        Assignment.model_construct(
            activity_id="act_bscs6a_ai",
            day=DayOfWeek.THU,
            start_slot=2,
            end_slot=5,
            resource_id="room_lh_102",
            additional_resource_ids=["room_lh_102"],
        )
    )
    res_dup = validate_schedule(
        baseline,
        dup_cand,
        OperationType.UPDATE,
        target_activity_id="act_bscs6a_ai",
    )
    assert res_dup.passed is False
    assert any("duplicate resource allocation" in err.lower() for err in res_dup.errors)


def test_additional_resource_unavailability_and_auto_detection() -> None:
    """Verify additional resource unavailability is caught and triggers automatic impact detection."""
    baseline = build_cs_department_seed()
    proj_outage = RepairScheduleRequest(
        reason="PROJ-01 bulb maintenance on Thursday morning",
        unavailable_resources=[
            EntityUnavailability(
                entity_id="eq_proj_01",
                windows=[TimeWindow(day=DayOfWeek.THU, start_slot=0, end_slot=10)],
            )
        ],
    )
    affected = detect_affected_activity_ids(baseline, proj_outage)
    assert affected == {"act_bscs6a_ai"}

    # Unrepaired candidate fails because PROJ-01 is unavailable on THU 2..5.
    unrepaired = baseline.model_copy(deep=True)
    res_fail = validate_schedule(
        baseline,
        unrepaired,
        OperationType.REPAIR,
        extra_unavailability=proj_outage,
    )
    assert res_fail.passed is False
    assert any("Additional resource 'PROJ-01' is unavailable" in err for err in res_fail.errors)


def test_repair_without_disruption_or_affected_ids_fails_validation() -> None:
    """Verify REPAIR validation fails when neither disruption info nor affected_activity_ids exist."""
    baseline = build_cs_department_seed()
    candidate = baseline.model_copy(deep=True)

    result = validate_schedule(
        baseline_state=baseline,
        candidate_state=candidate,
        operation=OperationType.REPAIR,
        allow_move_others=False,
        affected_activity_ids=None,
        extra_unavailability=None,
    )
    assert result.passed is False
    assert any("REPAIR requires disruption information" in err for err in result.errors)


def test_update_validator_preference_filtering_and_stale_preference_rejection() -> None:
    """Verify UPDATE validator enforces compatibility-filtered preferences and full non-target lock."""
    baseline = build_cs_department_seed()
    req = UpdateActivityRequest(
        activity_id="act_bscs6a_ai",
        required_resource_type=ResourceType.COMPUTER_LAB,
    )

    # Candidate that illegally retained stale LECTURE_HALL preference room_lh_102 must fail.
    stale_cand = baseline.model_copy(deep=True)
    stale_act = next(a for a in stale_cand.activities if a.id == "act_bscs6a_ai")
    stale_act.required_resource_type = ResourceType.COMPUTER_LAB
    stale_assign = _find_assignment(stale_cand.assignments, "act_bscs6a_ai")
    stale_assign.resource_id = "room_lab_a"

    res_stale = validate_schedule(
        baseline_state=baseline,
        candidate_state=stale_cand,
        operation=OperationType.UPDATE,
        target_activity_id="act_bscs6a_ai",
        update_request=req,
    )
    assert res_stale.passed is False
    assert any("preferred_resource_ids" in err for err in res_stale.errors)

    # Even without update_request, stale incompatible preference on UPDATE target fails.
    res_stale_no_req = validate_schedule(
        baseline_state=baseline,
        candidate_state=stale_cand,
        operation=OperationType.UPDATE,
        target_activity_id="act_bscs6a_ai",
    )
    assert res_stale_no_req.passed is False
    assert any("incompatible preferred_resource_id" in err for err in res_stale_no_req.errors)

    # Properly filtered candidate passes with both update_request present and omitted.
    clean_cand = stale_cand.model_copy(deep=True)
    clean_act = next(a for a in clean_cand.activities if a.id == "act_bscs6a_ai")
    clean_act.preferred_resource_ids = []
    res_clean = validate_schedule(
        baseline_state=baseline,
        candidate_state=clean_cand,
        operation=OperationType.UPDATE,
        target_activity_id="act_bscs6a_ai",
        update_request=req,
    )
    assert res_clean.passed is True, res_clean.errors

    # Unrelated activity preference tampering during UPDATE must fail.
    tampered_other = clean_cand.model_copy(deep=True)
    other_act = next(a for a in tampered_other.activities if a.id == "act_bscs4a_os")
    other_act.preferred_days = [DayOfWeek.MON]
    res_other = validate_schedule(
        baseline_state=baseline,
        candidate_state=tampered_other,
        operation=OperationType.UPDATE,
        target_activity_id="act_bscs6a_ai",
        update_request=req,
    )
    assert res_other.passed is False
    assert any("unrelated activity definition" in err for err in res_other.errors)


def test_required_days_and_slots_independently_catch_unsatisfied_hard_requirement_on_update() -> None:
    """The independent validator must flag an UPDATE whose candidate placement does not satisfy
    an explicit required_days/required_start_slots, even if the (possibly buggy) solver returned
    an otherwise-valid schedule. This is the "pre-commit goal check": a candidate that merely
    keeps the activity on its original day/slot (a no-op relative to the explicit ask) must be
    rejected exactly like one that moved it to some other wrong day/slot."""
    baseline = build_cs_department_seed()

    # Candidate below is a literal no-op: act_bscs4a_db stays on its original THU placement,
    # reproducing the exact reported bug where an explicit "on Tuesday" ask produced no change.
    noop_candidate = baseline.model_copy(deep=True)
    unsatisfied_day = validate_schedule(
        baseline_state=baseline,
        candidate_state=noop_candidate,
        operation=OperationType.UPDATE,
        target_activity_id="act_bscs4a_db",
        required_days={DayOfWeek.TUE},
    )
    assert unsatisfied_day.passed is False
    assert any("explicit hard requirement" in err and "TUE" in err for err in unsatisfied_day.errors)

    # A candidate that DOES move the activity onto the required day satisfies the check.
    moved_candidate = baseline.model_copy(deep=True)
    moved_assign = _find_assignment(moved_candidate.assignments, "act_bscs4a_db")
    moved_assign.day = DayOfWeek.TUE
    moved_assign.start_slot = 16
    moved_assign.end_slot = 19
    satisfied_day = validate_schedule(
        baseline_state=baseline,
        candidate_state=moved_candidate,
        operation=OperationType.UPDATE,
        target_activity_id="act_bscs4a_db",
        required_days={DayOfWeek.TUE},
    )
    assert satisfied_day.passed is True, satisfied_day.errors

    # required_start_slots is checked independently of required_days.
    wrong_slot_candidate = baseline.model_copy(deep=True)
    unsatisfied_slot = validate_schedule(
        baseline_state=baseline,
        candidate_state=wrong_slot_candidate,
        operation=OperationType.UPDATE,
        target_activity_id="act_bscs4a_db",
        required_start_slots={0},
    )
    assert unsatisfied_slot.passed is False
    assert any("start at slot" in err for err in unsatisfied_slot.errors)

    # A legitimate "confirm/preserve" request (required_days already satisfied by baseline,
    # nothing changed) must NOT be rejected — this is not a bug, it is the correct outcome.
    already_satisfied = validate_schedule(
        baseline_state=baseline,
        candidate_state=noop_candidate,
        operation=OperationType.UPDATE,
        target_activity_id="act_bscs4a_db",
        required_days={DayOfWeek.THU},
    )
    assert already_satisfied.passed is True, already_satisfied.errors


def test_required_days_catches_unsatisfied_hard_requirement_on_add() -> None:
    """The independent validator applies the same explicit hard-requirement check to the single
    newly ADDED activity."""
    baseline, candidate = _make_valid_add_candidate()
    added_assign = _find_assignment(candidate.assignments, "act_bscs6a_infosec")
    assert added_assign.day == DayOfWeek.FRI

    unsatisfied = validate_schedule(
        baseline_state=baseline,
        candidate_state=candidate,
        operation=OperationType.ADD,
        required_days={DayOfWeek.MON},
    )
    assert unsatisfied.passed is False
    assert any("act_bscs6a_infosec" in err and "explicit hard requirement" in err for err in unsatisfied.errors)

    satisfied = validate_schedule(
        baseline_state=baseline,
        candidate_state=candidate,
        operation=OperationType.ADD,
        required_days={DayOfWeek.FRI},
    )
    assert satisfied.passed is True, satisfied.errors
