"""Tests for Phase 2 synthetic Pakistani BSCS department dataset."""

from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from pydantic import ValidationError
import pytest

from zeroclash.data import (
    INSTITUTION_TIMEZONE,
    build_cs_department_seed,
)
from zeroclash.domain import (
    JUMMA_BREAK_DAY,
    JUMMA_BREAK_SLOTS,
    ResourceType,
    SLOTS_PER_DAY,
    ScheduleState,
    TimeWindow,
)


def _fits_windows(windows: list[TimeWindow], day: object, start: int, end: int) -> bool:
    return any(w.day == day and w.contains_range(start, end) for w in windows)


def test_seed_entities_timezone_and_determinism() -> None:
    """Verify required Pakistani CS department entities, timezone, and deterministic output."""
    seed1 = build_cs_department_seed()
    seed2 = build_cs_department_seed()

    assert seed1 == seed2
    assert seed1.model_dump_json() == seed2.model_dump_json()
    assert seed1.revision_number == 1
    assert INSTITUTION_TIMEZONE == "Asia/Karachi"
    assert seed1.timezone == "Asia/Karachi"
    assert isinstance(seed1.updated_at.tzinfo, ZoneInfo)
    assert seed1.updated_at.tzinfo.key == "Asia/Karachi"
    assert seed1.updated_at.utcoffset() == timedelta(hours=5)

    utc_sample = datetime(2026, 11, 26, 4, 0, tzinfo=timezone.utc)
    converted = seed1.to_institution_timezone(utc_sample)
    assert isinstance(converted.tzinfo, ZoneInfo)
    assert converted.tzinfo.key == "Asia/Karachi"
    assert converted == seed1.updated_at

    assert len(seed1.people) == 5
    visiting = [p for p in seed1.people if p.role == "visiting_faculty"]
    assert len(visiting) == 2

    group_names = {g.name for g in seed1.groups}
    assert group_names == {"BSCS-2A", "BSCS-4A", "BSCS-6A"}

    rooms = {r.name: r for r in seed1.resources}
    assert set(rooms) == {"LH-101", "LH-102", "LAB-A", "LAB-B", "SEM-201", "PROJ-01"}
    assert rooms["LH-101"].resource_type == ResourceType.LECTURE_HALL
    assert rooms["LH-102"].resource_type == ResourceType.LECTURE_HALL
    assert rooms["LAB-A"].resource_type == ResourceType.COMPUTER_LAB
    assert rooms["LAB-B"].resource_type == ResourceType.COMPUTER_LAB
    assert rooms["SEM-201"].resource_type == ResourceType.SEMINAR_ROOM
    assert rooms["PROJ-01"].resource_type == ResourceType.PROJECTOR
    assert rooms["LH-101"].capacity == 80
    assert rooms["LH-102"].capacity == 50
    assert rooms["LAB-A"].capacity == 35
    assert rooms["LAB-B"].capacity == 50
    assert rooms["SEM-201"].capacity == 25
    assert rooms["PROJ-01"].capacity == 1

    ai_activity = next(a for a in seed1.activities if a.id == "act_bscs6a_ai")
    ai_assignment = next(a for a in seed1.assignments if a.activity_id == "act_bscs6a_ai")
    assert ai_activity.additional_resource_types == [ResourceType.PROJECTOR]
    assert ai_assignment.additional_resource_ids == ["eq_proj_01"]

    assert len(seed1.activities) == 10
    assert len(seed1.assignments) == 10


def test_seed_unique_ids_and_valid_references() -> None:
    """Verify all entity IDs are unique and every assignment/activity reference resolves."""
    seed = build_cs_department_seed()

    people = {p.id: p for p in seed.people}
    groups = {g.id: g for g in seed.groups}
    resources = {r.id: r for r in seed.resources}
    activities = {a.id: a for a in seed.activities}

    assert len(people) == len(seed.people)
    assert len(groups) == len(seed.groups)
    assert len(resources) == len(seed.resources)
    assert len(activities) == len(seed.activities)
    assert {a.activity_id for a in seed.assignments} == set(activities)

    for activity in seed.activities:
        assert activity.person_id in people
        assert activity.group_id in groups
        for pref_room_id in activity.preferred_resource_ids:
            assert pref_room_id in resources
        for pref_add_id in activity.preferred_additional_resource_ids:
            assert pref_add_id in resources

    for assignment in seed.assignments:
        assert assignment.activity_id in activities
        assert assignment.resource_id in resources
        for add_res_id in assignment.additional_resource_ids:
            assert add_res_id in resources


def test_seed_respects_availability_visiting_faculty_capacity_and_jummah() -> None:
    """Verify zero overlaps, faculty/visiting availability, capacities, bounds, and Jummah break."""
    seed = build_cs_department_seed()

    people = {p.id: p for p in seed.people}
    groups = {g.id: g for g in seed.groups}
    resources = {r.id: r for r in seed.resources}
    activities = {a.id: a for a in seed.activities}

    person_slots: set[tuple[str, object, int]] = set()
    group_slots: set[tuple[str, object, int]] = set()
    room_slots: set[tuple[str, object, int]] = set()

    for assignment in seed.assignments:
        activity = activities[assignment.activity_id]
        person = people[activity.person_id]
        group = groups[activity.group_id]
        resource = resources[assignment.resource_id]

        # Exact duration and daily slot bounds
        assert assignment.end_slot - assignment.start_slot == activity.duration_slots
        assert assignment.start_slot + activity.duration_slots <= SLOTS_PER_DAY

        # Resource type and capacity (primary room) + positional additional equipment types
        assert resource.resource_type == activity.required_resource_type
        assert resource.capacity >= group.size
        assert len(assignment.additional_resource_ids) == len(activity.additional_resource_types)
        for idx, add_id in enumerate(assignment.additional_resource_ids):
            assert resources[add_id].resource_type == activity.additional_resource_types[idx]

        # Availability and operating hours (including strict visiting faculty windows & equipment)
        assert _fits_windows(
            person.availability, assignment.day, assignment.start_slot, assignment.end_slot
        )
        assert _fits_windows(
            group.availability, assignment.day, assignment.start_slot, assignment.end_slot
        )
        assert _fits_windows(
            resource.operating_hours, assignment.day, assignment.start_slot, assignment.end_slot
        )
        for add_id in assignment.additional_resource_ids:
            assert _fits_windows(
                resources[add_id].operating_hours,
                assignment.day,
                assignment.start_slot,
                assignment.end_slot,
            )

        # Jummah break check (Friday 13:00-14:30 -> slots 10, 11, 12) and zero overlaps
        for slot in range(assignment.start_slot, assignment.end_slot):
            if assignment.day == JUMMA_BREAK_DAY:
                assert slot not in JUMMA_BREAK_SLOTS

            p_key = (person.id, assignment.day, slot)
            g_key = (group.id, assignment.day, slot)

            assert p_key not in person_slots
            assert g_key not in group_slots
            person_slots.add(p_key)
            group_slots.add(g_key)

            for res_id in assignment.all_resource_ids():
                r_key = (res_id, assignment.day, slot)
                assert r_key not in room_slots
                room_slots.add(r_key)


def test_institution_timezone_is_asia_karachi() -> None:
    """Confirm institution timezone is stored as IANA 'Asia/Karachi' and uses ZoneInfo."""
    seed = build_cs_department_seed()
    assert INSTITUTION_TIMEZONE == "Asia/Karachi"
    assert seed.timezone == "Asia/Karachi"

    reloaded = ScheduleState.model_validate_json(seed.model_dump_json())
    assert reloaded.timezone == "Asia/Karachi"
    converted = reloaded.to_institution_timezone(reloaded.updated_at)
    assert isinstance(converted.tzinfo, ZoneInfo)
    assert converted.tzinfo.key == "Asia/Karachi"

    with pytest.raises(ValidationError, match="Unknown IANA timezone identifier"):
        ScheduleState(timezone="Mars/Olympus_Mons")
