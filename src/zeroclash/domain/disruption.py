"""Shared unavailability parsing and automatic repair impact detection."""

from collections import defaultdict
from collections.abc import Iterable, Mapping
from typing import Any

from zeroclash.domain.models import (
    DayOfWeek,
    ScheduleState,
    TimeWindow,
    activity_instructor_ids,
)
from zeroclash.domain.requests import EntityUnavailability, RepairScheduleRequest


def expand_windows(windows: Iterable[TimeWindow]) -> set[tuple[DayOfWeek, int]]:
    """Expand TimeWindow objects into discrete (day, slot) pairs."""
    allowed: set[tuple[DayOfWeek, int]] = set()
    for window in windows:
        for slot in range(window.start_slot, window.end_slot):
            allowed.add((window.day, slot))
    return allowed


def _add_blocked_entries(
    target: dict[str, set[tuple[DayOfWeek, int]]],
    entries: Iterable[EntityUnavailability] | Mapping[str, Iterable[TimeWindow]],
) -> None:
    """Populate per-entity blocked (day, slot) sets from unavailability inputs."""
    if isinstance(entries, Mapping):
        for entity_id, windows in entries.items():
            target[entity_id].update(expand_windows(windows))
        return

    for entry in entries:
        target[entry.entity_id].update(expand_windows(entry.windows))


def parse_extra_unavailability(
    extra_unavailability: RepairScheduleRequest | Mapping[str, Any] | None,
) -> tuple[
    dict[str, set[tuple[DayOfWeek, int]]],
    dict[str, set[tuple[DayOfWeek, int]]],
    dict[str, set[tuple[DayOfWeek, int]]],
]:
    """Normalize disruption overlays into per-entity blocked (day, slot) sets."""
    blocked_people: dict[str, set[tuple[DayOfWeek, int]]] = defaultdict(set)
    blocked_resources: dict[str, set[tuple[DayOfWeek, int]]] = defaultdict(set)
    blocked_groups: dict[str, set[tuple[DayOfWeek, int]]] = defaultdict(set)

    if extra_unavailability is None:
        return blocked_people, blocked_resources, blocked_groups

    if isinstance(extra_unavailability, RepairScheduleRequest):
        _add_blocked_entries(blocked_people, extra_unavailability.unavailable_people)
        _add_blocked_entries(blocked_resources, extra_unavailability.unavailable_resources)
        _add_blocked_entries(blocked_groups, extra_unavailability.unavailable_groups)
        return blocked_people, blocked_resources, blocked_groups

    if isinstance(extra_unavailability, Mapping):
        people_raw = (
            extra_unavailability.get("unavailable_people")
            or extra_unavailability.get("people")
            or {}
        )
        resources_raw = (
            extra_unavailability.get("unavailable_resources")
            or extra_unavailability.get("resources")
            or {}
        )
        groups_raw = (
            extra_unavailability.get("unavailable_groups")
            or extra_unavailability.get("groups")
            or {}
        )
        _add_blocked_entries(blocked_people, people_raw)
        _add_blocked_entries(blocked_resources, resources_raw)
        _add_blocked_entries(blocked_groups, groups_raw)
        return blocked_people, blocked_resources, blocked_groups

    raise TypeError(
        "extra_unavailability must be a RepairScheduleRequest, a mapping, or None."
    )


def has_unavailability_entries(
    blocked_people: Mapping[str, set[tuple[DayOfWeek, int]]],
    blocked_resources: Mapping[str, set[tuple[DayOfWeek, int]]],
    blocked_groups: Mapping[str, set[tuple[DayOfWeek, int]]],
) -> bool:
    """Return True if at least one blocked (day, slot) entry exists."""
    return any(bool(slots) for slots in blocked_people.values()) or any(
        bool(slots) for slots in blocked_resources.values()
    ) or any(bool(slots) for slots in blocked_groups.values())


def detect_affected_activity_ids(
    state: ScheduleState,
    extra_unavailability: RepairScheduleRequest | Mapping[str, Any] | None,
) -> set[str]:
    """Identify activities whose current assignment overlaps reported unavailability.

    Checks every instructor (primary person plus co-instructors), the student
    group, the primary room, and all additional portable equipment resources
    assigned to each activity. A co-instructor's absence therefore triggers a
    repair exactly like the primary instructor's absence.
    """
    blocked_people, blocked_resources, blocked_groups = parse_extra_unavailability(
        extra_unavailability
    )
    activities_by_id = {activity.id: activity for activity in state.activities}
    affected: set[str] = set()

    for assignment in state.assignments:
        activity = activities_by_id.get(assignment.activity_id)
        if activity is None:
            continue

        assigned_resources = [assignment.resource_id, *assignment.additional_resource_ids]
        for slot in range(assignment.start_slot, assignment.end_slot):
            key = (assignment.day, slot)
            if (
                any(
                    key in blocked_people.get(instructor_id, set())
                    for instructor_id in activity_instructor_ids(activity)
                )
                or key in blocked_groups.get(activity.group_id, set())
                or any(
                    key in blocked_resources.get(res_id, set())
                    for res_id in assigned_resources
                )
            ):
                affected.add(activity.id)
                break

    return affected
