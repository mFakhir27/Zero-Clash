"""Structured deterministic diff engine comparing baseline and candidate schedules."""

from collections.abc import Iterable

from pydantic import BaseModel, Field

from zeroclash.domain.models import (
    Activity,
    Assignment,
    DayOfWeek,
    Group,
    Person,
    Resource,
    ScheduleDiffItem,
    ScheduleState,
    activity_instructor_ids,
)

_ACTIVITY_COMPARISON_FIELDS: tuple[str, ...] = (
    "title",
    "person_id",
    "co_person_ids",
    "group_id",
    "duration_slots",
    "required_resource_type",
    "additional_resource_types",
    "preferred_days",
    "preferred_start_slots",
    "preferred_resource_ids",
    "preferred_additional_resource_ids",
)


def format_slot_time(slot: int) -> str:
    """Convert half-hour slot index (0..20) to HH:MM string starting at 08:00."""
    total_minutes = 8 * 60 + slot * 30
    return f"{total_minutes // 60:02d}:{total_minutes % 60:02d}"


def format_day_time(day: DayOfWeek, start_slot: int, end_slot: int) -> str:
    """Format day and slot interval into human-readable schedule window."""
    return f"{day.value} {format_slot_time(start_slot)}-{format_slot_time(end_slot)}"


class ScheduleDiffReport(BaseModel):
    """Structured diff report summarizing all activity changes between two revisions."""

    items: list[ScheduleDiffItem] = Field(default_factory=list)
    added_activity_ids: list[str] = Field(default_factory=list)
    modified_activity_ids: list[str] = Field(default_factory=list)
    moved_activity_ids: list[str] = Field(default_factory=list)
    affected_activity_ids: list[str] = Field(default_factory=list)
    unchanged_activity_ids: list[str] = Field(default_factory=list)
    removed_activity_ids: list[str] = Field(default_factory=list)

    @property
    def moved_existing_count(self) -> int:
        """Return number of existing baseline activities whose placement changed."""
        return len(self.moved_activity_ids)

    @property
    def moved_affected_activity_ids(self) -> list[str]:
        """Return moved baseline activities that were directly impacted by disruption."""
        affected_set = set(self.affected_activity_ids)
        return [aid for aid in self.moved_activity_ids if aid in affected_set]

    @property
    def moved_unaffected_activity_ids(self) -> list[str]:
        """Return moved baseline activities that were not marked affected by disruption."""
        affected_set = set(self.affected_activity_ids)
        return [aid for aid in self.moved_activity_ids if aid not in affected_set]

    @property
    def moved_unaffected_count(self) -> int:
        """Return number of moved unaffected baseline activities."""
        return len(self.moved_unaffected_activity_ids)

    @property
    def moved_non_target_count(self) -> int:
        """Return number of non-target existing activities whose placement changed."""
        if self.affected_activity_ids:
            return len(self.moved_unaffected_activity_ids)
        return len(self.moved_activity_ids)


def _changed_activity_fields(base_act: Activity, cand_act: Activity) -> list[str]:
    """Return ordered list of activity attributes that changed between revisions."""
    changed: list[str] = []
    for field_name in _ACTIVITY_COMPARISON_FIELDS:
        if getattr(base_act, field_name) != getattr(cand_act, field_name):
            changed.append(field_name)
    return changed


def _resolve_resource_names(
    assignment: Assignment | None,
    resources_by_id: dict[str, Resource],
) -> tuple[str, list[str]]:
    if assignment is None:
        return "", []
    primary = resources_by_id.get(assignment.resource_id)
    primary_name = primary.name if primary else assignment.resource_id
    additional_names = [
        resources_by_id[res_id].name if res_id in resources_by_id else res_id
        for res_id in assignment.additional_resource_ids
    ]
    return primary_name, additional_names


def _format_assignment_text(
    assignment: Assignment | None,
    resources_by_id: dict[str, Resource],
) -> str:
    if assignment is None:
        return "Unassigned"
    primary_name, additional_names = _resolve_resource_names(assignment, resources_by_id)
    window_str = format_day_time(assignment.day, assignment.start_slot, assignment.end_slot)
    if additional_names:
        return f"{window_str} in {primary_name} + [{', '.join(additional_names)}]"
    return f"{window_str} in {primary_name}"


def _placement_change_flags(
    base_assign: Assignment | None,
    cand_assign: Assignment | None,
) -> tuple[bool, bool, bool]:
    """Return (day_time_changed, primary_resource_changed, additional_resources_changed)."""
    if base_assign is None and cand_assign is None:
        return False, False, False
    if base_assign is None or cand_assign is None:
        return True, True, True
    day_time_changed = (
        base_assign.day != cand_assign.day
        or base_assign.start_slot != cand_assign.start_slot
        or base_assign.end_slot != cand_assign.end_slot
    )
    primary_changed = base_assign.resource_id != cand_assign.resource_id
    additional_changed = (
        base_assign.additional_resource_ids != cand_assign.additional_resource_ids
    )
    return day_time_changed, primary_changed, additional_changed


def _instructor_text(meta: dict[str, object]) -> str:
    """Render "Primary" or "Primary with Co-A, Co-B" for human-readable diff summaries.

    With no co-instructors this returns the primary name alone, so single-instructor
    summaries are byte-identical to the previous wording.
    """
    primary = str(meta.get("person_name", ""))
    co_names = [str(name) for name in (meta.get("co_person_names") or [])]
    if not co_names:
        return primary
    return f"{primary} with {', '.join(co_names)}"


def _build_metadata(
    activity: Activity,
    assignment: Assignment | None,
    people_by_id: dict[str, Person],
    groups_by_id: dict[str, Group],
    resources_by_id: dict[str, Resource],
) -> dict[str, object]:
    person = people_by_id.get(activity.person_id)
    group = groups_by_id.get(activity.group_id)
    co_person_ids = [
        pid for pid in activity_instructor_ids(activity) if pid != activity.person_id
    ]
    co_person_names = [
        people_by_id[pid].name if pid in people_by_id else pid for pid in co_person_ids
    ]
    primary_name, additional_names = _resolve_resource_names(assignment, resources_by_id)
    day_time = (
        format_day_time(assignment.day, assignment.start_slot, assignment.end_slot)
        if assignment is not None
        else ""
    )
    return {
        "person_id": activity.person_id,
        "person_name": person.name if person else activity.person_id,
        "co_person_ids": co_person_ids,
        "co_person_names": co_person_names,
        "group_id": activity.group_id,
        "group_name": group.name if group else activity.group_id,
        "day_time": day_time,
        "primary_resource_name": primary_name,
        "additional_resource_names": additional_names,
    }


def compute_schedule_diff(
    baseline_state: ScheduleState,
    candidate_state: ScheduleState,
    target_activity_id: str | None = None,
    affected_activity_ids: Iterable[str] | None = None,
) -> ScheduleDiffReport:
    """Compute a deterministic item-by-item diff between baseline and candidate schedules."""
    affected_set = set(affected_activity_ids) if affected_activity_ids is not None else set()
    sorted_affected = sorted(affected_set)
    base_activities = {a.id: a for a in baseline_state.activities}
    base_assignments = {a.activity_id: a for a in baseline_state.assignments}
    cand_activities = {a.id: a for a in candidate_state.activities}
    cand_assignments = {a.activity_id: a for a in candidate_state.assignments}

    people_by_id = {p.id: p for p in baseline_state.people} | {
        p.id: p for p in candidate_state.people
    }
    groups_by_id = {g.id: g for g in baseline_state.groups} | {
        g.id: g for g in candidate_state.groups
    }
    resources_by_id = {r.id: r for r in baseline_state.resources} | {
        r.id: r for r in candidate_state.resources
    }

    ordered_ids: list[str] = [a.id for a in baseline_state.activities]
    for cand_act in candidate_state.activities:
        if cand_act.id not in base_activities:
            ordered_ids.append(cand_act.id)

    items: list[ScheduleDiffItem] = []
    added_ids: list[str] = []
    modified_ids: list[str] = []
    moved_ids: list[str] = []
    unchanged_ids: list[str] = []
    removed_ids: list[str] = []

    for act_id in ordered_ids:
        base_act = base_activities.get(act_id)
        cand_act = cand_activities.get(act_id)
        base_assign = base_assignments.get(act_id)
        cand_assign = cand_assignments.get(act_id)

        if base_act is None and cand_act is not None:
            meta = _build_metadata(
                cand_act, cand_assign, people_by_id, groups_by_id, resources_by_id
            )
            placement_text = _format_assignment_text(cand_assign, resources_by_id)
            summary = (
                f"Added '{cand_act.title}' for {meta['group_name']} "
                f"with {_instructor_text(meta)} on {placement_text}."
            )
            items.append(
                ScheduleDiffItem(
                    activity_id=act_id,
                    title=cand_act.title,
                    change_type="ADDED",
                    day_time_changed=True,
                    primary_resource_changed=True,
                    additional_resources_changed=bool(
                        cand_assign and cand_assign.additional_resource_ids
                    ),
                    previous_assignment=None,
                    new_assignment=cand_assign,
                    summary=summary,
                    **meta,
                )
            )
            added_ids.append(act_id)
            continue

        if base_act is not None and cand_act is None:
            meta = _build_metadata(
                base_act, base_assign, people_by_id, groups_by_id, resources_by_id
            )
            prev_text = _format_assignment_text(base_assign, resources_by_id)
            summary = f"Removed '{base_act.title}' ({meta['group_name']}) previously at {prev_text}."
            items.append(
                ScheduleDiffItem(
                    activity_id=act_id,
                    title=base_act.title,
                    change_type="REMOVED",
                    previous_assignment=base_assign,
                    new_assignment=None,
                    summary=summary,
                    **meta,
                )
            )
            removed_ids.append(act_id)
            continue

        assert base_act is not None and cand_act is not None
        meta = _build_metadata(
            cand_act, cand_assign, people_by_id, groups_by_id, resources_by_id
        )
        changed_fields = _changed_activity_fields(base_act, cand_act)
        day_time_changed, primary_changed, additional_changed = _placement_change_flags(
            base_assign, cand_assign
        )
        placement_changed = day_time_changed or primary_changed or additional_changed
        is_target = target_activity_id is not None and act_id == target_activity_id

        if is_target or changed_fields:
            prev_text = _format_assignment_text(base_assign, resources_by_id)
            new_text = _format_assignment_text(cand_assign, resources_by_id)
            detail_parts: list[str] = []
            if changed_fields:
                detail_parts.append(f"fields=[{', '.join(changed_fields)}]")
            detail_parts.append(f"day_time_changed={day_time_changed}")
            detail_parts.append(f"primary_room_changed={primary_changed}")
            detail_parts.append(f"additional_resources_changed={additional_changed}")
            summary = (
                f"Updated '{cand_act.title}' ({meta['group_name']}, {_instructor_text(meta)}): "
                f"{prev_text} -> {new_text} ({'; '.join(detail_parts)})."
            )
            items.append(
                ScheduleDiffItem(
                    activity_id=act_id,
                    title=cand_act.title,
                    change_type="MODIFIED",
                    changed_fields=changed_fields,
                    day_time_changed=day_time_changed,
                    primary_resource_changed=primary_changed,
                    additional_resources_changed=additional_changed,
                    previous_assignment=base_assign,
                    new_assignment=cand_assign,
                    summary=summary,
                    **meta,
                )
            )
            modified_ids.append(act_id)
            # Only track placement moves separately when not explicitly marked as target_activity_id.
            if not is_target and placement_changed:
                moved_ids.append(act_id)
        elif placement_changed:
            prev_text = _format_assignment_text(base_assign, resources_by_id)
            new_text = _format_assignment_text(cand_assign, resources_by_id)
            is_affected = act_id in affected_set
            if affected_activity_ids is not None:
                move_label = "Moved affected" if is_affected else "Moved unaffected"
            else:
                move_label = "Moved"
            summary = (
                f"{move_label} '{cand_act.title}' ({meta['group_name']}, {_instructor_text(meta)}): "
                f"{prev_text} -> {new_text}."
            )
            items.append(
                ScheduleDiffItem(
                    activity_id=act_id,
                    title=cand_act.title,
                    change_type="MOVED",
                    day_time_changed=day_time_changed,
                    primary_resource_changed=primary_changed,
                    additional_resources_changed=additional_changed,
                    affected_by_disruption=is_affected,
                    previous_assignment=base_assign,
                    new_assignment=cand_assign,
                    summary=summary,
                    **meta,
                )
            )
            moved_ids.append(act_id)
        else:
            curr_text = _format_assignment_text(cand_assign, resources_by_id)
            items.append(
                ScheduleDiffItem(
                    activity_id=act_id,
                    title=cand_act.title,
                    change_type="UNCHANGED",
                    affected_by_disruption=act_id in affected_set,
                    previous_assignment=base_assign,
                    new_assignment=cand_assign,
                    summary=f"Unchanged: {curr_text}.",
                    **meta,
                )
            )
            unchanged_ids.append(act_id)

    return ScheduleDiffReport(
        items=items,
        added_activity_ids=added_ids,
        modified_activity_ids=modified_ids,
        moved_activity_ids=moved_ids,
        affected_activity_ids=sorted_affected,
        unchanged_activity_ids=unchanged_ids,
        removed_activity_ids=removed_ids,
    )
