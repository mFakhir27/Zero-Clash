"""Pure Python standard-library iCalendar (.ics) and Excel (.xlsx) timetable exports.

Uses only Python built-ins (`datetime`, `io`, `re`, `xml.etree.ElementTree`, `zipfile`)
plus existing ZeroClash domain and service helpers. Never uses `openpyxl` or external
dependencies.
"""

from datetime import datetime, time, timedelta, timezone
import io
import re
from typing import Any
import xml.etree.ElementTree as ET
import zipfile
from zoneinfo import ZoneInfo

from zeroclash.domain import (
    DAY_OPENS_AT_MINUTES,
    DAY_ORDER,
    SLOT_MINUTES,
    Activity,
    DayOfWeek,
    Person,
    ScheduleState,
    activity_instructor_ids,
)
from zeroclash.services import format_slot_time

_ICS_BYDAY: dict[DayOfWeek, str] = {
    DayOfWeek.MON: "MO",
    DayOfWeek.TUE: "TU",
    DayOfWeek.WED: "WE",
    DayOfWeek.THU: "TH",
    DayOfWeek.FRI: "FR",
    DayOfWeek.SAT: "SA",
}

_DAY_NAMES: dict[DayOfWeek, str] = {
    DayOfWeek.MON: "Monday",
    DayOfWeek.TUE: "Tuesday",
    DayOfWeek.WED: "Wednesday",
    DayOfWeek.THU: "Thursday",
    DayOfWeek.FRI: "Friday",
    DayOfWeek.SAT: "Saturday",
}

_XML_ILLEGAL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
_NS_MAIN = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_NS_REL_DOC = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_NS_REL_PKG = "http://schemas.openxmlformats.org/package/2006/relationships"
_NS_CT = "http://schemas.openxmlformats.org/package/2006/content-types"


def _escape_ics_text(value: str) -> str:
    return (
        value.replace("\\", "\\\\")
        .replace(";", "\\;")
        .replace(",", "\\,")
        .replace("\r\n", "\\n")
        .replace("\n", "\\n")
    )


def _fold_ics_line(line: str) -> str:
    """Fold RFC 5545 content lines exceeding 75 octets."""
    encoded = line.encode("utf-8")
    if len(encoded) <= 75:
        return line
    chunks: list[str] = []
    current = ""
    limit = 75
    for ch in line:
        candidate = current + ch
        if len(candidate.encode("utf-8")) > limit:
            chunks.append(current)
            current = " " + ch
            limit = 75
        else:
            current = candidate
    if current:
        chunks.append(current)
    return "\r\n".join(chunks)


def _slot_to_local_datetime(anchor_date: Any, slot: int) -> datetime:
    total_minutes = DAY_OPENS_AT_MINUTES + slot * SLOT_MINUTES
    return datetime.combine(anchor_date, time(hour=total_minutes // 60, minute=total_minutes % 60))


def _instructor_summary(activity: Activity, people_by_id: dict[str, Person]) -> tuple[str, list[str]]:
    lead = people_by_id.get(activity.person_id)
    lead_name = lead.name if lead else activity.person_id
    co_names = [
        people_by_id[pid].name if pid in people_by_id else pid
        for pid in activity_instructor_ids(activity)
        if pid != activity.person_id
    ]
    return lead_name, co_names


def export_timetable_ics(state: ScheduleState) -> str:
    """Export the active scheduled timetable as a valid RFC 5545 iCalendar (.ics) string."""
    tz = ZoneInfo(state.timezone)
    local_updated = state.updated_at.astimezone(tz)
    anchor_monday = local_updated.date() - timedelta(days=local_updated.date().weekday())
    dtstamp = state.updated_at.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    people_by_id = {p.id: p for p in state.people}
    groups_by_id = {g.id: g for g in state.groups}
    resources_by_id = {r.id: r for r in state.resources}
    activities_by_id = {a.id: a for a in state.activities}
    day_rank = {day: idx for idx, day in enumerate(DAY_ORDER)}

    lines: list[str] = [
        "BEGIN:VCALENDAR",
        "VERSION:2.0",
        "PRODID:-//ZeroClash//Timetable Scheduler//EN",
        "CALSCALE:GREGORIAN",
        "METHOD:PUBLISH",
        f"X-WR-CALNAME:{_escape_ics_text(f'{state.profile.name} (Rev #{state.revision_number})')}",
        f"X-WR-TIMEZONE:{_escape_ics_text(state.timezone)}",
    ]

    sorted_assignments = sorted(
        state.assignments,
        key=lambda a: (day_rank.get(a.day, 99), a.start_slot, a.activity_id),
    )

    for assign in sorted_assignments:
        act = activities_by_id.get(assign.activity_id)
        if act is None:
            continue
        group = groups_by_id.get(act.group_id)
        group_name = group.name if group else act.group_id
        lead_name, co_names = _instructor_summary(act, people_by_id)
        prim = resources_by_id.get(assign.resource_id)
        room_name = prim.name if prim else assign.resource_id
        add_names = [
            resources_by_id[rid].name if rid in resources_by_id else rid
            for rid in assign.additional_resource_ids
        ]
        location = room_name + (f" ({', '.join(add_names)})" if add_names else "")
        teacher_label = lead_name + (f" + {', '.join(co_names)}" if co_names else "")

        event_date = anchor_monday + timedelta(days=DAY_ORDER.index(assign.day))
        dtstart = _slot_to_local_datetime(event_date, assign.start_slot).strftime("%Y%m%dT%H%M%S")
        dtend = _slot_to_local_datetime(event_date, assign.end_slot).strftime("%Y%m%dT%H%M%S")
        byday = _ICS_BYDAY[assign.day]

        description = (
            f"Instructor: {teacher_label}\n"
            f"Section: {group_name}\n"
            f"Room: {location}\n"
            f"Activity ID: {act.id}\n"
            f"Revision: {state.revision_number}"
        )
        lines.extend(
            [
                "BEGIN:VEVENT",
                f"UID:{act.id}-rev{state.revision_number}@zeroclash.local",
                f"DTSTAMP:{dtstamp}",
                f"DTSTART;TZID={state.timezone}:{dtstart}",
                f"DTEND;TZID={state.timezone}:{dtend}",
                f"RRULE:FREQ=WEEKLY;BYDAY={byday}",
                f"SUMMARY:{_escape_ics_text(f'{act.title} ({group_name})')}",
                f"LOCATION:{_escape_ics_text(location)}",
                f"DESCRIPTION:{_escape_ics_text(description)}",
                "END:VEVENT",
            ]
        )

    lines.append("END:VCALENDAR")
    return "\r\n".join(_fold_ics_line(line) for line in lines) + "\r\n"


def _col_letter(col_index_1based: int) -> str:
    result = ""
    n = col_index_1based
    while n > 0:
        n, rem = divmod(n - 1, 26)
        result = chr(65 + rem) + result
    return result


def _clean_xml_text(value: Any) -> str:
    return _XML_ILLEGAL_CHARS_RE.sub("", str(value))


def _build_sheet_xml(rows: list[list[Any]], *, header_row: bool = True) -> bytes:
    ET.register_namespace("", _NS_MAIN)
    worksheet = ET.Element(f"{{{_NS_MAIN}}}worksheet")
    sheet_data = ET.SubElement(worksheet, f"{{{_NS_MAIN}}}sheetData")

    for r_idx, row_values in enumerate(rows, start=1):
        row_el = ET.SubElement(sheet_data, f"{{{_NS_MAIN}}}row", {"r": str(r_idx)})
        style = "1" if (header_row and r_idx == 1) else "0"
        for c_idx, val in enumerate(row_values, start=1):
            coord = f"{_col_letter(c_idx)}{r_idx}"
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                cell_el = ET.SubElement(
                    row_el, f"{{{_NS_MAIN}}}c", {"r": coord, "s": style, "t": "n"}
                )
                v_el = ET.SubElement(cell_el, f"{{{_NS_MAIN}}}v")
                v_el.text = str(val)
            else:
                cell_el = ET.SubElement(
                    row_el, f"{{{_NS_MAIN}}}c", {"r": coord, "s": style, "t": "inlineStr"}
                )
                is_el = ET.SubElement(cell_el, f"{{{_NS_MAIN}}}is")
                t_el = ET.SubElement(is_el, f"{{{_NS_MAIN}}}t")
                text = _clean_xml_text("" if val is None else val)
                if text.startswith(" ") or text.endswith(" "):
                    t_el.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
                t_el.text = text

    return ET.tostring(worksheet, encoding="utf-8", xml_declaration=True)


def _build_styles_xml() -> bytes:
    xml_text = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<styleSheet xmlns="{_NS_MAIN}">
  <fonts count="2">
    <font><sz val="11"/><name val="Calibri"/></font>
    <font><b/><sz val="11"/><name val="Calibri"/></font>
  </fonts>
  <fills count="2">
    <fill><patternFill patternType="none"/></fill>
    <fill><patternFill patternType="gray125"/></fill>
  </fills>
  <borders count="1">
    <border><left/><right/><top/><bottom/><diagonal/></border>
  </borders>
  <cellStyleXfs count="1">
    <xf numFmtId="0" fontId="0" fillId="0" borderId="0"/>
  </cellStyleXfs>
  <cellXfs count="2">
    <xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>
    <xf numFmtId="0" fontId="1" fillId="0" borderId="0" xfId="0" applyFont="1"/>
  </cellXfs>
</styleSheet>
"""
    return xml_text.encode("utf-8")


def _build_content_types_xml(sheet_count: int) -> bytes:
    ET.register_namespace("", _NS_CT)
    types = ET.Element(f"{{{_NS_CT}}}Types")
    ET.SubElement(
        types,
        f"{{{_NS_CT}}}Default",
        {"Extension": "rels", "ContentType": "application/vnd.openxmlformats-package.relationships+xml"},
    )
    ET.SubElement(
        types,
        f"{{{_NS_CT}}}Default",
        {"Extension": "xml", "ContentType": "application/xml"},
    )
    ET.SubElement(
        types,
        f"{{{_NS_CT}}}Override",
        {
            "PartName": "/xl/workbook.xml",
            "ContentType": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml",
        },
    )
    ET.SubElement(
        types,
        f"{{{_NS_CT}}}Override",
        {
            "PartName": "/xl/styles.xml",
            "ContentType": "application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml",
        },
    )
    for idx in range(1, sheet_count + 1):
        ET.SubElement(
            types,
            f"{{{_NS_CT}}}Override",
            {
                "PartName": f"/xl/worksheets/sheet{idx}.xml",
                "ContentType": "application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml",
            },
        )
    return ET.tostring(types, encoding="utf-8", xml_declaration=True)


def _build_root_rels_xml() -> bytes:
    ET.register_namespace("", _NS_REL_PKG)
    rels = ET.Element(f"{{{_NS_REL_PKG}}}Relationships")
    ET.SubElement(
        rels,
        f"{{{_NS_REL_PKG}}}Relationship",
        {"Id": "rId1", "Type": f"{_NS_REL_DOC}/officeDocument", "Target": "xl/workbook.xml"},
    )
    return ET.tostring(rels, encoding="utf-8", xml_declaration=True)


def _build_workbook_xml(sheet_names: list[str]) -> bytes:
    ET.register_namespace("", _NS_MAIN)
    ET.register_namespace("r", _NS_REL_DOC)
    wb = ET.Element(f"{{{_NS_MAIN}}}workbook")
    sheets = ET.SubElement(wb, f"{{{_NS_MAIN}}}sheets")
    for idx, name in enumerate(sheet_names, start=1):
        safe_name = _clean_xml_text(name)[:31] or f"Sheet{idx}"
        ET.SubElement(
            sheets,
            f"{{{_NS_MAIN}}}sheet",
            {"name": safe_name, "sheetId": str(idx), f"{{{_NS_REL_DOC}}}id": f"rId{idx}"},
        )
    return ET.tostring(wb, encoding="utf-8", xml_declaration=True)


def _build_workbook_rels_xml(sheet_count: int) -> bytes:
    ET.register_namespace("", _NS_REL_PKG)
    rels = ET.Element(f"{{{_NS_REL_PKG}}}Relationships")
    for idx in range(1, sheet_count + 1):
        ET.SubElement(
            rels,
            f"{{{_NS_REL_PKG}}}Relationship",
            {
                "Id": f"rId{idx}",
                "Type": f"{_NS_REL_DOC}/worksheet",
                "Target": f"worksheets/sheet{idx}.xml",
            },
        )
    ET.SubElement(
        rels,
        f"{{{_NS_REL_PKG}}}Relationship",
        {
            "Id": f"rId{sheet_count + 1}",
            "Type": f"{_NS_REL_DOC}/styles",
            "Target": "styles.xml",
        },
    )
    return ET.tostring(rels, encoding="utf-8", xml_declaration=True)


def export_timetable_xlsx(state: ScheduleState) -> bytes:
    """Build a valid OpenXML Excel (.xlsx) workbook using Python's built-in zipfile and xml."""
    people_by_id = {p.id: p for p in state.people}
    groups_by_id = {g.id: g for g in state.groups}
    resources_by_id = {r.id: r for r in state.resources}
    activities_by_id = {a.id: a for a in state.activities}
    day_rank = {day: idx for idx, day in enumerate(DAY_ORDER)}

    timetable_rows: list[list[Any]] = [
        [
            "Revision",
            "Status",
            "Day",
            "Start Time",
            "End Time",
            "Duration (min)",
            "Activity ID",
            "Title",
            "Section",
            "Students",
            "Instructor",
            "Co-Instructors",
            "Room",
            "Capacity",
            "Equipment",
        ]
    ]

    sorted_assignments = sorted(
        state.assignments,
        key=lambda a: (day_rank.get(a.day, 99), a.start_slot, a.activity_id),
    )
    assigned_ids: set[str] = set()
    for assign in sorted_assignments:
        assigned_ids.add(assign.activity_id)
        act = activities_by_id.get(assign.activity_id)
        group = groups_by_id.get(act.group_id) if act else None
        lead_name, co_names = (
            _instructor_summary(act, people_by_id) if act else ("", [])
        )
        prim = resources_by_id.get(assign.resource_id)
        add_names = [
            resources_by_id[rid].name if rid in resources_by_id else rid
            for rid in assign.additional_resource_ids
        ]
        dur_slots = act.duration_slots if act else (assign.end_slot - assign.start_slot)
        timetable_rows.append(
            [
                state.revision_number,
                "SCHEDULED",
                assign.day.value,
                format_slot_time(assign.start_slot),
                format_slot_time(assign.end_slot),
                dur_slots * SLOT_MINUTES,
                assign.activity_id,
                act.title if act else assign.activity_id,
                group.name if group else (act.group_id if act else ""),
                group.size if group else "",
                lead_name,
                ", ".join(co_names),
                prim.name if prim else assign.resource_id,
                prim.capacity if prim else "",
                ", ".join(add_names),
            ]
        )

    for act in state.activities:
        if act.id in assigned_ids:
            continue
        group = groups_by_id.get(act.group_id)
        lead_name, co_names = _instructor_summary(act, people_by_id)
        timetable_rows.append(
            [
                state.revision_number,
                "UNSCHEDULED",
                "",
                "",
                "",
                act.duration_slots * SLOT_MINUTES,
                act.id,
                act.title,
                group.name if group else act.group_id,
                group.size if group else "",
                lead_name,
                ", ".join(co_names),
                "",
                "",
                "",
            ]
        )

    weekly_rows: list[list[Any]] = [
        ["Day", "Time Range", "Entry Type", "Title", "Section", "Instructor", "Room"]
    ]
    for day in state.profile.working_days:
        day_entries: list[tuple[int, list[Any]]] = []
        for assign in sorted_assignments:
            if assign.day != day:
                continue
            act = activities_by_id.get(assign.activity_id)
            group = groups_by_id.get(act.group_id) if act else None
            lead_name, co_names = (
                _instructor_summary(act, people_by_id) if act else ("", [])
            )
            prim = resources_by_id.get(assign.resource_id)
            day_entries.append(
                (
                    assign.start_slot,
                    [
                        _DAY_NAMES.get(day, day.value),
                        f"{format_slot_time(assign.start_slot)}-{format_slot_time(assign.end_slot)}",
                        "Class",
                        act.title if act else assign.activity_id,
                        group.name if group else (act.group_id if act else ""),
                        lead_name + (f" + {', '.join(co_names)}" if co_names else ""),
                        prim.name if prim else assign.resource_id,
                    ],
                )
            )
        for brk in state.profile.breaks:
            if brk.day == day:
                day_entries.append(
                    (
                        brk.start_slot,
                        [
                            _DAY_NAMES.get(day, day.value),
                            brk.clock_label(),
                            "Break",
                            brk.name,
                            "All Sections",
                            "",
                            "",
                        ],
                    )
                )
        day_entries.sort(key=lambda item: item[0])
        for _, row in day_entries:
            weekly_rows.append(row)

    sheets = [
        ("Timetable", _build_sheet_xml(timetable_rows)),
        ("Weekly Schedule", _build_sheet_xml(weekly_rows)),
    ]

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", _build_content_types_xml(len(sheets)))
        zf.writestr("_rels/.rels", _build_root_rels_xml())
        zf.writestr("xl/workbook.xml", _build_workbook_xml([name for name, _ in sheets]))
        zf.writestr("xl/_rels/workbook.xml.rels", _build_workbook_rels_xml(len(sheets)))
        zf.writestr("xl/styles.xml", _build_styles_xml())
        for idx, (_, sheet_xml) in enumerate(sheets, start=1):
            zf.writestr(f"xl/worksheets/sheet{idx}.xml", sheet_xml)

    return buf.getvalue()
