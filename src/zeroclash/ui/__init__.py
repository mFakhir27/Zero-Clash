"""ZeroClash Streamlit UI package."""

from zeroclash.ui.exports import export_timetable_ics, export_timetable_xlsx
from zeroclash.ui.view_models import (
    DAY_DISPLAY_NAMES,
    QUICK_DEMO_PROMPTS,
    DayColumnView,
    DiagnosticSummary,
    QuickDemoPrompt,
    TimetableCardView,
    UIOperationOutcome,
    build_slot_options,
    build_timetable_grid,
    execute_ui_operation,
    export_printable_timetable_html,
    export_timetable_csv,
    format_activity_summary_table,
    format_history_rows,
    format_trace_badges,
    recover_pending_proposal,
    run_schedule_diagnostic,
)

__all__ = [
    "DAY_DISPLAY_NAMES",
    "QUICK_DEMO_PROMPTS",
    "DayColumnView",
    "DiagnosticSummary",
    "QuickDemoPrompt",
    "TimetableCardView",
    "UIOperationOutcome",
    "build_slot_options",
    "build_timetable_grid",
    "execute_ui_operation",
    "export_printable_timetable_html",
    "export_timetable_csv",
    "export_timetable_ics",
    "export_timetable_xlsx",
    "format_activity_summary_table",
    "format_history_rows",
    "format_trace_badges",
    "recover_pending_proposal",
    "run_schedule_diagnostic",
]
