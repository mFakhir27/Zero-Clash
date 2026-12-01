"""Institution onboarding: starter cards, tab navigation, and setup step progress.

The starters only prepare a draft, except the university demo, which asks for
confirmation and saves a backup before it replaces the active workspace.
"""

import html
from typing import Any

import streamlit as st

from zeroclash.data import build_cs_department_seed
from zeroclash.domain import JUMMA_BREAK_NAME, InstitutionType, ScheduleState
from zeroclash.repository import LocalJsonRepository
from zeroclash.ui import workspace_draft as wd
from zeroclash.ui.state import sync_pending_proposal
from zeroclash.ui.view_models import is_demo_workspace

MAIN_TABS_KEY = "zc_main_tabs"
SETUP_TABS_KEY = "zc_setup_tabs"
MAIN_TABS: tuple[str, ...] = ("Overview", "Setup", "Timetable", "Operations")
SETUP_STEPS: tuple[str, ...] = (
    "1. Institution",
    "2. Sections",
    "3. Teachers, Rooms & Subjects",
    "4. Review & Create",
)

_PROFILE_FORM_DEFAULTS: dict[str, Any] = {
    "zc_inst_type": InstitutionType.COLLEGE.value,
    "zc_inst_name": "",
    "zc_inst_tz": "Asia/Karachi",
    "zc_inst_days": ["MON", "TUE", "WED", "THU", "FRI"],
    "zc_inst_open": 0,
    "zc_inst_close": 20,
    "zc_inst_period": 2,
    "zc_inst_jummah": True,
    "zc_break_name": "",
    "zc_break_days": [],
    "zc_break_from": 8,
    "zc_break_to": 9,
}
# Inputs of steps 2 and 3 that must not carry over into a different draft.
_ENTRY_TEXT_KEYS: tuple[str, ...] = (
    "zc_grp_dept",
    "zc_grp_prog_text",
    "zc_grp_prog_custom",
    "zc_grp_level_custom",
    "zc_grp_section_custom",
    "zc_grp_name",
    "zc_ins_name",
    "zc_res_name",
    "zc_sub_name",
)
_ENTRY_LIST_KEYS: tuple[str, ...] = (
    "zc_grp_av_days",
    "zc_ins_av_days",
    "zc_res_av_days",
    "zc_sub_groups",
    "zc_sub_leads",
    "zc_sub_co",
    "zc_sub_equip",
)


def init_profile_form_defaults() -> None:
    """Give the profile form its defaults through session state, so drafts can reset it."""
    for key, value in _PROFILE_FORM_DEFAULTS.items():
        st.session_state.setdefault(key, list(value) if isinstance(value, list) else value)


def sync_profile_form(profile: dict[str, Any] | None) -> None:
    """Make the profile form show the drafted profile, or blank defaults without one.

    Must run before the form is drawn in the current script run.
    """
    values = {
        key: list(value) if isinstance(value, list) else value
        for key, value in _PROFILE_FORM_DEFAULTS.items()
    }
    if profile:
        values.update(
            {
                "zc_inst_type": profile["institution_type"],
                "zc_inst_name": profile["name"],
                "zc_inst_tz": profile["timezone"],
                "zc_inst_days": list(profile["working_days"]),
                "zc_inst_open": profile["day_start_slot"],
                "zc_inst_close": profile["day_end_slot"],
                "zc_inst_period": profile["default_period_slots"],
                "zc_inst_jummah": any(
                    b["name"] == JUMMA_BREAK_NAME for b in profile["breaks"]
                ),
            }
        )
        custom = [b for b in profile["breaks"] if b["name"] != JUMMA_BREAK_NAME]
        if custom:
            first = custom[0]
            values.update(
                {
                    "zc_break_name": first["name"],
                    "zc_break_days": [
                        b["day"] for b in custom if b["name"] == first["name"]
                    ],
                    "zc_break_from": first["start_slot"],
                    "zc_break_to": first["end_slot"],
                }
            )
    for key, value in values.items():
        st.session_state[key] = value


def _replace_draft(draft: dict[str, Any]) -> None:
    """Swap in a new draft and drop every input and confirmation tied to the old one."""
    st.session_state["zc_workspace_draft"] = draft
    sync_profile_form(draft["profile"])
    for key in _ENTRY_TEXT_KEYS:
        st.session_state[key] = ""
    for key in _ENTRY_LIST_KEYS:
        st.session_state[key] = []
    for collection in wd.DRAFT_COLLECTIONS:
        st.session_state.pop(f"zc_remove_{collection}", None)
    # A new draft always needs a fresh replacement confirmation.
    st.session_state["zc_confirm_replace_workspace"] = False
    st.session_state["zc_confirm_sample_university"] = False


# Button callbacks. They run before the script, which is the only point where
# Streamlit allows the open tab and already-drawn inputs to be changed.


def start_blank_institution() -> None:
    """Open Setup step 1 with a fresh blank draft. The active workspace is untouched."""
    _replace_draft(wd.empty_draft())
    st.session_state[MAIN_TABS_KEY] = "Setup"
    st.session_state[SETUP_TABS_KEY] = SETUP_STEPS[0]
    st.session_state["zc_status_banner"] = (
        "info",
        "Started a blank draft for your new institution. The active workspace is "
        "unchanged until you create the new one in step 4.",
    )


def load_sample_college_draft() -> None:
    """Pre-fill the six-day sample college as a draft and open the review step."""
    _replace_draft(wd.sample_college_draft())
    st.session_state[MAIN_TABS_KEY] = "Setup"
    st.session_state[SETUP_TABS_KEY] = SETUP_STEPS[3]
    st.session_state["zc_status_banner"] = (
        "info",
        f"Loaded the sample college '{wd.SAMPLE_COLLEGE_NAME}' as a draft. The active "
        "workspace is unchanged. Review it, then create it in step 4.",
    )


def _request_sample_university() -> None:
    st.session_state["zc_confirm_sample_university"] = True


def _cancel_sample_university() -> None:
    st.session_state["zc_confirm_sample_university"] = False


def _confirm_sample_university() -> None:
    """Back up the active workspace, then load the built-in BSCS demo."""
    repo: LocalJsonRepository = st.session_state["zc_repository"]
    # reset_to_seed saves its own backup only when another institution is active, so
    # an edited copy of the demo is backed up here.
    if is_demo_workspace(repo.get_active_schedule()):
        repo.backup_store()
    state = repo.reset_to_seed(build_cs_department_seed(), actor="human")
    st.session_state["zc_confirm_sample_university"] = False
    st.session_state["zc_confirm_replace_workspace"] = False
    st.session_state["zc_pending_proposal_id"] = None
    st.session_state["zc_last_diagnostic"] = None
    st.session_state["zc_last_turn_result"] = None
    st.session_state["zc_recovery_plan"] = None
    sync_pending_proposal()
    st.session_state[MAIN_TABS_KEY] = "Timetable"
    st.session_state["zc_status_banner"] = (
        "success",
        f"Loaded the sample university demo ({len(state.assignments)}/"
        f"{len(state.activities)} classes scheduled). The previous workspace was backed "
        "up to a file first.",
    )


def render_starter_row(active_state: ScheduleState) -> None:
    """Three cards at the top of Setup: blank institution, sample college, sample university."""
    st.markdown("#### Start here")
    blank, college, university = st.columns(3)
    with blank:
        with st.container(border=True, key="zc_card_start_blank"):
            st.markdown("**Your own institution**")
            st.caption(
                "A new college or university from scratch, in four steps. Your active "
                "workspace stays as it is until step 4."
            )
            st.button(
                "Create Blank Institution (College / University)",
                key="btn_new_draft",
                type="primary",
                width="stretch",
                on_click=start_blank_institution,
            )
    with college:
        with st.container(border=True, key="zc_card_start_college"):
            st.markdown("**Try a college**")
            st.caption(
                f"Pre-fills '{wd.SAMPLE_COLLEGE_NAME}', a made-up six-day intermediate "
                "college, as a draft you can review and create."
            )
            st.button(
                "Load Sample College (6-Day Intermediate)",
                key="btn_load_sample_college",
                width="stretch",
                on_click=load_sample_college_draft,
            )
    with university:
        with st.container(border=True, key="zc_card_start_university"):
            st.markdown("**Try a university**")
            st.caption(
                "Loads the built-in five-day BSCS demo as the active workspace, after "
                "you confirm."
            )
            if not st.session_state.get("zc_confirm_sample_university", False):
                st.button(
                    "Load Sample University (5-Day BSCS)",
                    key="btn_load_sample_university",
                    width="stretch",
                    on_click=_request_sample_university,
                )
            else:
                st.warning(
                    f"Replace the active workspace '{active_state.profile.name}' with "
                    "the BSCS demo? A backup file is saved first, and pending changes "
                    "become stale."
                )
                yes, no = st.columns(2)
                with yes:
                    st.button(
                        "Back Up & Load",
                        key="btn_confirm_sample_university",
                        type="primary",
                        width="stretch",
                        on_click=_confirm_sample_university,
                    )
                with no:
                    st.button(
                        "Keep Current",
                        key="btn_cancel_sample_university",
                        width="stretch",
                        on_click=_cancel_sample_university,
                    )


def setup_step_states(draft: dict[str, Any]) -> list[bool]:
    """Return completion of the four setup steps; the last means ready to create."""
    return [
        bool(draft["profile"]),
        bool(draft["groups"]),
        all(draft[key] for key in ("instructors", "resources", "subjects")),
        not wd.missing_information(draft),
    ]


def render_step_progress_html(draft: dict[str, Any], current_step: str) -> str:
    """Build the wizard progress strip as one HTML block."""
    parts: list[str] = []
    for index, (label, done) in enumerate(zip(SETUP_STEPS, setup_step_states(draft))):
        classes = "zc-step"
        if done:
            classes += " zc-step-done"
        if label == current_step:
            classes += " zc-step-current"
        status = ("Ready" if index == 3 else "Done") if done else "To do"
        parts.append(
            f'<div class="{classes}"><span class="zc-step-label">{html.escape(label)}</span>'
            f'<span class="zc-step-status">{status}</span></div>'
        )
    return f'<div class="zc-steps">{"".join(parts)}</div>'
