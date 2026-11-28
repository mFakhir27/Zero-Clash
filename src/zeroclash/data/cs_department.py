"""Deterministic synthetic Pakistani BSCS Computer Science department dataset."""

from datetime import datetime
from zoneinfo import ZoneInfo

from zeroclash.domain import (
    Activity,
    Assignment,
    DayOfWeek,
    Group,
    Person,
    Resource,
    ResourceType,
    ScheduleState,
    SLOTS_PER_DAY,
    TimeWindow,
)

INSTITUTION_NAME = "Pakistani Institute of Computing & Emerging Sciences (Synthetic Demo)"
DEPARTMENT_NAME = "Department of Computer Science (BSCS)"
INSTITUTION_TIMEZONE = "Asia/Karachi"
KARACHI_TZ = ZoneInfo(INSTITUTION_TIMEZONE)
SEED_UPDATED_AT = datetime(2026, 11, 26, 9, 0, tzinfo=KARACHI_TZ)


def _department_operating_windows() -> list[TimeWindow]:
    """Return standard Mon-Fri operating hours (08:00-18:00) excluding Friday Jumma 13:00-14:30."""
    return [
        TimeWindow(day=DayOfWeek.MON, start_slot=0, end_slot=SLOTS_PER_DAY),
        TimeWindow(day=DayOfWeek.TUE, start_slot=0, end_slot=SLOTS_PER_DAY),
        TimeWindow(day=DayOfWeek.WED, start_slot=0, end_slot=SLOTS_PER_DAY),
        TimeWindow(day=DayOfWeek.THU, start_slot=0, end_slot=SLOTS_PER_DAY),
        # Friday excludes slots 10, 11, 12 (13:00-14:30 Jumma prayer break).
        TimeWindow(day=DayOfWeek.FRI, start_slot=0, end_slot=10),
        TimeWindow(day=DayOfWeek.FRI, start_slot=13, end_slot=SLOTS_PER_DAY),
    ]


def build_cs_department_seed() -> ScheduleState:
    """Build deterministic revision-1 seed schedule for the Pakistani BSCS CS department."""
    dept_windows = _department_operating_windows()
    regular_day_windows = [
        TimeWindow(day=DayOfWeek.MON, start_slot=0, end_slot=18),
        TimeWindow(day=DayOfWeek.TUE, start_slot=0, end_slot=18),
        TimeWindow(day=DayOfWeek.WED, start_slot=0, end_slot=18),
        TimeWindow(day=DayOfWeek.THU, start_slot=0, end_slot=18),
        TimeWindow(day=DayOfWeek.FRI, start_slot=0, end_slot=10),
        TimeWindow(day=DayOfWeek.FRI, start_slot=13, end_slot=18),
    ]
    kamran_windows = [
        TimeWindow(day=DayOfWeek.MON, start_slot=2, end_slot=SLOTS_PER_DAY),
        TimeWindow(day=DayOfWeek.TUE, start_slot=2, end_slot=SLOTS_PER_DAY),
        TimeWindow(day=DayOfWeek.WED, start_slot=2, end_slot=SLOTS_PER_DAY),
        TimeWindow(day=DayOfWeek.THU, start_slot=2, end_slot=SLOTS_PER_DAY),
        TimeWindow(day=DayOfWeek.FRI, start_slot=2, end_slot=10),
        TimeWindow(day=DayOfWeek.FRI, start_slot=13, end_slot=SLOTS_PER_DAY),
    ]

    people = [
        Person(
            id="inst_tariq",
            name="Dr. Tariq Mahmood",
            role="regular_faculty",
            availability=regular_day_windows,
            preferred_days=[DayOfWeek.MON, DayOfWeek.TUE, DayOfWeek.WED],
            preferred_windows=[
                TimeWindow(day=DayOfWeek.MON, start_slot=2, end_slot=10),
                TimeWindow(day=DayOfWeek.TUE, start_slot=2, end_slot=10),
            ],
        ),
        Person(
            id="inst_ayesha",
            name="Dr. Ayesha Siddiqui",
            role="regular_faculty",
            availability=regular_day_windows,
            preferred_days=[DayOfWeek.WED, DayOfWeek.THU],
            preferred_windows=[
                TimeWindow(day=DayOfWeek.WED, start_slot=2, end_slot=10),
                TimeWindow(day=DayOfWeek.THU, start_slot=2, end_slot=10),
            ],
        ),
        Person(
            id="inst_kamran",
            name="Prof. Kamran Qureshi",
            role="regular_faculty",
            availability=kamran_windows,
            preferred_days=[DayOfWeek.TUE, DayOfWeek.FRI],
            preferred_windows=[
                TimeWindow(day=DayOfWeek.TUE, start_slot=4, end_slot=12),
                TimeWindow(day=DayOfWeek.FRI, start_slot=4, end_slot=10),
            ],
        ),
        Person(
            id="inst_bilal",
            name="Engr. Bilal Raza",
            role="visiting_faculty",
            availability=[
                TimeWindow(day=DayOfWeek.MON, start_slot=0, end_slot=9),
                TimeWindow(day=DayOfWeek.WED, start_slot=0, end_slot=9),
            ],
            preferred_days=[DayOfWeek.MON, DayOfWeek.WED],
            preferred_windows=[
                TimeWindow(day=DayOfWeek.MON, start_slot=4, end_slot=9),
                TimeWindow(day=DayOfWeek.WED, start_slot=4, end_slot=9),
            ],
        ),
        Person(
            id="inst_sana",
            name="Ms. Sana Farooq",
            role="visiting_faculty",
            availability=[
                TimeWindow(day=DayOfWeek.TUE, start_slot=11, end_slot=19),
                TimeWindow(day=DayOfWeek.THU, start_slot=11, end_slot=19),
            ],
            preferred_days=[DayOfWeek.TUE, DayOfWeek.THU],
            preferred_windows=[
                TimeWindow(day=DayOfWeek.TUE, start_slot=12, end_slot=18),
                TimeWindow(day=DayOfWeek.THU, start_slot=12, end_slot=18),
            ],
        ),
    ]

    groups = [
        Group(
            id="grp_bscs_2a",
            name="BSCS-2A",
            size=65,
            availability=dept_windows,
        ),
        Group(
            id="grp_bscs_4a",
            name="BSCS-4A",
            size=45,
            availability=dept_windows,
        ),
        Group(
            id="grp_bscs_6a",
            name="BSCS-6A",
            size=24,
            availability=dept_windows,
        ),
    ]

    resources = [
        Resource(
            id="room_lh_101",
            name="LH-101",
            resource_type=ResourceType.LECTURE_HALL,
            capacity=80,
            operating_hours=dept_windows,
        ),
        Resource(
            id="room_lh_102",
            name="LH-102",
            resource_type=ResourceType.LECTURE_HALL,
            capacity=50,
            operating_hours=dept_windows,
        ),
        Resource(
            id="room_lab_a",
            name="LAB-A",
            resource_type=ResourceType.COMPUTER_LAB,
            capacity=35,
            operating_hours=dept_windows,
        ),
        Resource(
            id="room_lab_b",
            name="LAB-B",
            resource_type=ResourceType.COMPUTER_LAB,
            capacity=50,
            operating_hours=dept_windows,
        ),
        Resource(
            id="room_sem_201",
            name="SEM-201",
            resource_type=ResourceType.SEMINAR_ROOM,
            capacity=25,
            operating_hours=dept_windows,
        ),
        Resource(
            id="eq_proj_01",
            name="PROJ-01",
            resource_type=ResourceType.PROJECTOR,
            capacity=1,
            operating_hours=dept_windows,
        ),
    ]

    activities = [
        Activity(
            id="act_bscs2a_pf",
            title="Programming Fundamentals",
            person_id="inst_tariq",
            group_id="grp_bscs_2a",
            duration_slots=3,
            required_resource_type=ResourceType.LECTURE_HALL,
            preferred_days=[DayOfWeek.MON],
            preferred_start_slots=[2],
            preferred_resource_ids=["room_lh_101"],
        ),
        Activity(
            id="act_bscs2a_dld",
            title="Digital Logic Design",
            person_id="inst_bilal",
            group_id="grp_bscs_2a",
            duration_slots=3,
            required_resource_type=ResourceType.LECTURE_HALL,
            preferred_days=[DayOfWeek.MON],
            preferred_start_slots=[5],
            preferred_resource_ids=["room_lh_101"],
        ),
        Activity(
            id="act_bscs2a_calc",
            title="Calculus & Analytical Geometry",
            person_id="inst_ayesha",
            group_id="grp_bscs_2a",
            duration_slots=3,
            required_resource_type=ResourceType.LECTURE_HALL,
            preferred_days=[DayOfWeek.WED],
            preferred_start_slots=[2],
            preferred_resource_ids=["room_lh_101"],
        ),
        Activity(
            id="act_bscs4a_dsa",
            title="Data Structures & Algorithms",
            person_id="inst_tariq",
            group_id="grp_bscs_4a",
            duration_slots=3,
            required_resource_type=ResourceType.LECTURE_HALL,
            preferred_days=[DayOfWeek.TUE],
            preferred_start_slots=[2],
            preferred_resource_ids=["room_lh_102"],
        ),
        Activity(
            id="act_bscs4a_dsa_lab",
            title="Data Structures & Algorithms Lab",
            person_id="inst_kamran",
            group_id="grp_bscs_4a",
            duration_slots=4,
            required_resource_type=ResourceType.COMPUTER_LAB,
            preferred_days=[DayOfWeek.TUE],
            preferred_start_slots=[5],
            preferred_resource_ids=["room_lab_b"],
        ),
        Activity(
            id="act_bscs4a_db",
            title="Database Systems",
            person_id="inst_sana",
            group_id="grp_bscs_4a",
            duration_slots=3,
            required_resource_type=ResourceType.LECTURE_HALL,
            preferred_days=[DayOfWeek.THU],
            preferred_start_slots=[12],
            preferred_resource_ids=["room_lh_102"],
        ),
        Activity(
            id="act_bscs4a_os",
            title="Operating Systems",
            person_id="inst_kamran",
            group_id="grp_bscs_4a",
            duration_slots=3,
            required_resource_type=ResourceType.LECTURE_HALL,
            preferred_days=[DayOfWeek.FRI],
            preferred_start_slots=[4],
            preferred_resource_ids=["room_lh_102"],
        ),
        Activity(
            id="act_bscs6a_ai",
            title="Artificial Intelligence",
            person_id="inst_ayesha",
            group_id="grp_bscs_6a",
            duration_slots=3,
            required_resource_type=ResourceType.LECTURE_HALL,
            additional_resource_types=[ResourceType.PROJECTOR],
            preferred_days=[DayOfWeek.THU],
            preferred_start_slots=[2],
            preferred_resource_ids=["room_lh_102"],
            preferred_additional_resource_ids=["eq_proj_01"],
        ),
        Activity(
            id="act_bscs6a_cn_lab",
            title="Computer Networks Lab",
            person_id="inst_bilal",
            group_id="grp_bscs_6a",
            duration_slots=4,
            required_resource_type=ResourceType.COMPUTER_LAB,
            preferred_days=[DayOfWeek.WED],
            preferred_start_slots=[4],
            preferred_resource_ids=["room_lab_a"],
        ),
        Activity(
            id="act_bscs6a_fyp",
            title="Final Year Project Seminar",
            person_id="inst_sana",
            group_id="grp_bscs_6a",
            duration_slots=3,
            required_resource_type=ResourceType.SEMINAR_ROOM,
            preferred_days=[DayOfWeek.TUE],
            preferred_start_slots=[13],
            preferred_resource_ids=["room_sem_201"],
        ),
    ]

    assignments = [
        Assignment(
            activity_id="act_bscs2a_pf",
            day=DayOfWeek.MON,
            start_slot=2,
            end_slot=5,
            resource_id="room_lh_101",
        ),
        Assignment(
            activity_id="act_bscs2a_dld",
            day=DayOfWeek.MON,
            start_slot=5,
            end_slot=8,
            resource_id="room_lh_101",
        ),
        Assignment(
            activity_id="act_bscs2a_calc",
            day=DayOfWeek.WED,
            start_slot=2,
            end_slot=5,
            resource_id="room_lh_101",
        ),
        Assignment(
            activity_id="act_bscs4a_dsa",
            day=DayOfWeek.TUE,
            start_slot=2,
            end_slot=5,
            resource_id="room_lh_102",
        ),
        Assignment(
            activity_id="act_bscs4a_dsa_lab",
            day=DayOfWeek.TUE,
            start_slot=5,
            end_slot=9,
            resource_id="room_lab_b",
        ),
        Assignment(
            activity_id="act_bscs4a_db",
            day=DayOfWeek.THU,
            start_slot=12,
            end_slot=15,
            resource_id="room_lh_102",
        ),
        Assignment(
            activity_id="act_bscs4a_os",
            day=DayOfWeek.FRI,
            start_slot=4,
            end_slot=7,
            resource_id="room_lh_102",
        ),
        Assignment(
            activity_id="act_bscs6a_ai",
            day=DayOfWeek.THU,
            start_slot=2,
            end_slot=5,
            resource_id="room_lh_102",
            additional_resource_ids=["eq_proj_01"],
        ),
        Assignment(
            activity_id="act_bscs6a_cn_lab",
            day=DayOfWeek.WED,
            start_slot=4,
            end_slot=8,
            resource_id="room_lab_a",
        ),
        Assignment(
            activity_id="act_bscs6a_fyp",
            day=DayOfWeek.TUE,
            start_slot=13,
            end_slot=16,
            resource_id="room_sem_201",
        ),
    ]

    return ScheduleState(
        revision_number=1,
        timezone=INSTITUTION_TIMEZONE,
        people=people,
        groups=groups,
        resources=resources,
        activities=activities,
        assignments=assignments,
        updated_at=SEED_UPDATED_AT,
    )
