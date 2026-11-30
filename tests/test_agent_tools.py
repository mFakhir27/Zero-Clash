"""Tests for Phase 9 approved agent tool definitions, safety, and SchedulerService integration."""

import json
from pathlib import Path

from google.genai import types as genai_types
from google.genai._gaos.types.interactions import CreateModelInteraction, Function as InteractionFunction
import pytest

from zeroclash.agent import (
    APPROVED_TOOL_NAMES,
    FORBIDDEN_MUTATION_TOOL_NAMES,
    AgentToolExecutor,
    build_tool_declarations,
    check_client_readiness,
    sanitize_for_trace,
)
from zeroclash.agent.tools import validate_tool_parameter_schema
from zeroclash.config import Settings
from zeroclash.data import build_cs_department_seed
from zeroclash.domain import (
    AddActivityRequest,
    DayOfWeek,
    ProposalStatus,
    RepairScheduleRequest,
    ResourceType,
    UpdateActivityRequest,
)
from zeroclash.repository import LocalJsonRepository
from zeroclash.services import SchedulerService


def _make_executor(
    tmp_path: Path,
    *,
    execution_mode: str = "autonomous",
    max_mutations_per_turn: int = 4,
) -> tuple[LocalJsonRepository, SchedulerService, AgentToolExecutor]:
    repo = LocalJsonRepository(tmp_path / "schedule_store.json")
    repo.initialize_if_empty(build_cs_department_seed())
    service = SchedulerService(repository=repo)
    return repo, service, AgentToolExecutor(
        scheduler_service=service,
        execution_mode=execution_mode,  # type: ignore[arg-type]
        max_mutations_per_turn=max_mutations_per_turn,
    )


def test_tool_declarations_allowlist_forbid_approval_and_validate_with_sdk() -> None:
    """Scenarios 1 & 3: Only the approved tools exist (4 incremental, 1 complete
    generation, 1 institution read, 1 workspace creation, 1 recovery planner), no
    commit/approval tools exist, and the SDK accepts every declaration."""
    tools = build_tool_declarations()
    names = [t["name"] for t in tools]

    assert tuple(names) == APPROVED_TOOL_NAMES
    assert len(tools) == len(APPROVED_TOOL_NAMES)
    assert names[:4] == [
        "get_schedule_overview",
        "propose_add",
        "propose_update",
        "propose_repair",
    ]
    assert names[4] == "generate_full_timetable"
    assert names[5:] == [
        "get_institution_profile",
        "create_institution_workspace",
        "propose_recovery_alternatives",
    ]
    assert set(names).isdisjoint(FORBIDDEN_MUTATION_TOOL_NAMES)

    for tool in tools:
        validated = InteractionFunction.model_validate(tool)
        assert validated.name in APPROVED_TOOL_NAMES

    for model_name in ("gemini-4-hydrogen", "gemini-3.8-flash"):
        req_model = CreateModelInteraction.model_validate(
            {
                "model": model_name,
                "input": "Show the CS department schedule.",
                "tools": tools,
            }
        )
        assert req_model.model == model_name
        assert len(req_model.tools or []) == len(APPROVED_TOOL_NAMES)


def test_unknown_forbidden_malformed_and_unexpected_args_rejected(tmp_path: Path) -> None:
    """Scenarios 2, 4, 5, 6, 7, 8: Reject unknown/forbidden tools, unexpected fields, bad JSON args, missing IDs."""
    repo, _, executor = _make_executor(tmp_path)
    baseline = repo.get_active_schedule()

    for forbidden in ("approve_proposal", "reject_proposal", "commit_proposal", "update_active_schedule", "exec"):
        outcome = executor.execute_tool(forbidden, {"proposal_id": "prop_1"}, call_id=f"c_{forbidden}")
        assert outcome.payload["ok"] is False
        assert outcome.payload["error_type"] == "UnknownOrForbiddenToolError"
        assert outcome.created_proposal is None

    # Non-object arguments rejected.
    bad_shape = executor.execute_tool("propose_add", "not a dict", call_id="c_str")
    assert bad_shape.payload["ok"] is False
    assert bad_shape.payload["error_type"] == "ValidationError"

    # Unexpected extra fields rejected for overview, ADD, UPDATE, and REPAIR.
    bad_overview = executor.execute_tool("get_schedule_overview", {"extra": 1}, call_id="c_ov")
    assert bad_overview.payload["ok"] is False
    assert "Unexpected argument" in bad_overview.payload["error"]

    bad_add = executor.execute_tool(
        "propose_add",
        {
            "title": "Deep Learning",
            "person_id": "inst_tariq",
            "group_id": "grp_bscs_6a",
            "duration_slots": 3,
            "required_resource_type": "lecture_hall",
            "unexpected_flag": True,
        },
        call_id="c_add_extra",
    )
    assert bad_add.payload["ok"] is False
    assert bad_add.payload["error_type"] == "ValidationError"

    bad_update = executor.execute_tool(
        "propose_update",
        {"activity_id": "act_bscs4a_os", "title": "  ", "bad": 1},
        call_id="c_upd_bad",
    )
    assert bad_update.payload["ok"] is False
    assert bad_update.payload["error_type"] == "ValidationError"

    bad_repair = executor.execute_tool(
        "propose_repair",
        {"reason": "Empty disruption"},
        call_id="c_rep_empty",
    )
    assert bad_repair.payload["ok"] is False
    assert bad_repair.payload["error_type"] == "ValidationError"

    # Nonexistent IDs fail via service validation without creating proposals.
    missing_inst = executor.execute_tool(
        "propose_add",
        {
            "title": "Deep Learning",
            "person_id": "inst_ghost",
            "group_id": "grp_bscs_6a",
            "duration_slots": 3,
            "required_resource_type": "lecture_hall",
        },
        call_id="c_add_ghost",
    )
    assert missing_inst.payload["ok"] is False
    assert missing_inst.payload["proposal_created"] is False
    assert missing_inst.payload["error_type"] == "EntityNotFoundError"
    assert repo.get_active_schedule() == baseline


def test_get_schedule_overview_readonly_json_and_secret_free(tmp_path: Path) -> None:
    """Scenarios 9 & 10: get_schedule_overview returns real IDs, serializes to JSON, and never mutates state."""
    repo, _, executor = _make_executor(tmp_path)
    before = repo.get_active_schedule()

    outcome = executor.execute_tool("get_schedule_overview", {}, call_id="c_overview")
    assert outcome.payload["ok"] is True
    assert outcome.created_proposal is None
    serialized = json.dumps(outcome.payload)
    assert "inst_tariq" in serialized
    assert "grp_bscs_4a" in serialized
    assert "room_lh_102" in serialized
    assert "act_bscs6a_ai" in serialized
    assert "AIza" not in serialized
    assert "gemini_api_key" not in serialized.lower()
    assert repo.get_active_schedule() == before

    redacted = sanitize_for_trace({"gemini_api_key": "secret123", "thought_signature": "abc", "nested": {"title": "OS"}})
    assert redacted["gemini_api_key"] == "[REDACTED]"
    assert redacted["thought_signature"] == "[REDACTED]"
    assert redacted["nested"]["title"] == "OS"


def test_tools_call_real_scheduler_service_and_prevent_duplicate_proposals_per_turn(
    tmp_path: Path,
) -> None:
    """Scenarios 11-16: Approval-mode ADD/UPDATE/REPAIR tools create PENDING proposals without committing, and enforce 1/turn."""
    # ADD integration + single-proposal-per-turn guard after failed retry recovery.
    repo_add, _, exec_add = _make_executor(tmp_path / "add", execution_mode="approval")
    exec_add.start_new_turn()

    # Failed validation attempt does NOT lock out a valid retry in the same turn.
    failed_try = exec_add.execute_tool(
        "propose_add",
        {
            "title": "Invalid Ghost Class",
            "person_id": "inst_unknown",
            "group_id": "grp_bscs_4a",
            "duration_slots": 3,
            "required_resource_type": "lecture_hall",
        },
        call_id="c_fail",
    )
    assert failed_try.payload["ok"] is False
    assert exec_add.created_proposal_in_turn is None

    ok_add = exec_add.execute_tool(
        "propose_add",
        {
            "title": "Machine Learning",
            "person_id": "inst_tariq",
            "group_id": "grp_bscs_4a",
            "duration_slots": 3,
            "required_resource_type": ResourceType.LECTURE_HALL.value,
            "additional_resource_types": [ResourceType.PROJECTOR.value],
            "preferred_days": [DayOfWeek.TUE.value],
            "preferred_start_slots": [2],
        },
        call_id="c_add_ok",
    )
    assert ok_add.payload["ok"] is True
    assert ok_add.payload["proposal_created"] is True
    assert ok_add.payload["proposal_status"] == ProposalStatus.PENDING.value
    assert ok_add.payload["solver_status"] == "OPTIMAL"
    assert ok_add.payload["validation_passed"] is True
    assert ok_add.payload["activities_added"] == 1
    assert ok_add.payload["moved_existing_count"] == 0
    assert exec_add.created_proposal_in_turn is not None
    assert repo_add.get_active_schedule().revision_number == 1

    # Attempting a second proposal creation in the same turn is rejected.
    dup = exec_add.execute_tool(
        "propose_update",
        {"activity_id": "act_bscs4a_os", "title": "OS II"},
        call_id="c_dup",
    )
    assert dup.payload["ok"] is False
    assert dup.payload["error_type"] == "DuplicateProposalError"
    assert ok_add.payload["proposal_id"] in dup.payload["error"]

    # UPDATE integration (approval mode).
    repo_upd, _, exec_upd = _make_executor(tmp_path / "update", execution_mode="approval")
    exec_upd.start_new_turn()
    ok_upd = exec_upd.execute_tool(
        "propose_update",
        {
            "activity_id": "act_bscs4a_db",
            "preferred_resource_ids": ["room_lh_101"],
            "allow_move_others": False,
        },
        call_id="c_upd",
    )
    assert ok_upd.payload["ok"] is True
    assert ok_upd.payload["proposal_status"] == ProposalStatus.PENDING.value
    assert ok_upd.payload["solver_status"] == "OPTIMAL"
    assert ok_upd.payload["validation_passed"] is True
    assert ok_upd.payload["updated_activity"]["activity_id"] == "act_bscs4a_db"
    assert ok_upd.payload["moved_unrelated_count"] == 0
    assert repo_upd.get_active_schedule().revision_number == 1

    # REPAIR integration (affected disruption + NO_CHANGES_NEEDED honesty, approval mode).
    repo_rep, _, exec_rep = _make_executor(tmp_path / "repair", execution_mode="approval")
    exec_rep.start_new_turn()

    no_impact = exec_rep.execute_tool(
        "propose_repair",
        {
            "reason": "PROJ-01 early Monday maintenance",
            "unavailable_resources": [
                {
                    "entity_id": "eq_proj_01",
                    "windows": [{"day": "MON", "start_slot": 0, "end_slot": 4}],
                }
            ],
        },
        call_id="c_ncn",
    )
    assert no_impact.payload["ok"] is True
    assert no_impact.payload["proposal_created"] is False
    assert no_impact.payload["solver_status"] == "NO_CHANGES_NEEDED"
    assert exec_rep.created_proposal_in_turn is None

    ok_rep = exec_rep.execute_tool(
        "propose_repair",
        {
            "reason": "Sir Bilal unavailable Wednesday",
            "unavailable_people": [
                {
                    "entity_id": "inst_bilal",
                    "windows": [{"day": "WED", "start_slot": 0, "end_slot": 9}],
                }
            ],
            "allow_move_others": False,
        },
        call_id="c_rep",
    )
    assert ok_rep.payload["ok"] is True
    assert ok_rep.payload["proposal_created"] is True
    assert ok_rep.payload["proposal_status"] == ProposalStatus.PENDING.value
    assert ok_rep.payload["detected_affected_activity_ids"] == ["act_bscs6a_cn_lab"]
    assert ok_rep.payload["moved_affected_activity_ids"] == ["act_bscs6a_cn_lab"]
    assert ok_rep.payload["moved_unaffected_count"] == 0
    assert repo_rep.get_active_schedule().revision_number == 1


# ---------------------------------------------------------------------------
# Regression tests: schema correctness for Gemini Interactions API
# ---------------------------------------------------------------------------


def _recursive_required_vs_properties(schema: dict, path: str = "") -> list[str]:
    """Walk a JSON Schema tree and report every ``required`` field missing from ``properties``."""
    errors: list[str] = []
    if not isinstance(schema, dict):
        return errors
    required = schema.get("required", [])
    properties = set(schema.get("properties", {}).keys())
    for field in required:
        if field not in properties:
            errors.append(f'{path}: required field "{field}" not in properties')
    for prop_name, prop_schema in schema.get("properties", {}).items():
        errors.extend(_recursive_required_vs_properties(prop_schema, f"{path}.{prop_name}"))
    if isinstance(schema.get("items"), dict):
        errors.extend(_recursive_required_vs_properties(schema["items"], f"{path}[items]"))
    return errors


def test_regression_propose_add_title_in_properties() -> None:
    """Regression: Gemini HTTP 400 'required field title not defined in properties'.

    The original bug in ``_inline_json_schema_node`` stripped the property named
    ``title`` because the cleanup loop also strips the JSON Schema metadata key
    ``title``.  Verify that the property named ``title`` is preserved for both
    ``propose_add`` and ``propose_update`` schemas.
    """
    tools = {t["name"]: t for t in build_tool_declarations()}

    # propose_add: 'title' must be in both properties and required
    add_params = tools["propose_add"]["parameters"]
    assert "title" in add_params["properties"], (
        "propose_add schema lost the 'title' property — the original Gemini HTTP 400 bug"
    )
    assert "title" in add_params.get("required", []), (
        "propose_add schema must list 'title' as required"
    )
    assert add_params["properties"]["title"]["type"] == "string"

    # propose_update: 'title' must be in properties (optional field)
    upd_params = tools["propose_update"]["parameters"]
    assert "title" in upd_params["properties"], (
        "propose_update schema lost the 'title' property"
    )


def test_all_tool_schemas_required_fields_exist_in_properties_recursively() -> None:
    """Every ``required`` field across all 4 tool schemas must appear in ``properties``, recursively."""
    for tool in build_tool_declarations():
        errors = _recursive_required_vs_properties(tool["parameters"], tool["name"])
        assert errors == [], (
            f"Schema integrity failures in '{tool['name']}':\n" + "\n".join(errors)
        )


def test_tool_schemas_contain_no_ref_or_defs() -> None:
    """After inlining, no ``$ref`` or ``$defs`` keys may survive in any tool schema."""

    def find_refs(obj: object, path: str = "") -> list[str]:
        hits: list[str] = []
        if isinstance(obj, dict):
            for key, val in obj.items():
                if key in ("$ref", "$defs"):
                    hits.append(f"{path}.{key}")
                hits.extend(find_refs(val, f"{path}.{key}"))
        elif isinstance(obj, list):
            for i, item in enumerate(obj):
                hits.extend(find_refs(item, f"{path}[{i}]"))
        return hits

    for tool in build_tool_declarations():
        hits = find_refs(tool["parameters"], tool["name"])
        assert hits == [], f"Unresolved $ref/$defs in '{tool['name']}': {hits}"


def test_tool_schemas_json_serializable() -> None:
    """All 4 tool declarations must be fully JSON-serializable (no Pydantic objects or enums)."""
    for tool in build_tool_declarations():
        serialized = json.dumps(tool)
        assert isinstance(serialized, str)
        roundtrip = json.loads(serialized)
        assert roundtrip["name"] == tool["name"]


def test_nested_repair_schemas_have_required_properties() -> None:
    """RepairScheduleRequest has nested EntityUnavailability -> TimeWindow; verify deep integrity."""
    tools = {t["name"]: t for t in build_tool_declarations()}
    repair_params = tools["propose_repair"]["parameters"]

    for list_field in ("unavailable_people", "unavailable_resources", "unavailable_groups"):
        assert list_field in repair_params["properties"]
        entity_schema = repair_params["properties"][list_field]["items"]
        assert "entity_id" in entity_schema["properties"]
        assert "windows" in entity_schema["properties"]
        assert "entity_id" in entity_schema["required"]
        assert "windows" in entity_schema["required"]

        window_schema = entity_schema["properties"]["windows"]["items"]
        assert "day" in window_schema["properties"]
        assert "start_slot" in window_schema["properties"]
        assert "end_slot" in window_schema["properties"]
        assert set(window_schema["required"]) == {"day", "start_slot", "end_slot"}
        assert window_schema["properties"]["start_slot"]["minimum"] == 0
        assert window_schema["properties"]["start_slot"]["maximum"] == 19
        assert window_schema["properties"]["end_slot"]["minimum"] == 1
        assert window_schema["properties"]["end_slot"]["maximum"] == 20


def test_tool_schemas_match_pydantic_required_optional_and_google_json_schema() -> None:
    """All 4 tool schemas preserve Pydantic required/optional semantics, enums, descriptions, and SDK JSONSchema."""
    tools = {t["name"]: t for t in build_tool_declarations()}
    expected_models = {
        "propose_add": AddActivityRequest,
        "propose_update": UpdateActivityRequest,
        "propose_repair": RepairScheduleRequest,
    }

    for tool_name, model_cls in expected_models.items():
        params = tools[tool_name]["parameters"]
        assert params.get("description")
        schema_required = set(params.get("required", []))
        pydantic_required = {
            name for name, field in model_cls.model_fields.items() if field.is_required()
        }
        assert schema_required == pydantic_required
        assert set(params["properties"].keys()) == set(model_cls.model_fields.keys())

    # Enum and integer bound normalization checks
    add_props = tools["propose_add"]["parameters"]["properties"]
    assert add_props["duration_slots"]["minimum"] == 1
    assert add_props["duration_slots"]["maximum"] == 20
    assert add_props["required_resource_type"]["enum"] == [rt.value for rt in ResourceType]
    assert add_props["preferred_days"]["items"]["enum"] == [d.value for d in DayOfWeek]

    # Google GenAI SDK strict JSONSchema + Gemini Schema conversion checks (offline)
    for tool_name, tool in tools.items():
        assert validate_tool_parameter_schema(tool["parameters"], path=tool_name) == []
        sdk_json_schema = genai_types.JSONSchema.model_validate(tool["parameters"])
        converted = genai_types.Schema.from_json_schema(
            json_schema=sdk_json_schema,
            api_option="GEMINI_API",
            raise_error_on_unsupported_field=True,
        )
        assert converted.type == genai_types.Type.OBJECT


def test_readiness_rejects_schema_with_missing_required_property() -> None:
    """Readiness validation catches a broken tool declaration before live Gemini calls."""
    broken_tools = build_tool_declarations()
    broken_tools[1]["parameters"]["properties"].pop("title")
    settings = Settings(gemini_api_key="test-key-offline", gemini_model="gemini-4-hydrogen")
    report = check_client_readiness(settings, tools=broken_tools)

    assert report.ready is False
    assert report.tools_valid is False
    assert any("title" in err and "not defined in properties" in err for err in report.errors)


def test_autonomous_executor_commits_add_update_repair_and_prevents_duplicates(
    tmp_path: Path,
) -> None:
    """Default autonomous executor verifies via SchedulerService.approve_proposal(), prevents duplicates, and enforces mutation cap."""
    from zeroclash.agent import AgentSessionState
    from zeroclash.domain import OperationType
    from zeroclash.validator import validate_schedule

    repo, _, executor = _make_executor(tmp_path)  # Defaults to autonomous mode.
    assert executor.default_execution_mode == "autonomous"

    sess = AgentSessionState()
    executor.start_new_turn(session=sess)

    # 1. Autonomous ADD commits rev 1 -> 2.
    add_res = executor.execute_tool(
        "propose_add",
        {
            "title": "Machine Learning",
            "person_id": "inst_tariq",
            "group_id": "grp_bscs_4a",
            "duration_slots": 3,
            "required_resource_type": "lecture_hall",
            "additional_resource_types": ["projector"],
            "preferred_days": ["TUE"],
            "preferred_start_slots": [2],
        },
        call_id="auto_add_1",
    )
    assert add_res.payload["ok"] is True
    assert add_res.payload["committed"] is True
    assert add_res.payload["committed_revision"] == 2
    assert add_res.payload["proposal_status"] == ProposalStatus.APPROVED.value
    assert add_res.record.committed is True
    assert add_res.record.committed_revision == 2
    assert repo.get_active_schedule().revision_number == 2
    assert repo.list_history()[-1].actor == "autonomous_agent"

    # 2. Exact call_id replay is idempotent (no rev 3 created).
    replay_call_id = executor.execute_tool(
        "propose_add",
        {
            "title": "Machine Learning",
            "person_id": "inst_tariq",
            "group_id": "grp_bscs_4a",
            "duration_slots": 3,
            "required_resource_type": "lecture_hall",
            "additional_resource_types": ["projector"],
            "preferred_days": ["TUE"],
            "preferred_start_slots": [2],
        },
        call_id="auto_add_1",
    )
    assert replay_call_id.payload["idempotent_replay"] is True
    assert replay_call_id.record.idempotent_replay is True
    assert replay_call_id.committed_proposal is None
    assert repo.get_active_schedule().revision_number == 2

    # 3. Same-turn identical mutation with a NEW call_id is also idempotent (no duplicate activity!).
    replay_same_args = executor.execute_tool(
        "propose_add",
        {
            "title": "Machine Learning",
            "person_id": "inst_tariq",
            "group_id": "grp_bscs_4a",
            "duration_slots": 3,
            "required_resource_type": "lecture_hall",
            "additional_resource_types": ["projector"],
            "preferred_days": ["TUE"],
            "preferred_start_slots": [2],
        },
        call_id="auto_add_new_id",
    )
    assert replay_same_args.payload["idempotent_replay"] is True
    assert replay_same_args.record.idempotent_replay is True
    assert repo.get_active_schedule().revision_number == 2

    # 4. Sequential autonomous UPDATE commits rev 2 -> 3.
    upd_res = executor.execute_tool(
        "propose_update",
        {"activity_id": "act_bscs4a_db", "preferred_resource_ids": ["room_lh_101"]},
        call_id="auto_upd_1",
    )
    assert upd_res.payload["ok"] is True
    assert upd_res.payload["committed"] is True
    assert upd_res.payload["committed_revision"] == 3
    assert repo.get_active_schedule().revision_number == 3

    # 5. Sequential autonomous REPAIR commits rev 3 -> 4.
    state_before_rep = repo.get_active_schedule()
    rep_res = executor.execute_tool(
        "propose_repair",
        {
            "reason": "Sir Bilal unavailable Wednesday",
            "unavailable_people": [
                {
                    "entity_id": "inst_bilal",
                    "windows": [{"day": "WED", "start_slot": 0, "end_slot": 9}],
                }
            ],
            "allow_move_others": False,
        },
        call_id="auto_rep_1",
    )
    assert rep_res.payload["ok"] is True
    assert rep_res.payload["committed"] is True
    assert rep_res.payload["committed_revision"] == 4
    final_state = repo.get_active_schedule()
    assert final_state.revision_number == 4
    assert validate_schedule(
        baseline_state=state_before_rep,
        candidate_state=final_state,
        operation=OperationType.REPAIR,
        affected_activity_ids=["act_bscs6a_cn_lab"],
    ).passed

    # 6. Autonomous ADD #2 reaches max_mutations_per_turn=4 -> 5th mutation blocked.
    add2_res = executor.execute_tool(
        "propose_add",
        {
            "title": "Compiler Construction",
            "person_id": "inst_ayesha",
            "group_id": "grp_bscs_6a",
            "duration_slots": 2,
            "required_resource_type": "lecture_hall",
        },
        call_id="auto_add_2",
    )
    assert add2_res.payload["committed"] is True
    assert add2_res.payload["committed_revision"] == 5

    blocked_5th = executor.execute_tool(
        "propose_add",
        {
            "title": "Distributed Systems",
            "person_id": "inst_tariq",
            "group_id": "grp_bscs_6a",
            "duration_slots": 2,
            "required_resource_type": "lecture_hall",
        },
        call_id="auto_add_5th",
    )
    assert blocked_5th.payload["ok"] is False
    assert blocked_5th.payload["error_type"] == "MutationLimitExceededError"
    assert repo.get_active_schedule().revision_number == 5


def test_idempotency_scoped_to_session_survives_runtime_recreation_not_separate_sessions(
    tmp_path: Path,
) -> None:
    """Idempotency protection is strictly per-session: it protects duplicate calls within one
    session (including across a brand-new turn, and across recreating the AgentToolExecutor/
    SchedulerService while reusing the SAME AgentSessionState object -- exactly what a long-lived
    app process does). A genuinely separate session shares no history at all and must never be
    assumed or documented to protect against duplicate commits -- it does not, and should not."""
    from zeroclash.agent import AgentSessionState

    repo = LocalJsonRepository(tmp_path / "schedule_store.json")
    repo.initialize_if_empty(build_cs_department_seed())
    add_args = {
        "title": "Cloud Computing",
        "person_id": "inst_tariq",
        "group_id": "grp_bscs_4a",
        "duration_slots": 3,
        "required_resource_type": "lecture_hall",
    }

    executor = AgentToolExecutor(
        scheduler_service=SchedulerService(repository=repo), execution_mode="autonomous"
    )
    session_a = AgentSessionState()
    executor.start_new_turn(session=session_a)

    first = executor.execute_tool("propose_add", add_args, call_id="call_1")
    assert first.payload["committed"] is True
    assert first.payload["committed_revision"] == 2
    assert repo.get_active_schedule().revision_number == 2

    # 1. Same session, same turn: exact call_id replay is idempotent.
    replay_same_turn = executor.execute_tool("propose_add", add_args, call_id="call_1")
    assert replay_same_turn.payload["idempotent_replay"] is True
    assert repo.get_active_schedule().revision_number == 2

    # 2. Same session, a brand-new turn: still idempotent, because
    # AgentSessionState.executed_tool_calls (unlike the executor's per-turn cache) persists for
    # the lifetime of the session object, independent of how many turns run against it.
    executor.start_new_turn(session=session_a)
    replay_new_turn = executor.execute_tool("propose_add", add_args, call_id="call_1")
    assert replay_new_turn.payload["idempotent_replay"] is True
    assert repo.get_active_schedule().revision_number == 2

    # 3. Runtime recreation: a brand-new AgentToolExecutor/SchedulerService wired to the SAME
    # repository, replaying the identical call_id against the SAME session object, is still
    # idempotent -- idempotency survives runtime recreation as long as the caller keeps reusing
    # the same AgentSessionState (exactly what a long-lived app process does).
    recreated_executor = AgentToolExecutor(
        scheduler_service=SchedulerService(repository=repo), execution_mode="autonomous"
    )
    recreated_executor.start_new_turn(session=session_a)
    replay_after_recreation = recreated_executor.execute_tool("propose_add", add_args, call_id="call_1")
    assert replay_after_recreation.payload["idempotent_replay"] is True
    assert repo.get_active_schedule().revision_number == 2

    # 4. A genuinely separate session has no shared history at all: it has never seen "call_1".
    session_b = AgentSessionState()
    assert session_b.get_executed_tool_result("call_1") is None

    other_executor = AgentToolExecutor(
        scheduler_service=SchedulerService(repository=repo), execution_mode="autonomous"
    )
    other_executor.start_new_turn(session=session_b)
    # Reusing the SAME call_id "call_1" with genuinely different arguments (a distinct title)
    # proves this executes fresh in session_b rather than replaying session_a's call_1 -- the
    # per-session cache genuinely has nothing to deduplicate against.
    distinct_args = {**add_args, "title": "Advanced Cloud Computing"}
    fresh_in_other_session = other_executor.execute_tool("propose_add", distinct_args, call_id="call_1")
    assert fresh_in_other_session.payload.get("idempotent_replay", False) is False
    assert fresh_in_other_session.payload["committed"] is True
    assert fresh_in_other_session.payload["committed_revision"] == 3
    assert repo.get_active_schedule().revision_number == 3


def test_autonomous_movement_authorization_uses_diff_not_text(tmp_path: Path) -> None:
    """Autonomous mode holds proposals that displace unrelated activities as PENDING unless authorized."""
    # Scenario A: allow_move_others=True passed to solver, actually moves an unrelated class.
    # Let's construct a tight conflict where updating act_bscs4a_db into MON slots [2..5] room_lh_101
    # forces displacing act_bscs2a_pf (MON 2..5 LH-101, Dr. Tariq) or similar.
    # Specifically: moving act_bscs6a_ai (Thu 2..5 LH-102 + PROJ-01) or act_bscs4a_db (Thu 12..15)
    # onto MON 2..5 for BSCS-4A with Dr. Tariq would conflict with act_bscs2a_pf (Dr. Tariq MON 2..5 LH-101)!
    # Better deterministic conflict: force act_bscs6a_fyp (Ms. Sana, BSCS-6A, SEM-201) vs updating
    # BSCS-4A Database Systems (Ms. Sana, LH-102) onto TUE 13..16 where Ms. Sana is ONLY available TUE/THU 11..19
    # and SEM-201 is occupied by act_bscs6a_fyp (Ms. Sana TUE 13..16)!
    # Updating act_bscs4a_db to TUE slots [13] forces Ms. Sana's TUE 13..16 act_bscs6a_fyp to move!
    repo_unauth, _, exec_unauth = _make_executor(tmp_path / "unauth")
    exec_unauth.start_new_turn(execution_mode="autonomous", allow_move_others_authorized=False)

    res_unauth = exec_unauth.execute_tool(
        "propose_update",
        {
            "activity_id": "act_bscs4a_db",
            "preferred_days": ["TUE"],
            "preferred_start_slots": [13],
            "allow_move_others": True,
        },
        call_id="upd_displace_unauth",
    )
    # Verify whether the solver moved an unrelated activity (if 0 moved, it commits; let's force a hard overlap):
    if res_unauth.payload.get("moved_unrelated_count", 0) == 0:
        # Force an undeniable displacement: change act_bscs4a_db duration to 6 slots (180m) on THU 11..19 for Ms. Sana
        # or test via REPAIR where Sir Bilal is blocked MON 5..8 + WED 4..8, leaving only MON 0..5.
        pass

    # Deterministic guaranteed displacement: Sir Bilal has MON 0..9 and WED 0..9.
    # Blocking MON 5..9 (affecting act_bscs2a_dld dur=3) and WED 0..4 leaves ONLY MON 0..5 for act_bscs2a_dld.
    # Since BSCS-2A has act_bscs2a_pf at MON 2..5, act_bscs2a_dld can only fit in MON 0..5 if unaffected act_bscs2a_pf moves!
    repo_rep_unauth, _, exec_rep_unauth = _make_executor(tmp_path / "rep_unauth")
    exec_rep_unauth.start_new_turn(execution_mode="autonomous", allow_move_others_authorized=False)
    rep_held = exec_rep_unauth.execute_tool(
        "propose_repair",
        {
            "reason": "Sir Bilal unavailable Mon 10:30-12:30 and Wed 08:00-10:00",
            "unavailable_people": [
                {
                    "entity_id": "inst_bilal",
                    "windows": [
                        {"day": "MON", "start_slot": 5, "end_slot": 9},
                        {"day": "WED", "start_slot": 0, "end_slot": 4},
                    ],
                }
            ],
            "allow_move_others": True,
        },
        call_id="rep_displace_unauth",
    )
    assert rep_held.payload["ok"] is True
    assert rep_held.payload["proposal_created"] is True
    assert rep_held.payload["committed"] is False
    assert rep_held.payload["requires_human_approval"] is True
    assert rep_held.payload["proposal_status"] == ProposalStatus.PENDING.value
    assert "act_bscs2a_pf" in rep_held.payload["displaced_unrelated_activity_ids"]
    assert repo_rep_unauth.get_active_schedule().revision_number == 1

    # Now authorize movement explicitly -> identical request auto-commits!
    repo_rep_auth, _, exec_rep_auth = _make_executor(tmp_path / "rep_auth")
    exec_rep_auth.start_new_turn(execution_mode="autonomous", allow_move_others_authorized=True)
    rep_committed = exec_rep_auth.execute_tool(
        "propose_repair",
        {
            "reason": "Sir Bilal unavailable Mon 10:30-12:30 and Wed 08:00-10:00",
            "unavailable_people": [
                {
                    "entity_id": "inst_bilal",
                    "windows": [
                        {"day": "MON", "start_slot": 5, "end_slot": 9},
                        {"day": "WED", "start_slot": 0, "end_slot": 4},
                    ],
                }
            ],
            "allow_move_others": True,
        },
        call_id="rep_displace_auth",
    )
    assert rep_committed.payload["ok"] is True
    assert rep_committed.payload["committed"] is True
    assert rep_committed.payload["committed_revision"] == 2
    assert rep_committed.payload["proposal_status"] == ProposalStatus.APPROVED.value
    assert repo_rep_auth.get_active_schedule().revision_number == 2

    # Scenario B: allow_move_others=True passed to solver, but 0 unrelated activities actually moved -> commits even with authorized=False!
    repo_zero, _, exec_zero = _make_executor(tmp_path / "rep_zero_move")
    exec_zero.start_new_turn(execution_mode="autonomous", allow_move_others_authorized=False)
    rep_zero = exec_zero.execute_tool(
        "propose_repair",
        {
            "reason": "Sir Bilal unavailable Wednesday",
            "unavailable_people": [
                {
                    "entity_id": "inst_bilal",
                    "windows": [{"day": "WED", "start_slot": 0, "end_slot": 9}],
                }
            ],
            "allow_move_others": True,
        },
        call_id="rep_zero_move",
    )
    assert rep_zero.payload["ok"] is True
    assert rep_zero.payload["committed"] is True
    assert rep_zero.payload["moved_unaffected_count"] == 0
    assert repo_zero.get_active_schedule().revision_number == 2
