"""Approved tool schemas and safe manual tool execution for ZeroClash Gemini agent."""

from collections.abc import Callable
import copy
from dataclasses import dataclass
import hashlib
import json
import threading
import time
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError

from zeroclash.agent.session import AgentSessionState
from zeroclash.agent.trace import ToolExecutionRecord, sanitize_for_trace
from zeroclash.config import AgentExecutionMode
from zeroclash.domain.exceptions import (
    ScheduleValidationError,
    StaleProposalError,
    ZeroClashError,
)
from zeroclash.domain.models import (
    OperationType,
    ProposalStatus,
    ScheduleProposal,
    ScheduleState,
    TimeWindow,
    activity_instructor_ids,
)
from zeroclash.domain.requests import (
    AddActivityRequest,
    CreateInstitutionWorkspaceRequest,
    GenerateTimetableRequest,
    RepairScheduleRequest,
    UpdateActivityRequest,
)
from zeroclash.services.diff import compute_schedule_diff, format_day_time, format_slot_time
from zeroclash.services.scheduler_service import SchedulerService
from zeroclash.validator.deterministic import analyze_timetable_feasibility

APPROVED_TOOL_NAMES: tuple[str, ...] = (
    "get_schedule_overview",
    "propose_add",
    "propose_update",
    "propose_repair",
    "generate_full_timetable",
    "get_institution_profile",
    "create_institution_workspace",
    "propose_recovery_alternatives",
)

FORBIDDEN_MUTATION_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "approve_proposal",
        "reject_proposal",
        "commit_proposal",
        "update_active_schedule",
    }
)

_MUTATING_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "propose_add",
        "propose_update",
        "propose_repair",
        "generate_full_timetable",
        "create_institution_workspace",
        "propose_recovery_alternatives",
    }
)


class _GetScheduleOverviewArgs(BaseModel):
    """Strict empty argument schema for read-only schedule overview."""

    model_config = ConfigDict(extra="forbid")


class _GetInstitutionProfileArgs(BaseModel):
    """Strict empty argument schema for read-only institution configuration."""

    model_config = ConfigDict(extra="forbid")


def _inline_json_schema_node(
    node: Any,
    defs: dict[str, Any],
    *,
    _is_properties_dict: bool = False,
) -> Any:
    """Resolve JSON Schema $ref nodes inline for Gemini Interactions function declarations.

    Args:
        node: A JSON Schema node (or list of nodes) to process.
        defs: The top-level ``$defs`` mapping for resolving ``$ref`` pointers.
        _is_properties_dict: When ``True`` the current *node* is the value of
            a ``"properties"`` key — i.e. a dict mapping **property names** to
            their sub-schemas.  In that context every key is a user-defined
            field name and must be preserved; the metadata-stripping rules
            (``title``, ``$defs``, ``additionalProperties``) must **not** apply
            to property names, only to keys *inside* each property's schema.
    """
    if isinstance(node, list):
        return [_inline_json_schema_node(item, defs) for item in node]
    if not isinstance(node, dict):
        return node

    # --- When we are iterating a "properties" dict, every key is a field name.
    # Recurse into each property schema without stripping any keys at this level.
    if _is_properties_dict:
        return {
            key: _inline_json_schema_node(val, defs)
            for key, val in node.items()
        }

    if "$ref" in node:
        ref_path = str(node["$ref"])
        ref_name = ref_path.rsplit("/", 1)[-1]
        resolved = defs.get(ref_name, {})
        merged = {**resolved, **{k: v for k, v in node.items() if k != "$ref"}}
        return _inline_json_schema_node(merged, defs)

    # Simplify nullable Pydantic anyOf: [{type: ...}, {type: "null"}] for cleaner model schemas.
    if "anyOf" in node and isinstance(node["anyOf"], list):
        non_null = [
            _inline_json_schema_node(opt, defs)
            for opt in node["anyOf"]
            if not (isinstance(opt, dict) and opt.get("type") == "null")
        ]
        if len(non_null) == 1 and isinstance(non_null[0], dict):
            extra_raw = {
                k: v
                for k, v in node.items()
                if k not in ("anyOf", "default", "title", "$defs", "additionalProperties")
            }
            extra_cleaned = _inline_json_schema_node(extra_raw, defs)
            merged_nullable = {**non_null[0], **extra_cleaned}
            return _normalize_integer_bounds(merged_nullable)

    cleaned: dict[str, Any] = {}
    for key, val in node.items():
        if key in ("$defs", "title", "additionalProperties"):
            continue
        if key == "properties":
            # Recurse into the properties dict preserving all property names.
            cleaned[key] = _inline_json_schema_node(val, defs, _is_properties_dict=True)
        else:
            cleaned[key] = _inline_json_schema_node(val, defs)
    return _normalize_integer_bounds(cleaned)


def _normalize_integer_bounds(schema_node: dict[str, Any]) -> dict[str, Any]:
    """Convert integer exclusiveMinimum/exclusiveMaximum into inclusive minimum/maximum."""
    if schema_node.get("type") != "integer":
        return schema_node

    normalized = dict(schema_node)
    ex_min = normalized.pop("exclusiveMinimum", None)
    if isinstance(ex_min, int) and not isinstance(ex_min, bool):
        inclusive_min = ex_min + 1
        existing_min = normalized.get("minimum")
        if isinstance(existing_min, (int, float)) and not isinstance(existing_min, bool):
            normalized["minimum"] = max(existing_min, inclusive_min)
        else:
            normalized["minimum"] = inclusive_min

    ex_max = normalized.pop("exclusiveMaximum", None)
    if isinstance(ex_max, int) and not isinstance(ex_max, bool):
        inclusive_max = ex_max - 1
        existing_max = normalized.get("maximum")
        if isinstance(existing_max, (int, float)) and not isinstance(existing_max, bool):
            normalized["maximum"] = min(existing_max, inclusive_max)
        else:
            normalized["maximum"] = inclusive_max

    return normalized


def validate_tool_parameter_schema(schema: Any, path: str = "parameters") -> list[str]:
    """Recursively verify that a tool parameter schema is self-consistent for Gemini."""
    errors: list[str] = []
    if not isinstance(schema, dict):
        return [f"{path}: schema node must be a JSON object, got {type(schema).__name__}."]

    if "$ref" in schema or "$defs" in schema:
        errors.append(f"{path}: unresolved '$ref' or '$defs' in schema.")

    node_type = schema.get("type")
    if node_type == "object" or "properties" in schema or "required" in schema:
        props = schema.get("properties")
        if not isinstance(props, dict):
            errors.append(f"{path}: object schema must define a 'properties' dictionary.")
            props = {}
        required = schema.get("required")
        if required is not None:
            if not isinstance(required, list):
                errors.append(f"{path}: 'required' must be a list of property names.")
            else:
                for field_name in required:
                    if field_name not in props:
                        errors.append(
                            f"{path}: specifies required field '{field_name}' which is not defined in properties."
                        )
        for prop_name, prop_schema in props.items():
            errors.extend(validate_tool_parameter_schema(prop_schema, f"{path}.{prop_name}"))

    if "items" in schema:
        errors.extend(validate_tool_parameter_schema(schema["items"], f"{path}[]"))

    if "anyOf" in schema and isinstance(schema["anyOf"], list):
        for idx, branch in enumerate(schema["anyOf"]):
            errors.extend(validate_tool_parameter_schema(branch, f"{path}.anyOf[{idx}]"))

    return errors


def _build_tool_parameters(model_cls: type[BaseModel]) -> dict[str, Any]:
    """Generate an Interactions-compatible JSON Schema parameters dict from Pydantic v2."""
    raw = model_cls.model_json_schema()
    defs = raw.get("$defs", {}) if isinstance(raw, dict) else {}
    inlined = _inline_json_schema_node(raw, defs)
    inlined.setdefault("type", "object")
    inlined.setdefault("properties", {})
    return inlined


def build_tool_declarations() -> list[dict[str, Any]]:
    """Build exact Gemini Interactions API function tool schemas for the 4 allowed capabilities."""
    return [
        {
            "type": "function",
            "name": "get_schedule_overview",
            "description": (
                "Read-only overview of the active schedule including revision_number, timezone, "
                "student sections, faculty with availability windows, rooms/portable equipment "
                "with capacities and operating hours, and all currently scheduled activities."
            ),
            "parameters": _build_tool_parameters(_GetScheduleOverviewArgs),
        },
        {
            "type": "function",
            "name": "propose_add",
            "description": (
                "Create a validated PENDING proposal to add a BRAND-NEW activity using OR-Tools "
                "without moving any existing scheduled classes. Use this whenever the user asks to "
                "add/create/schedule a new class, even if a similarly titled activity already exists "
                "for that student group. If the title and group_id exactly match an existing "
                "activity, this call fails with a clarification request instead of silently creating "
                "a duplicate or modifying the existing one — never fall back to propose_update in "
                "that case. Use required_days/required_start_slots ONLY for explicit mandatory "
                "day/time wording (e.g. 'on Tuesday', 'must be Tuesday'); use preferred_days/"
                "preferred_start_slots for soft preferences the solver may leave unsatisfied. "
                "INSTRUCTORS AND GROUP: give EITHER an existing exact ID from "
                "get_schedule_overview (person_id / co_person_ids / group_id) OR a draft reference "
                "(person_ref / co_person_refs / group_ref) naming a client_ref you declare in "
                "catalog_additions. Use co_person_ids/co_person_refs for co-taught sessions with "
                "several instructors. NEW PEOPLE AND GROUPS: when an instructor or student group "
                "does not exist yet, declare it in catalog_additions with a short client_ref of "
                "your choosing (e.g. 'zainab'); NEVER invent a persistent database ID — Python "
                "generates every real ID and commits the new records together with the activity as "
                "ONE revision, or not at all. Every draft must supply either explicit availability "
                "windows or use_institution_default_availability=true; if you do not know an "
                "instructor's availability, ask the user instead of guessing. A draft whose name "
                "matches an existing record is rejected as ambiguous: reference the existing ID "
                "instead. catalog_additions cannot add rooms or equipment. Does NOT commit or "
                "approve the proposal, and never modifies an existing activity or catalog record."
            ),
            "parameters": _build_tool_parameters(AddActivityRequest),
        },
        {
            "type": "function",
            "name": "propose_update",
            "description": (
                "Create a validated PENDING proposal to update an EXISTING scheduled activity "
                "identified by its exact activity_id (title, instructor, student group, duration, "
                "resource requirements, preferences, or allow_move_others permission). NEVER use "
                "this to create a brand-new activity, even if a similarly titled activity already "
                "exists — use propose_add for that instead. Use required_days/required_start_slots "
                "ONLY for explicit mandatory day/time wording (e.g. 'on Tuesday', 'must be Tuesday'); "
                "these are enforced as hard constraints the solver cannot satisfy by leaving the "
                "activity unmoved. Use preferred_days/preferred_start_slots for soft preferences "
                "that the solver may legitimately leave unsatisfied. Other activities remain locked "
                "unless allow_move_others=True. Does NOT commit or approve the proposal."
            ),
            "parameters": _build_tool_parameters(UpdateActivityRequest),
        },
        {
            "type": "function",
            "name": "propose_repair",
            "description": (
                "Create a validated PENDING proposal to repair timetable disruptions when "
                "faculty, rooms, equipment, or student sections become unavailable (or explicit "
                "affected_activity_ids are provided). Keeps unaffected classes fixed unless "
                "allow_move_others=True. Returns NO_CHANGES_NEEDED if nothing is affected. "
                "Does NOT commit or approve the proposal."
            ),
            "parameters": _build_tool_parameters(RepairScheduleRequest),
        },
        {
            "type": "function",
            "name": "generate_full_timetable",
            "description": (
                "Generate ONE COMPLETE timetable for the entire configured academic activity "
                "set in a single OR-Tools optimization. Use this — never repeated propose_add "
                "calls — whenever the user asks to generate/build/create a complete, whole, or "
                "full timetable or schedule for a department or for whole student sections "
                "(e.g. 'generate the complete timetable for all BSCS sections', Roman Urdu "
                "'poora timetable bana dein'). Every required course, lab, and seminar already "
                "defined in the department catalog is scheduled together exactly once, "
                "respecting faculty/section/room availability, room type and capacity, class "
                "durations, the Friday Jummah break, and all no-overlap rules. Leave group_ids "
                "empty to cover every section, or list exact group IDs from "
                "get_schedule_overview to regenerate only those sections (activities of other "
                "sections then stay pinned to their committed placements). This tool NEVER "
                "overwrites an existing timetable unless replace_existing=True is passed, so an "
                "attempt to generate over a schedule that already exists fails with an explicit "
                "message — relay that and ask the user to confirm regeneration instead of "
                "setting replace_existing=True on your own. Use activity_requirements ONLY for "
                "explicit mandatory day/time wording about a specific activity; soft preferences "
                "already stored in the catalog are optimized automatically. Does NOT invent "
                "courses, faculty, sections, or rooms: if mandatory data is missing the tool "
                "reports exactly what is absent. Does NOT commit or approve the proposal itself."
            ),
            "parameters": _build_tool_parameters(GenerateTimetableRequest),
        },
        {
            "type": "function",
            "name": "get_institution_profile",
            "description": (
                "Read-only view of WHICH institution this workspace is and how it is "
                "configured: institution name and type (college or university), timezone, "
                "the working week, the daily operating window, every non-schedulable break "
                "window, the academic structure of each section (department / program or "
                "stream / academic level / section), the weekly subject requirements with "
                "the instructors explicitly authorized to lead each subject, and the "
                "arithmetic reasons (if any) that the current activity set cannot be "
                "timetabled. ALWAYS call this before building or repairing a timetable: the "
                "working days and break windows differ between institutions, and every day "
                "and slot you propose must lie inside this configuration. An empty "
                "blocking_constraints list does NOT promise the timetable is feasible, only "
                "that no counting argument rules it out."
            ),
            "parameters": _build_tool_parameters(_GetInstitutionProfileArgs),
        },
        {
            "type": "function",
            "name": "create_institution_workspace",
            "description": (
                "Create the academic workspace of ONE new college or university from "
                "scratch: its institution profile, instructors, academic sections, rooms, "
                "and weekly subject requirements. Use this when the user is setting up a "
                "NEW institution that does not exist in the catalog yet (e.g. 'set up "
                "Example College with First Year ICS A and B'). It writes NO timetable "
                "placements at all: afterwards call generate_full_timetable to produce the "
                "actual timetable with OR-Tools. Every instructor, section, room and subject "
                "is referenced by a short client_ref you choose (e.g. 'ics_1a'); NEVER "
                "invent a persistent database ID, because Python generates every real ID. "
                "Each subject MUST list instructor_refs explicitly: ZeroClash never infers "
                "who is qualified to teach something, so ask the user if you do not know. "
                "Each instructor, section and room must either give explicit availability / "
                "operating hours or set the matching use_institution_default_* flag; if you "
                "do not know, ask the user rather than guessing. This REPLACES the active "
                "workspace, so if one already holds academic data the call fails unless "
                "confirm_replace_existing=true -- relay that refusal and ask the user to "
                "confirm instead of setting the flag yourself. The previous record is always "
                "backed up first."
            ),
            "parameters": _build_tool_parameters(CreateInstitutionWorkspaceRequest),
        },
        {
            "type": "function",
            "name": "propose_recovery_alternatives",
            "description": (
                "Produce up to three genuinely solved and independently validated recovery "
                "options for a disruption, instead of a single repair. Prefer this over "
                "propose_repair when a teacher is absent, because it will first try to keep "
                "every affected class at its exact time and cover it with a replacement "
                "instructor who is EXPLICITLY authorized for that subject, before "
                "considering moving the class in time. Replacement instructors are only ever "
                "drawn from the subject's recorded authorized instructor list; if nobody is "
                "authorized and free, that option is simply not offered and the reason is "
                "reported. Options that do not solve or do not pass independent validation "
                "are never returned, and no hard constraint is ever relaxed to produce one. "
                "Unaffected classes are not moved unless allow_move_others=true is set, "
                "which you must not set on your own. Each option is a separate PENDING "
                "proposal; approving one automatically makes the others stale."
            ),
            "parameters": _build_tool_parameters(RepairScheduleRequest),
        },
    ]


def _format_windows(windows: list[TimeWindow]) -> list[dict[str, Any]]:
    """Format TimeWindow objects into compact JSON-serializable dicts."""
    return [
        {
            "day": win.day.value,
            "start_slot": win.start_slot,
            "end_slot": win.end_slot,
            "time_range": f"{format_slot_time(win.start_slot)}-{format_slot_time(win.end_slot)}",
        }
        for win in windows
    ]


@dataclass
class ToolInvocationOutcome:
    """Internal wrapper carrying serialized payload, created/committed proposal (if any), and trace record."""

    payload: dict[str, Any]
    record: ToolExecutionRecord
    created_proposal: ScheduleProposal | None = None
    committed_proposal: ScheduleProposal | None = None


def _canonical_mutation_fingerprint(tool_name: str, validated_args: BaseModel) -> str:
    """Return a deterministic SHA-256 fingerprint for a mutating tool name + validated arguments."""
    canonical = json.dumps(
        {"tool": tool_name, "args": validated_args.model_dump(mode="json")},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _find_displaced_unrelated_activity_ids(
    baseline_state: ScheduleState,
    proposal: ScheduleProposal,
    validated_args: BaseModel,
) -> list[str]:
    """Independently compute which unrelated/unaffected existing activities moved in candidate state."""
    if proposal.operation == OperationType.ADD:
        diff = compute_schedule_diff(baseline_state, proposal.proposed_state)
        return sorted(
            {
                item.activity_id
                for item in diff.items
                if item.change_type in ("MOVED", "REMOVED")
            }
            | set(diff.moved_activity_ids)
        )

    if proposal.operation == OperationType.GENERATE:
        # Generation authorizes movement only inside its explicit scope: in-scope activities
        # move because the administrator asked for (re)generation, while any out-of-scope
        # activity that moved is unauthorized displacement.
        scoped_ids = (
            set(proposal.generation_context.scoped_activity_ids)
            if proposal.generation_context is not None
            else set()
        )
        diff = compute_schedule_diff(baseline_state, proposal.proposed_state)
        return sorted(
            {
                item.activity_id
                for item in diff.items
                if item.activity_id not in scoped_ids
                and (
                    item.change_type in ("MOVED", "REMOVED")
                    or item.day_time_changed
                    or item.primary_resource_changed
                    or item.additional_resources_changed
                )
            }
        )

    if proposal.operation == OperationType.UPDATE:
        target_id = getattr(validated_args, "activity_id", None)
        diff = compute_schedule_diff(
            baseline_state,
            proposal.proposed_state,
            target_activity_id=target_id,
        )
        return sorted(
            {
                item.activity_id
                for item in diff.items
                if item.activity_id != target_id
                and (
                    item.change_type in ("MOVED", "REMOVED")
                    or item.day_time_changed
                    or item.primary_resource_changed
                    or item.additional_resources_changed
                )
            }
        )

    # OperationType.REPAIR
    affected_ids = set(proposal.affected_activity_ids)
    diff = compute_schedule_diff(
        baseline_state,
        proposal.proposed_state,
        affected_activity_ids=affected_ids,
    )
    return sorted(
        {
            item.activity_id
            for item in diff.items
            if item.activity_id not in affected_ids
            and (
                item.change_type in ("MOVED", "REMOVED")
                or item.day_time_changed
                or item.primary_resource_changed
                or item.additional_resources_changed
            )
        }
    )


def _is_bulk_delete_proposal(
    baseline_state: ScheduleState | None,
    proposal: ScheduleProposal,
) -> bool:
    """Return True if a proposal removes or clears all/multiple existing classes or placements."""
    if baseline_state is None:
        return False
    if baseline_state.activities and not proposal.proposed_state.activities:
        return True
    if baseline_state.assignments and not proposal.proposed_state.assignments:
        return True
    removed = [d for d in proposal.diffs if d.change_type == "REMOVED"]
    return len(removed) > 1 or (
        bool(baseline_state.activities) and len(removed) >= len(baseline_state.activities)
    )


class AgentToolExecutor:
    """Safe explicit-allowlist executor connecting Gemini function calls to SchedulerService."""

    def __init__(
        self,
        scheduler_service: SchedulerService,
        *,
        execution_mode: AgentExecutionMode = "autonomous",
        max_mutations_per_turn: int = 4,
    ) -> None:
        if max_mutations_per_turn < 1:
            raise ValueError("max_mutations_per_turn must be at least 1.")
        self.scheduler_service = scheduler_service
        self.default_execution_mode: AgentExecutionMode = execution_mode
        self.max_mutations_per_turn = max_mutations_per_turn

        self._execution_mode: AgentExecutionMode = execution_mode
        self._allow_move_others_authorized: bool = False
        self._allow_workspace_replace_authorized: bool = False
        self._preview_only: bool = False
        self._bulk_delete_guard: bool = False
        self._session: AgentSessionState | None = None
        self._created_proposal_in_turn: ScheduleProposal | None = None
        self._pending_approval_proposal_in_turn: ScheduleProposal | None = None
        self._mutation_count_in_turn: int = 0
        self._turn_executed_calls: dict[str, dict[str, Any]] = {}
        self._turn_mutation_cache: dict[str, dict[str, Any]] = {}
        self._mutation_lock = threading.Lock()
        self._handlers: dict[str, tuple[type[BaseModel], Callable[[Any], dict[str, Any]]]] = {
            "get_schedule_overview": (_GetScheduleOverviewArgs, self._handle_get_schedule_overview),
            "propose_add": (AddActivityRequest, self._handle_propose_add),
            "propose_update": (UpdateActivityRequest, self._handle_propose_update),
            "propose_repair": (RepairScheduleRequest, self._handle_propose_repair),
            "generate_full_timetable": (
                GenerateTimetableRequest,
                self._handle_generate_full_timetable,
            ),
            "get_institution_profile": (
                _GetInstitutionProfileArgs,
                self._handle_get_institution_profile,
            ),
            "create_institution_workspace": (
                CreateInstitutionWorkspaceRequest,
                self._handle_create_institution_workspace,
            ),
            "propose_recovery_alternatives": (
                RepairScheduleRequest,
                self._handle_propose_recovery_alternatives,
            ),
        }

    def start_new_turn(
        self,
        *,
        execution_mode: AgentExecutionMode | None = None,
        allow_move_others_authorized: bool = False,
        session: AgentSessionState | None = None,
        allow_workspace_replace_authorized: bool = False,
        preview_only: bool = False,
        bulk_delete_guard: bool = False,
    ) -> None:
        """Reset per-turn mutation, pending-approval, and idempotency guards for a user turn."""
        self._allow_workspace_replace_authorized = bool(allow_workspace_replace_authorized)
        self._execution_mode = execution_mode or self.default_execution_mode
        self._allow_move_others_authorized = bool(allow_move_others_authorized)
        self._preview_only = bool(preview_only)
        self._bulk_delete_guard = bool(bulk_delete_guard)
        self._session = session
        self._created_proposal_in_turn = None
        self._pending_approval_proposal_in_turn = None
        self._mutation_count_in_turn = 0
        self._turn_executed_calls = {}
        self._turn_mutation_cache = {}

    @property
    def created_proposal_in_turn(self) -> ScheduleProposal | None:
        """Return the latest proposal created during the current user turn, if any."""
        return self._created_proposal_in_turn

    @property
    def execution_mode(self) -> AgentExecutionMode:
        """Return the active execution mode for the current turn."""
        return self._execution_mode

    @property
    def mutation_count_in_turn(self) -> int:
        """Return the number of successful mutations executed in the current turn."""
        return self._mutation_count_in_turn

    def _validate_tool_args(
        self,
        model_cls: type[BaseModel],
        raw_arguments: Any,
    ) -> BaseModel:
        """Confirm raw arguments form a JSON object without unexpected keys, then validate."""
        if not isinstance(raw_arguments, dict):
            raise ValueError("Tool arguments must be a JSON object.")

        allowed_fields = set(model_cls.model_fields.keys())
        unexpected = sorted(set(raw_arguments.keys()) - allowed_fields)
        if unexpected:
            raise ValueError(
                f"Unexpected argument(s) not allowed by {model_cls.__name__}: {unexpected}."
            )

        return model_cls.model_validate(raw_arguments)

    def _get_cached_call_payload(self, call_id: str) -> dict[str, Any] | None:
        """Look up previously executed tool result by call_id in session or current turn."""
        if call_id and self._session is not None:
            cached = self._session.get_executed_tool_result(call_id)
            if cached is not None:
                return cached
        if call_id and call_id in self._turn_executed_calls:
            return copy.deepcopy(self._turn_executed_calls[call_id])
        return None

    def _record_executed_call_payload(self, call_id: str, payload: dict[str, Any]) -> None:
        """Record tool result by call_id in both turn cache and session state."""
        if not call_id:
            return
        self._turn_executed_calls[call_id] = copy.deepcopy(payload)
        if self._session is not None:
            self._session.record_executed_tool_result(call_id, payload)

    def _build_record(
        self,
        *,
        call_id: str,
        tool_name: str,
        arguments_summary: dict[str, Any],
        started: float,
        payload: dict[str, Any],
        idempotent_replay: bool = False,
    ) -> ToolExecutionRecord:
        return ToolExecutionRecord(
            call_id=call_id,
            tool_name=tool_name,
            arguments_summary=arguments_summary,
            succeeded=bool(payload.get("ok", True)),
            duration_ms=(time.perf_counter() - started) * 1000.0,
            result_summary=self._compact_trace_summary(tool_name, payload),
            proposal_id=payload.get("proposal_id"),
            proposal_status=payload.get("proposal_status"),
            committed=bool(payload.get("committed", False)),
            teacher_changes=list(payload.get("teacher_changes") or []),
            committed_revision=payload.get("committed_revision"),
            requires_human_approval=bool(payload.get("requires_human_approval", False)),
            idempotent_replay=idempotent_replay,
            solver_status=payload.get("solver_status"),
            validation_passed=payload.get("validation_passed"),
            error=payload.get("error"),
        )

    def execute_tool(
        self,
        tool_name: str,
        raw_arguments: Any,
        *,
        call_id: str,
    ) -> ToolInvocationOutcome:
        """Validate and execute one allowlisted tool call cleanly without throwing raw exceptions."""
        started = time.perf_counter()

        # 1. Session/turn call_id idempotency: never re-run a call_id that already executed.
        cached_payload = self._get_cached_call_payload(call_id)
        if cached_payload is not None:
            replay_payload = {**cached_payload, "idempotent_replay": True}
            arg_summary = sanitize_for_trace(
                raw_arguments if isinstance(raw_arguments, dict) else {"raw": raw_arguments}
            )
            record = self._build_record(
                call_id=call_id,
                tool_name=tool_name,
                arguments_summary=arg_summary,
                started=started,
                payload=replay_payload,
                idempotent_replay=True,
            )
            return ToolInvocationOutcome(payload=replay_payload, record=record)

        if tool_name in FORBIDDEN_MUTATION_TOOL_NAMES or tool_name not in self._handlers:
            error_msg = (
                f"Tool '{tool_name}' is not permitted or does not exist. "
                f"Allowed tools: {list(APPROVED_TOOL_NAMES)}."
            )
            payload = {
                "ok": False,
                "proposal_created": False,
                "committed": False,
                "error_type": "UnknownOrForbiddenToolError",
                "error": error_msg,
            }
            self._record_executed_call_payload(call_id, payload)
            record = self._build_record(
                call_id=call_id,
                tool_name=tool_name,
                arguments_summary=sanitize_for_trace(
                    raw_arguments if isinstance(raw_arguments, dict) else {"raw": raw_arguments}
                ),
                started=started,
                payload=payload,
            )
            return ToolInvocationOutcome(payload=payload, record=record)

        model_cls, handler = self._handlers[tool_name]

        try:
            validated_args = self._validate_tool_args(model_cls, raw_arguments)
        except (ValidationError, ValueError, TypeError) as exc:
            error_msg = f"Invalid arguments for '{tool_name}': {exc}"
            payload = {
                "ok": False,
                "proposal_created": False,
                "committed": False,
                "error_type": "ValidationError",
                "error": error_msg,
            }
            self._record_executed_call_payload(call_id, payload)
            record = self._build_record(
                call_id=call_id,
                tool_name=tool_name,
                arguments_summary=sanitize_for_trace(
                    raw_arguments if isinstance(raw_arguments, dict) else {"raw": raw_arguments}
                ),
                started=started,
                payload=payload,
            )
            return ToolInvocationOutcome(payload=payload, record=record)

        is_mutating = tool_name in _MUTATING_TOOL_NAMES
        if not is_mutating:
            return self._execute_non_mutating(
                tool_name=tool_name,
                handler=handler,
                validated_args=validated_args,
                call_id=call_id,
                started=started,
            )

        # Serialize all mutating operations to prevent concurrent solves against the same revision.
        with self._mutation_lock:
            mutation_fp = _canonical_mutation_fingerprint(tool_name, validated_args)
            if mutation_fp in self._turn_mutation_cache:
                replay_payload = {
                    **copy.deepcopy(self._turn_mutation_cache[mutation_fp]),
                    "idempotent_replay": True,
                }
                self._record_executed_call_payload(call_id, replay_payload)
                record = self._build_record(
                    call_id=call_id,
                    tool_name=tool_name,
                    arguments_summary=sanitize_for_trace(validated_args),
                    started=started,
                    payload=replay_payload,
                    idempotent_replay=True,
                )
                return ToolInvocationOutcome(payload=replay_payload, record=record)

            # In approval mode (or after an autonomous step paused for human approval),
            # prevent creating a second PENDING proposal on top of an uncommitted one.
            if self._pending_approval_proposal_in_turn is not None:
                existing_id = self._pending_approval_proposal_in_turn.proposal_id
                error_msg = (
                    f"A pending proposal ('{existing_id}') has already been created in this turn. "
                    "The user must review, approve, or reject that proposal before creating another."
                )
                payload = {
                    "ok": False,
                    "proposal_created": False,
                    "committed": False,
                    "existing_proposal_id": existing_id,
                    "error_type": "DuplicateProposalError",
                    "error": error_msg,
                }
                self._record_executed_call_payload(call_id, payload)
                record = self._build_record(
                    call_id=call_id,
                    tool_name=tool_name,
                    arguments_summary=sanitize_for_trace(validated_args),
                    started=started,
                    payload=payload,
                )
                return ToolInvocationOutcome(payload=payload, record=record)

            if self._mutation_count_in_turn >= self.max_mutations_per_turn:
                error_msg = (
                    f"Reached the maximum limit of {self.max_mutations_per_turn} "
                    "scheduling mutations in a single turn."
                )
                payload = {
                    "ok": False,
                    "proposal_created": False,
                    "committed": False,
                    "error_type": "MutationLimitExceededError",
                    "error": error_msg,
                }
                self._record_executed_call_payload(call_id, payload)
                record = self._build_record(
                    call_id=call_id,
                    tool_name=tool_name,
                    arguments_summary=sanitize_for_trace(validated_args),
                    started=started,
                    payload=payload,
                )
                return ToolInvocationOutcome(payload=payload, record=record)

            return self._execute_mutating(
                tool_name=tool_name,
                handler=handler,
                validated_args=validated_args,
                mutation_fp=mutation_fp,
                call_id=call_id,
                started=started,
            )

    def _execute_non_mutating(
        self,
        *,
        tool_name: str,
        handler: Callable[[Any], dict[str, Any]],
        validated_args: BaseModel,
        call_id: str,
        started: float,
    ) -> ToolInvocationOutcome:
        try:
            raw_result = handler(validated_args)
        except ZeroClashError as exc:
            error_msg = str(exc)
            payload = {
                "ok": False,
                "proposal_created": False,
                "committed": False,
                "error_type": type(exc).__name__,
                "error": error_msg,
            }
            self._record_executed_call_payload(call_id, payload)
            return ToolInvocationOutcome(
                payload=payload,
                record=self._build_record(
                    call_id=call_id,
                    tool_name=tool_name,
                    arguments_summary=sanitize_for_trace(validated_args),
                    started=started,
                    payload=payload,
                ),
            )
        except Exception as exc:
            error_msg = f"Tool '{tool_name}' failed unexpectedly: {exc}"
            payload = {
                "ok": False,
                "proposal_created": False,
                "committed": False,
                "error_type": type(exc).__name__,
                "error": error_msg,
            }
            self._record_executed_call_payload(call_id, payload)
            return ToolInvocationOutcome(
                payload=payload,
                record=self._build_record(
                    call_id=call_id,
                    tool_name=tool_name,
                    arguments_summary=sanitize_for_trace(validated_args),
                    started=started,
                    payload=payload,
                ),
            )

        json_payload = sanitize_for_trace(raw_result)
        self._record_executed_call_payload(call_id, json_payload)
        return ToolInvocationOutcome(
            payload=json_payload,
            record=self._build_record(
                call_id=call_id,
                tool_name=tool_name,
                arguments_summary=sanitize_for_trace(validated_args),
                started=started,
                payload=json_payload,
            ),
        )

    def _execute_mutating(
        self,
        *,
        tool_name: str,
        handler: Callable[[Any], dict[str, Any]],
        validated_args: BaseModel,
        mutation_fp: str,
        call_id: str,
        started: float,
    ) -> ToolInvocationOutcome:
        try:
            # Creating a workspace is valid on an empty store, so it has no baseline to
            # read; it also produces no proposal, so no displacement check needs one.
            baseline_before = (
                None
                if tool_name == "create_institution_workspace"
                else self.scheduler_service.repository.get_active_schedule()
            )
            raw_result = handler(validated_args)
        except ZeroClashError as exc:
            error_msg = str(exc)
            payload = {
                "ok": False,
                "proposal_created": False,
                "committed": False,
                "error_type": type(exc).__name__,
                "error": error_msg,
            }
            self._record_executed_call_payload(call_id, payload)
            return ToolInvocationOutcome(
                payload=payload,
                record=self._build_record(
                    call_id=call_id,
                    tool_name=tool_name,
                    arguments_summary=sanitize_for_trace(validated_args),
                    started=started,
                    payload=payload,
                ),
            )
        except Exception as exc:
            error_msg = f"Tool '{tool_name}' failed unexpectedly: {exc}"
            payload = {
                "ok": False,
                "proposal_created": False,
                "committed": False,
                "error_type": type(exc).__name__,
                "error": error_msg,
            }
            self._record_executed_call_payload(call_id, payload)
            return ToolInvocationOutcome(
                payload=payload,
                record=self._build_record(
                    call_id=call_id,
                    tool_name=tool_name,
                    arguments_summary=sanitize_for_trace(validated_args),
                    started=started,
                    payload=payload,
                ),
            )

        proposal_obj: ScheduleProposal | None = raw_result.pop("_proposal_obj", None)
        raw_result["execution_mode"] = self._execution_mode
        # A handler that commits directly (no proposal to approve, e.g. creating a new
        # institution workspace, which writes no timetable placements) reports its own
        # commit truthfully. Proposal-based handlers set none of these, so they keep the
        # original defaults and the approval/displacement logic below owns them.
        raw_result["committed"] = raw_result.get("committed", False)
        raw_result["committed_revision"] = raw_result.get("committed_revision", None)
        raw_result["requires_human_approval"] = raw_result.get(
            "requires_human_approval", False
        )
        if proposal_obj is None and raw_result.get("committed"):
            self._mutation_count_in_turn += 1

        created_proposal_out: ScheduleProposal | None = None
        committed_proposal_out: ScheduleProposal | None = None

        if proposal_obj is not None and proposal_obj.status == ProposalStatus.PENDING:
            self._created_proposal_in_turn = proposal_obj
            created_proposal_out = proposal_obj

            teacher_changes = self.scheduler_service.describe_teacher_changes(
                baseline_before, proposal_obj
            )
            substitution_blockers = sorted(
                {reason for change in teacher_changes for reason in change.approval_reasons}
            )

            def trace_teacher_changes(decision: str) -> None:
                if teacher_changes:
                    raw_result["teacher_changes"] = [
                        {**change.model_dump(mode="json"), "decision": decision}
                        for change in teacher_changes
                    ]

            if self._execution_mode == "approval":
                trace_teacher_changes("approval_required")
                self._pending_approval_proposal_in_turn = proposal_obj
                self._mutation_count_in_turn += 1
                raw_result["requires_human_approval"] = True
                json_payload = sanitize_for_trace(raw_result)
                self._turn_mutation_cache[mutation_fp] = copy.deepcopy(json_payload)
                self._record_executed_call_payload(call_id, json_payload)
                return ToolInvocationOutcome(
                    payload=json_payload,
                    record=self._build_record(
                        call_id=call_id,
                        tool_name=tool_name,
                        arguments_summary=sanitize_for_trace(validated_args),
                        started=started,
                        payload=json_payload,
                    ),
                    created_proposal=created_proposal_out,
                )

            # Bulk-deletion guard: never auto-commit a proposal that clears or deletes all classes,
            # or a mutation issued during an explicit bulk-deletion request, without confirmation.
            if self._bulk_delete_guard or _is_bulk_delete_proposal(baseline_before, proposal_obj):
                trace_teacher_changes("approval_required")
                self._pending_approval_proposal_in_turn = proposal_obj
                self._mutation_count_in_turn += 1
                raw_result["committed"] = False
                raw_result["requires_human_approval"] = True
                raw_result["authorization_required"] = "bulk_delete_confirmation"
                raw_result["explanation"] = (
                    f"{proposal_obj.summary} Proposal '{proposal_obj.proposal_id}' was staged "
                    "as PENDING confirmation and NOT committed because bulk deletion or clearing "
                    "of classes/activities requires explicit administrator approval."
                )
                json_payload = sanitize_for_trace(raw_result)
                self._turn_mutation_cache[mutation_fp] = copy.deepcopy(json_payload)
                self._record_executed_call_payload(call_id, json_payload)
                return ToolInvocationOutcome(
                    payload=json_payload,
                    record=self._build_record(
                        call_id=call_id,
                        tool_name=tool_name,
                        arguments_summary=sanitize_for_trace(validated_args),
                        started=started,
                        payload=json_payload,
                    ),
                    created_proposal=created_proposal_out,
                )

            # Preview guard: when the user asks to preview/see impact before saving, stage as PENDING.
            if self._preview_only:
                trace_teacher_changes("approval_required")
                self._pending_approval_proposal_in_turn = proposal_obj
                self._mutation_count_in_turn += 1
                raw_result["committed"] = False
                raw_result["requires_human_approval"] = True
                raw_result["authorization_required"] = "preview_before_saving"
                raw_result["explanation"] = (
                    f"Preview staged (not committed): {proposal_obj.summary} Proposal "
                    f"'{proposal_obj.proposal_id}' is PENDING for your review before saving."
                )
                json_payload = sanitize_for_trace(raw_result)
                self._turn_mutation_cache[mutation_fp] = copy.deepcopy(json_payload)
                self._record_executed_call_payload(call_id, json_payload)
                return ToolInvocationOutcome(
                    payload=json_payload,
                    record=self._build_record(
                        call_id=call_id,
                        tool_name=tool_name,
                        arguments_summary=sanitize_for_trace(validated_args),
                        started=started,
                        payload=json_payload,
                    ),
                    created_proposal=created_proposal_out,
                )

            # Autonomous mode: independently inspect diff for unauthorized displacement before commit.
            displaced_ids = _find_displaced_unrelated_activity_ids(
                baseline_before,
                proposal_obj,
                validated_args,
            )
            if displaced_ids and not self._allow_move_others_authorized:
                trace_teacher_changes("approval_required")
                self._pending_approval_proposal_in_turn = proposal_obj
                self._mutation_count_in_turn += 1
                raw_result["committed"] = False
                raw_result["requires_human_approval"] = True
                raw_result["authorization_required"] = "allow_move_others_authorized"
                raw_result["displaced_unrelated_activity_ids"] = displaced_ids
                raw_result["explanation"] = (
                    f"{proposal_obj.summary} Proposal '{proposal_obj.proposal_id}' was kept as "
                    "PENDING for explicit human approval because it moves unrelated/unaffected "
                    f"activity(s) {displaced_ids} without autonomous movement authorization."
                )
                json_payload = sanitize_for_trace(raw_result)
                self._turn_mutation_cache[mutation_fp] = copy.deepcopy(json_payload)
                self._record_executed_call_payload(call_id, json_payload)
                return ToolInvocationOutcome(
                    payload=json_payload,
                    record=self._build_record(
                        call_id=call_id,
                        tool_name=tool_name,
                        arguments_summary=sanitize_for_trace(validated_args),
                        started=started,
                        payload=json_payload,
                    ),
                    created_proposal=created_proposal_out,
                )

            if substitution_blockers:
                trace_teacher_changes("approval_required")
                self._pending_approval_proposal_in_turn = proposal_obj
                self._mutation_count_in_turn += 1
                raw_result["ok"] = True
                raw_result["requires_human_approval"] = True
                raw_result["authorization_required"] = "substitution_authorization"
                raw_result["approval_reasons"] = substitution_blockers
                raw_result["explanation"] = (
                    f"{proposal_obj.summary} Proposal '{proposal_obj.proposal_id}' is "
                    "PENDING and NOT committed because this teacher change needs "
                    f"administrator approval: {' '.join(substitution_blockers)}"
                )
                json_payload = sanitize_for_trace(raw_result)
                self._turn_mutation_cache[mutation_fp] = copy.deepcopy(json_payload)
                self._record_executed_call_payload(call_id, json_payload)
                return ToolInvocationOutcome(
                    payload=json_payload,
                    record=self._build_record(
                        call_id=call_id,
                        tool_name=tool_name,
                        arguments_summary=sanitize_for_trace(validated_args),
                        started=started,
                        payload=json_payload,
                    ),
                    created_proposal=created_proposal_out,
                )

            # All checks passed: commit strictly through SchedulerService.approve_proposal().
            try:
                committed_state = self.scheduler_service.approve_proposal(
                    proposal_obj.proposal_id,
                    actor="autonomous_agent",
                )
                committed_prop = self.scheduler_service.repository.get_proposal(
                    proposal_obj.proposal_id
                )
                self._created_proposal_in_turn = committed_prop
                created_proposal_out = committed_prop
                committed_proposal_out = committed_prop
                self._mutation_count_in_turn += 1
                raw_result["ok"] = True
                raw_result["committed"] = True
                raw_result["requires_human_approval"] = False
                raw_result["proposal_status"] = committed_prop.status.value
                raw_result["committed_revision"] = committed_state.revision_number
                trace_teacher_changes("auto_committed")
                json_payload = sanitize_for_trace(raw_result)
                self._turn_mutation_cache[mutation_fp] = copy.deepcopy(json_payload)
                self._record_executed_call_payload(call_id, json_payload)
                return ToolInvocationOutcome(
                    payload=json_payload,
                    record=self._build_record(
                        call_id=call_id,
                        tool_name=tool_name,
                        arguments_summary=sanitize_for_trace(validated_args),
                        started=started,
                        payload=json_payload,
                    ),
                    created_proposal=created_proposal_out,
                    committed_proposal=committed_proposal_out,
                )
            except (StaleProposalError, ScheduleValidationError, ZeroClashError) as exc:
                err_msg = str(exc)
                try:
                    latest_prop = self.scheduler_service.repository.get_proposal(
                        proposal_obj.proposal_id
                    )
                    created_proposal_out = latest_prop
                    raw_result["proposal_status"] = latest_prop.status.value
                except Exception:
                    pass
                raw_result["ok"] = False
                raw_result["committed"] = False
                raw_result["error_type"] = type(exc).__name__
                raw_result["error"] = err_msg
                raw_result["commit_error"] = err_msg
                trace_teacher_changes("commit_failed")
                json_payload = sanitize_for_trace(raw_result)
                self._record_executed_call_payload(call_id, json_payload)
                return ToolInvocationOutcome(
                    payload=json_payload,
                    record=self._build_record(
                        call_id=call_id,
                        tool_name=tool_name,
                        arguments_summary=sanitize_for_trace(validated_args),
                        started=started,
                        payload=json_payload,
                    ),
                    created_proposal=created_proposal_out,
                )

        json_payload = sanitize_for_trace(raw_result)
        self._record_executed_call_payload(call_id, json_payload)
        return ToolInvocationOutcome(
            payload=json_payload,
            record=self._build_record(
                call_id=call_id,
                tool_name=tool_name,
                arguments_summary=sanitize_for_trace(validated_args),
                started=started,
                payload=json_payload,
            ),
            created_proposal=created_proposal_out,
        )

    def _compact_trace_summary(self, tool_name: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Extract a compact safe trace summary (omitting oversized overview listings)."""
        if tool_name == "get_schedule_overview":
            return {
                "ok": True,
                "revision_number": payload.get("revision_number"),
                "timezone": payload.get("timezone"),
                "activity_count": len(payload.get("activities", [])),
                "faculty_count": len(payload.get("people", [])),
                "group_count": len(payload.get("groups", [])),
                "resource_count": len(payload.get("resources", [])),
            }
        if tool_name == "generate_full_timetable":
            return {
                key: value
                for key, value in payload.items()
                if key
                not in ("diff_summary", "generated_activity_ids", "preserved_out_of_scope_activity_ids")
            }
        return payload

    def _handle_get_schedule_overview(self, _args: _GetScheduleOverviewArgs) -> dict[str, Any]:
        """Return read-only snapshot of entities, constraints, and active assignments."""
        state = self.scheduler_service.repository.get_active_schedule()
        people_by_id = {p.id: p for p in state.people}
        groups_by_id = {g.id: g for g in state.groups}
        resources_by_id = {r.id: r for r in state.resources}
        assign_by_act = {a.activity_id: a for a in state.assignments}

        activities_out: list[dict[str, Any]] = []
        for act in state.activities:
            assign = assign_by_act.get(act.id)
            person = people_by_id.get(act.person_id)
            group = groups_by_id.get(act.group_id)
            co_person_ids = [
                pid for pid in activity_instructor_ids(act) if pid != act.person_id
            ]
            co_person_names = [
                people_by_id[pid].name if pid in people_by_id else pid
                for pid in co_person_ids
            ]
            prim_res = resources_by_id.get(assign.resource_id) if assign else None
            add_names = (
                [
                    resources_by_id[rid].name if rid in resources_by_id else rid
                    for rid in assign.additional_resource_ids
                ]
                if assign
                else []
            )
            activities_out.append(
                {
                    "activity_id": act.id,
                    "title": act.title,
                    "person_id": act.person_id,
                    "person_name": person.name if person else act.person_id,
                    "co_person_ids": co_person_ids,
                    "co_person_names": co_person_names,
                    "instructor_count": 1 + len(co_person_ids),
                    "group_id": act.group_id,
                    "group_name": group.name if group else act.group_id,
                    "duration_slots": act.duration_slots,
                    "duration_minutes": act.duration_slots * 30,
                    "required_resource_type": act.required_resource_type.value,
                    "additional_resource_types": [
                        rt.value for rt in act.additional_resource_types
                    ],
                    "day": assign.day.value if assign else None,
                    "start_slot": assign.start_slot if assign else None,
                    "end_slot": assign.end_slot if assign else None,
                    "time_range": (
                        format_day_time(assign.day, assign.start_slot, assign.end_slot)
                        if assign
                        else "Unassigned"
                    ),
                    "resource_id": assign.resource_id if assign else None,
                    "resource_name": prim_res.name if prim_res else None,
                    "additional_resource_ids": list(assign.additional_resource_ids) if assign else [],
                    "additional_resource_names": add_names,
                    "preferred_days": [d.value for d in act.preferred_days],
                    "preferred_start_slots": list(act.preferred_start_slots),
                    "preferred_resource_ids": list(act.preferred_resource_ids),
                    "preferred_additional_resource_ids": list(
                        act.preferred_additional_resource_ids
                    ),
                }
            )

        return {
            "ok": True,
            "revision_number": state.revision_number,
            "timezone": state.timezone,
            "slot_legend": {
                "slots_per_day": 20,
                "slot_duration_minutes": 30,
                "operating_hours": "08:00-18:00 (slot 0=08:00, slot 10=13:00, slot 20=18:00)",
                "friday_jummah_break": "FRI slots [10, 11, 12] (13:00-14:30) blocked",
            },
            "co_teaching": (
                "An activity has exactly one primary instructor (person_id) and may have "
                "additional co-instructors (co_person_ids). Every listed instructor must be "
                "simultaneously free for the activity's whole duration; OR-Tools and the "
                "independent validator both enforce this."
            ),
            "people": [
                {
                    "id": p.id,
                    "name": p.name,
                    "role": p.role,
                    "max_weekly_slots": p.max_weekly_slots,
                    "preferred_days": [d.value for d in p.preferred_days],
                    "availability": _format_windows(p.availability),
                }
                for p in state.people
            ],
            "groups": [
                {
                    "id": g.id,
                    "name": g.name,
                    "size": g.size,
                    "availability": _format_windows(g.availability),
                }
                for g in state.groups
            ],
            "resources": [
                {
                    "id": r.id,
                    "name": r.name,
                    "resource_type": r.resource_type.value,
                    "capacity": r.capacity,
                    "operating_hours": _format_windows(r.operating_hours),
                }
                for r in state.resources
            ],
            "activities": activities_out,
        }

    def _handle_propose_add(self, request: AddActivityRequest) -> dict[str, Any]:
        """Execute SchedulerService.propose_add and format a compact proposal summary."""
        proposal = self.scheduler_service.propose_add(request)
        is_pending = proposal.status == ProposalStatus.PENDING
        added_items = [d for d in proposal.diffs if d.change_type == "ADDED"]
        return {
            "ok": is_pending,
            "proposal_created": is_pending,
            "proposal_id": proposal.proposal_id if is_pending else None,
            "proposal_status": proposal.status.value,
            "solver_status": proposal.solver_status,
            "validation_passed": proposal.validation_passed,
            "validation_errors": list(proposal.validation_errors),
            "base_revision": proposal.base_revision,
            "activities_added": len(added_items),
            "moved_existing_count": proposal.moved_existing_count,
            "moved_activity_ids": list(proposal.moved_activity_ids),
            "diff_summary": [d.summary for d in added_items],
            "explanation": proposal.summary,
            "_proposal_obj": proposal,
        }

    def _handle_propose_update(self, request: UpdateActivityRequest) -> dict[str, Any]:
        """Execute SchedulerService.propose_update and format a compact proposal summary."""
        proposal = self.scheduler_service.propose_update(request)
        is_pending = proposal.status == ProposalStatus.PENDING
        target_diff = next(
            (d for d in proposal.diffs if d.activity_id == request.activity_id), None
        )
        return {
            "ok": is_pending,
            "proposal_created": is_pending,
            "proposal_id": proposal.proposal_id if is_pending else None,
            "proposal_status": proposal.status.value,
            "solver_status": proposal.solver_status,
            "validation_passed": proposal.validation_passed,
            "validation_errors": list(proposal.validation_errors),
            "base_revision": proposal.base_revision,
            "updated_activity": {
                "activity_id": request.activity_id,
                "title": target_diff.title if target_diff else None,
            },
            "changed_fields": list(target_diff.changed_fields) if target_diff else [],
            "scheduling_changes": {
                "day_time_changed": target_diff.day_time_changed if target_diff else False,
                "primary_resource_changed": (
                    target_diff.primary_resource_changed if target_diff else False
                ),
                "additional_resources_changed": (
                    target_diff.additional_resources_changed if target_diff else False
                ),
                "new_day_time": target_diff.day_time if target_diff else None,
                "new_primary_resource": (
                    target_diff.primary_resource_name if target_diff else None
                ),
                "new_additional_resources": (
                    list(target_diff.additional_resource_names) if target_diff else []
                ),
            },
            "moved_unrelated_activity_ids": list(proposal.moved_activity_ids),
            "moved_unrelated_count": proposal.moved_non_target_count,
            "diff_summary": [
                d.summary for d in proposal.diffs if d.change_type != "UNCHANGED"
            ],
            "explanation": proposal.summary,
            "_proposal_obj": proposal,
        }

    def _handle_generate_full_timetable(
        self,
        request: GenerateTimetableRequest,
    ) -> dict[str, Any]:
        """Execute SchedulerService.generate_full_timetable and format a compact summary."""
        proposal = self.scheduler_service.generate_full_timetable(request)
        is_pending = proposal.status == ProposalStatus.PENDING
        ctx = proposal.generation_context
        scoped_ids = list(ctx.scoped_activity_ids) if ctx is not None else []
        locked_ids = list(ctx.locked_activity_ids) if ctx is not None else []
        scheduled_ids = sorted(
            {a.activity_id for a in proposal.proposed_state.assignments} & set(scoped_ids)
        )
        return {
            "ok": is_pending,
            "proposal_created": is_pending,
            "proposal_id": proposal.proposal_id if is_pending else None,
            "proposal_status": proposal.status.value,
            "solver_status": proposal.solver_status,
            "solver_message": proposal.solver_message,
            "validation_passed": proposal.validation_passed,
            "validation_errors": list(proposal.validation_errors),
            "base_revision": proposal.base_revision,
            "replace_existing": request.replace_existing,
            "requested_group_ids": list(request.group_ids),
            "required_activity_count": len(ctx.required_activity_ids) if ctx else 0,
            "generated_activity_count": len(scheduled_ids),
            "generated_activity_ids": scheduled_ids,
            "preserved_out_of_scope_activity_ids": locked_ids,
            "diff_summary": [
                d.summary for d in proposal.diffs if d.change_type != "UNCHANGED"
            ],
            "explanation": proposal.summary,
            "_proposal_obj": proposal,
        }

    def _handle_get_institution_profile(
        self, _args: _GetInstitutionProfileArgs
    ) -> dict[str, Any]:
        """Return the institution's configuration, academic structure, and real blockers."""
        state = self.scheduler_service.repository.get_active_schedule()
        profile = state.profile
        people_by_id = {person.id: person for person in state.people}
        groups_by_id = {group.id: group for group in state.groups}

        return {
            "ok": True,
            "revision_number": state.revision_number,
            "institution": {
                "name": profile.name,
                "institution_type": profile.institution_type.value,
                "timezone": profile.timezone,
                "working_days": [day.value for day in profile.working_days],
                "day_start_slot": profile.day_start_slot,
                "day_end_slot": profile.day_end_slot,
                "operating_hours": (
                    f"{format_slot_time(profile.day_start_slot)}-"
                    f"{format_slot_time(profile.day_end_slot)}"
                ),
                "default_period_slots": profile.default_period_slots,
                "default_period_minutes": profile.default_period_slots * 30,
                "schedulable_slots_per_week": sum(
                    len(profile.open_slots_for_day(day)) for day in profile.working_days
                ),
                "breaks": [
                    {
                        "name": brk.name,
                        "day": brk.day.value,
                        "start_slot": brk.start_slot,
                        "end_slot": brk.end_slot,
                        "time_range": brk.clock_label(),
                    }
                    for brk in profile.breaks
                ],
                "description": profile.describe(),
            },
            "slot_legend": {
                "slots_per_day": 20,
                "slot_duration_minutes": 30,
                "grid": "slot 0 = 08:00, slot 10 = 13:00, slot 20 = 18:00 (fixed)",
                "note": (
                    "Only days in working_days and slots inside the operating window, "
                    "excluding every break window, may be used. Both OR-Tools and the "
                    "independent validator enforce this."
                ),
            },
            "academic_structure": [
                {
                    "group_id": group.id,
                    "name": group.name,
                    "size": group.size,
                    "department": group.department,
                    "program": group.program,
                    "academic_level": group.academic_level,
                    "section": group.section,
                    "academic_path": group.academic_path(),
                }
                for group in state.groups
            ],
            "subject_requirements": [
                {
                    "subject_requirement_id": req.id,
                    "subject": req.subject,
                    "group_id": req.group_id,
                    "group_name": (
                        groups_by_id[req.group_id].name
                        if req.group_id in groups_by_id
                        else req.group_id
                    ),
                    "authorized_instructor_ids": list(req.instructor_ids),
                    "authorized_instructor_names": [
                        people_by_id[pid].name if pid in people_by_id else pid
                        for pid in req.instructor_ids
                    ],
                    "co_instructor_ids": list(req.co_instructor_ids),
                    "allow_automatic_substitution": req.allow_automatic_substitution,
                    "sessions_per_week": req.sessions_per_week,
                    "duration_slots": req.duration_slots,
                    "duration_minutes": req.duration_slots * 30,
                    "required_resource_type": req.required_resource_type.value,
                }
                for req in state.subject_requirements
            ],
            "counts": {
                "people": len(state.people),
                "groups": len(state.groups),
                "resources": len(state.resources),
                "subject_requirements": len(state.subject_requirements),
                "activities": len(state.activities),
                "scheduled_activities": len(state.assignments),
                "unscheduled_activities": len(state.activities) - len(state.assignments),
            },
            "blocking_constraints": analyze_timetable_feasibility(state),
            "feasibility_note": (
                "blocking_constraints lists counting arguments that make a timetable "
                "impossible. An empty list does not promise feasibility: only an OR-Tools "
                "solve can establish that."
            ),
        }

    def _handle_create_institution_workspace(
        self, request: CreateInstitutionWorkspaceRequest
    ) -> dict[str, Any]:
        """Create one institution workspace, refusing to commit in Human Approval mode."""
        if self._execution_mode == "approval":
            return {
                "ok": False,
                "proposal_created": False,
                "error_type": "HumanApprovalRequiredError",
                "error": (
                    "Creating an institution workspace commits a new schedule revision "
                    "directly and there is no proposal for a human to approve, so it is "
                    "not permitted in Human Approval mode. Ask the administrator to "
                    "create the workspace from the Institution Setup screen, or to switch "
                    "to autonomous execution first."
                ),
            }
        if self._bulk_delete_guard:
            return {
                "ok": False,
                "proposal_created": False,
                "requires_human_approval": True,
                "authorization_required": "bulk_delete_confirmation",
                "error_type": "HumanAuthorizationRequiredError",
                "error": (
                    "Bulk deletion or clearing of existing classes/activities cannot run "
                    "immediately in autonomous mode. Stage a confirmation proposal or use the "
                    "confirmed UI controls instead."
                ),
            }
        if self._preview_only:
            return {
                "ok": False,
                "proposal_created": False,
                "requires_human_approval": True,
                "authorization_required": "preview_before_saving",
                "error_type": "HumanApprovalRequiredError",
                "error": (
                    "Preview-only mode is active for this turn: workspace creation commits "
                    "directly without a preview proposal, so it was not saved."
                ),
            }

        existing = self.scheduler_service.repository.describe_existing_workspace()
        holds_data = bool(existing) and bool(
            existing.get("people") or existing.get("groups") or existing.get("activities")
        )
        # The model's own confirm_replace_existing flag is never sufficient: replacing
        # an institution needs authorization granted outside the model, by the app.
        if holds_data and not self._allow_workspace_replace_authorized:
            assert existing is not None
            return {
                "ok": False,
                "proposal_created": False,
                "error_type": "HumanAuthorizationRequiredError",
                "error": (
                    f"A workspace for '{existing['institution_name']}' already holds "
                    f"{existing['groups']} section(s) and {existing['activities']} "
                    "class(es). Replacing it requires the administrator's explicit "
                    "authorization in the application; setting "
                    "confirm_replace_existing yourself is not sufficient. Ask the "
                    "administrator to enable workspace replacement."
                ),
            }

        # Permission to substitute automatically is an administrator grant made in the
        # application; a model-supplied flag is dropped.
        requested_grants = [s.subject for s in request.subjects if s.allow_automatic_substitution]
        request = request.model_copy(
            update={
                "subjects": [
                    subject.model_copy(update={"allow_automatic_substitution": False})
                    for subject in request.subjects
                ]
            }
        )
        result = self.scheduler_service.create_institution_workspace(
            request, actor="autonomous_agent"
        )
        return {
            "ok": True,
            "proposal_created": False,
            "workspace_created": True,
            "committed": True,
            "committed_revision": result.revision_number,
            "institution_name": result.institution_name,
            "institution_type": result.institution_type,
            "replaced_existing": result.replaced_existing,
            "backup_path": result.backup_path,
            "people_created": result.people_created,
            "groups_created": result.groups_created,
            "resources_created": result.resources_created,
            "subject_requirements_created": result.subject_requirements_created,
            "activities_created": result.activities_created,
            "total_weekly_slots_required": result.total_weekly_slots_required,
            "schedulable_slots_per_week": result.schedulable_slots_per_week,
            "warnings": list(result.warnings),
            "automatic_substitution_note": (
                "No subject permits automatic substitution. An administrator can grant it "
                "in Faculty & Resources."
                + (
                    f" It was NOT granted for the requested subject(s) {sorted(set(requested_grants))}."
                    if requested_grants
                    else ""
                )
            ),
            "timetable_generated": False,
            "next_step": (
                "No timetable placements exist yet. Call generate_full_timetable to "
                "produce the actual timetable with OR-Tools and independent validation."
            ),
            "explanation": result.summary,
        }

    def _handle_propose_recovery_alternatives(
        self, request: RepairScheduleRequest
    ) -> dict[str, Any]:
        """Return up to three solved, validated recovery options for one disruption."""
        plan = self.scheduler_service.propose_recovery_alternatives(request)

        options: list[dict[str, Any]] = []
        for rank, proposal in enumerate(plan.alternatives, start=1):
            context = proposal.repair_context
            options.append(
                {
                    "rank": rank,
                    "proposal_id": proposal.proposal_id,
                    "strategy": context.strategy if context else "RESCHEDULE_AFFECTED",
                    "summary": proposal.summary,
                    "solver_status": proposal.solver_status,
                    "validation_passed": proposal.validation_passed,
                    "instructor_substitutions": [
                        {
                            "activity_id": sub.activity_id,
                            "from_person_id": sub.from_person_id,
                            "to_person_id": sub.to_person_id,
                            "authorized_by_subject_requirement": sub.subject_requirement_id,
                        }
                        for sub in (context.authorized_substitutions if context else [])
                    ],
                    "moved_activity_ids": list(proposal.moved_activity_ids),
                    # Exact old and new placements: without these the model has to guess
                    # where classes went, and it will guess wrong.
                    "changes": [
                        {
                            "activity_id": item.activity_id,
                            "title": item.title,
                            "section": item.group_name,
                            "teacher": item.person_name,
                            "from": (
                                format_day_time(
                                    item.previous_assignment.day,
                                    item.previous_assignment.start_slot,
                                    item.previous_assignment.end_slot,
                                )
                                if item.previous_assignment
                                else None
                            ),
                            "to": (
                                format_day_time(
                                    item.new_assignment.day,
                                    item.new_assignment.start_slot,
                                    item.new_assignment.end_slot,
                                )
                                if item.new_assignment
                                else None
                            ),
                            "room": item.primary_resource_name,
                            "summary": item.summary,
                        }
                        for item in proposal.diffs
                        if item.change_type != "UNCHANGED"
                    ],
                    "moved_unaffected_activity_ids": list(
                        proposal.moved_unaffected_activity_ids
                    ),
                }
            )

        return {
            "ok": plan.has_options,
            "proposal_created": plan.has_options,
            "proposal_id": plan.alternatives[0].proposal_id if plan.has_options else None,
            "base_revision": plan.base_revision,
            "affected_activity_ids": list(plan.affected_activity_ids),
            "alternative_count": len(plan.alternatives),
            "alternatives": options,
            "rejected_strategies": list(plan.rejected_strategies),
            "explanation": plan.summary,
            "guarantee": (
                "Every option listed was produced by a real OR-Tools solve and passed the "
                "independent deterministic validator. No hard constraint was relaxed. "
                "Approving one option makes the others stale."
            ),
            "_proposal_obj": plan.alternatives[0] if plan.has_options else None,
        }

    def _handle_propose_repair(self, request: RepairScheduleRequest) -> dict[str, Any]:
        """Execute SchedulerService.propose_repair and format a compact proposal summary."""
        proposal = self.scheduler_service.propose_repair(request)
        is_pending = proposal.status == ProposalStatus.PENDING
        is_no_changes = proposal.solver_status == "NO_CHANGES_NEEDED"
        unchanged_ids = [
            d.activity_id for d in proposal.diffs if d.change_type == "UNCHANGED"
        ]
        return {
            "ok": is_pending or is_no_changes,
            "proposal_created": is_pending,
            "proposal_id": proposal.proposal_id if is_pending else None,
            "proposal_status": proposal.status.value,
            "solver_status": proposal.solver_status,
            "validation_passed": proposal.validation_passed,
            "validation_errors": list(proposal.validation_errors),
            "base_revision": proposal.base_revision,
            "detected_affected_activity_ids": list(proposal.affected_activity_ids),
            "moved_affected_activity_ids": list(proposal.moved_affected_activity_ids),
            "moved_unaffected_activity_ids": list(proposal.moved_unaffected_activity_ids),
            "unchanged_activity_ids": unchanged_ids,
            "moved_existing_count": proposal.moved_existing_count,
            "moved_unaffected_count": proposal.moved_unaffected_count,
            "diff_summary": [
                d.summary for d in proposal.diffs if d.change_type != "UNCHANGED"
            ],
            "explanation": proposal.summary,
            "_proposal_obj": proposal,
        }
