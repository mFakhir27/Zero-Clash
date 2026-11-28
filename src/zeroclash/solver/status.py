"""Solver outcome statuses and structured result models."""

from enum import Enum

from ortools.sat.python import cp_model
from pydantic import BaseModel, Field

from zeroclash.domain.models import Assignment


class SolverOutcomeStatus(str, Enum):
    """Explicit solver termination statuses keeping UNKNOWN distinct from INFEASIBLE."""

    OPTIMAL = "OPTIMAL"
    FEASIBLE = "FEASIBLE"
    INFEASIBLE = "INFEASIBLE"
    MODEL_INVALID = "MODEL_INVALID"
    UNKNOWN = "UNKNOWN"
    NO_CHANGES_NEEDED = "NO_CHANGES_NEEDED"


_CP_SAT_STATUS_MAP: dict[int, SolverOutcomeStatus] = {
    cp_model.OPTIMAL: SolverOutcomeStatus.OPTIMAL,
    cp_model.FEASIBLE: SolverOutcomeStatus.FEASIBLE,
    cp_model.INFEASIBLE: SolverOutcomeStatus.INFEASIBLE,
    cp_model.MODEL_INVALID: SolverOutcomeStatus.MODEL_INVALID,
    cp_model.UNKNOWN: SolverOutcomeStatus.UNKNOWN,
}

_STATUS_DESCRIPTIONS: dict[SolverOutcomeStatus, str] = {
    SolverOutcomeStatus.OPTIMAL: "Proven optimal schedule found.",
    SolverOutcomeStatus.FEASIBLE: (
        "Feasible schedule found within time budget; global optimality was not proven."
    ),
    SolverOutcomeStatus.INFEASIBLE: (
        "Proven infeasible: no valid schedule satisfies all hard constraints."
    ),
    SolverOutcomeStatus.MODEL_INVALID: "CP-SAT solver model is invalid.",
    SolverOutcomeStatus.UNKNOWN: (
        "Solver outcome is indeterminate (UNKNOWN — e.g., timeout reached before finding "
        "or disproving a solution); infeasibility was NOT proven."
    ),
    SolverOutcomeStatus.NO_CHANGES_NEEDED: (
        "No existing scheduled activities are affected by the disruption; no timetable changes are needed."
    ),
}


def map_ortools_status(raw_status: int) -> SolverOutcomeStatus:
    """Translate an OR-Tools CP-SAT status code without conflating UNKNOWN and INFEASIBLE."""
    return _CP_SAT_STATUS_MAP.get(raw_status, SolverOutcomeStatus.UNKNOWN)


def describe_solver_status(status: SolverOutcomeStatus) -> str:
    """Return a clear, truthful human-readable explanation for a SolverOutcomeStatus."""
    return _STATUS_DESCRIPTIONS[status]


class SolverResult(BaseModel):
    """Structured output returned by the two-stage CP-SAT scheduling engine."""

    status: SolverOutcomeStatus
    assignments: list[Assignment] = Field(default_factory=list)
    affected_activity_ids: list[str] = Field(default_factory=list)
    moved_activity_ids: list[str] = Field(default_factory=list)
    stage1_status: SolverOutcomeStatus | None = None
    stage2_status: SolverOutcomeStatus | None = None
    stage1_moved_count: int | None = None
    preference_score: int | None = None
    solve_time_ms: float = 0.0
    message: str = ""
