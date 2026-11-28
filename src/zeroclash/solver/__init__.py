"""OR-Tools CP-SAT scheduling solver package."""

from zeroclash.solver.engine import solve_schedule
from zeroclash.solver.status import (
    SolverOutcomeStatus,
    SolverResult,
    describe_solver_status,
    map_ortools_status,
)

__all__ = [
    "SolverOutcomeStatus",
    "SolverResult",
    "describe_solver_status",
    "map_ortools_status",
    "solve_schedule",
]
