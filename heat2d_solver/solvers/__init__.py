"""Solver registry and factory."""

from __future__ import annotations

from heat2d_solver.boundary_conditions import BoundaryConditionManager
from heat2d_solver.config import SimulationConfig
from heat2d_solver.grid import Grid
from heat2d_solver.solvers.base import BaseSolver
from heat2d_solver.solvers.crank_nicolson import CrankNicolsonSolver
from heat2d_solver.solvers.explicit import ExplicitSolver
from heat2d_solver.solvers.implicit import ImplicitSolver
from heat2d_solver.validation import IMPLEMENTED_SOLVERS, validate_solver_method

SOLVER_CLASSES: dict[str, type[BaseSolver]] = {
    "explicit": ExplicitSolver,
    "implicit": ImplicitSolver,
    "crank_nicolson": CrankNicolsonSolver,
}


def create_solver(
    config: SimulationConfig,
    grid: Grid,
    boundary_manager: BoundaryConditionManager,
) -> BaseSolver:
    """Instantiate a solver from configuration."""
    validate_solver_method(config.solver.method)
    method = config.solver.method.lower()
    solver_cls = SOLVER_CLASSES[method]

    kwargs: dict[str, object] = {
        "grid": grid,
        "alpha": config.simulation.alpha,
        "dt": config.simulation.dt,
        "boundary_manager": boundary_manager,
    }
    if method == "explicit":
        kwargs["config"] = config

    solver = solver_cls(**kwargs)
    solver.validate()
    return solver
