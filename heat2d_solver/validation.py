"""Stability checks, configuration validation, and run summary helpers."""

from __future__ import annotations

from typing import Any

from heat2d_solver.boundary_conditions import BoundaryConditionManager
from heat2d_solver.config import SimulationConfig
from heat2d_solver.grid import Grid
from heat2d_solver.initial_conditions import validate_initial_condition

IMPLEMENTED_SOLVERS = frozenset({"explicit"})
SOLVER_REGISTRY = frozenset({"explicit", "implicit", "crank_nicolson"})


def explicit_stability_limit(grid: Grid, alpha: float) -> float:
    """Return the maximum stable time step for the explicit FTCS scheme."""
    inv_dx2 = 1.0 / (grid.dx**2)
    inv_dy2 = 1.0 / (grid.dy**2)
    return 1.0 / (2.0 * alpha * (inv_dx2 + inv_dy2))


def is_explicit_stable(grid: Grid, alpha: float, dt: float) -> bool:
    """Return True when dt satisfies the explicit stability condition."""
    return dt <= explicit_stability_limit(grid, alpha) + 1e-15


def validate_explicit_stability(grid: Grid, config: SimulationConfig) -> None:
    """Raise ValueError when the explicit solver would be unstable."""
    if config.solver.method != "explicit":
        return

    dt = config.simulation.dt
    alpha = config.simulation.alpha
    if not is_explicit_stable(grid, alpha, dt):
        limit = explicit_stability_limit(grid, alpha)
        raise ValueError(
            "Unstable time step for explicit solver. Reduce dt or use an implicit solver. "
            f"Current dt={dt:.6e}, maximum stable dt={limit:.6e}."
        )


def validate_solver_method(method: str) -> None:
    """Validate that the requested solver exists and is implemented."""
    normalized = method.lower()
    if normalized not in SOLVER_REGISTRY:
        supported = ", ".join(sorted(SOLVER_REGISTRY))
        raise ValueError(f"Unknown solver method '{method}'. Supported: {supported}")
    if normalized not in IMPLEMENTED_SOLVERS:
        implemented = ", ".join(sorted(IMPLEMENTED_SOLVERS))
        raise ValueError(
            f"Solver '{method}' is not implemented yet. "
            f"Implemented solvers: {implemented}."
        )


def validate_simulation_config(config: SimulationConfig) -> Grid:
    """Run all configuration checks and return the derived grid."""
    validate_solver_method(config.solver.method)
    grid = Grid.from_simulation_params(config.simulation)
    validate_initial_condition(config.initial_condition, grid)
    BoundaryConditionManager.validate_config(config.boundary_conditions)

    if config.solver.method == "explicit":
        validate_explicit_stability(grid, config)

    return grid


def build_run_summary(config: SimulationConfig, grid: Grid) -> dict[str, Any]:
    """Build a metadata summary dictionary for reporting and export."""
    summary: dict[str, Any] = {
        "solver_method": config.solver.method,
        "grid_nx": config.simulation.nx,
        "grid_ny": config.simulation.ny,
        "dx": grid.dx,
        "dy": grid.dy,
        "dt": config.simulation.dt,
        "total_steps": config.num_steps,
        "simulated_time": config.simulated_time,
        "initial_condition_type": str(config.initial_condition.get("type", "unknown")),
        "frame_skip": config.output.frame_skip,
        "max_frames": config.output.max_frames,
    }

    if config.solver.method == "explicit":
        limit = explicit_stability_limit(grid, config.simulation.alpha)
        summary["explicit_stability_limit"] = limit
        summary["stability_status"] = (
            "stable"
            if is_explicit_stable(grid, config.simulation.alpha, config.simulation.dt)
            else "unstable"
        )
    else:
        summary["stability_status"] = "not_applicable"

    return summary


def expected_frame_count(num_steps: int, frame_skip: int) -> int:
    """Return the number of stored frames for a completed run."""
    if num_steps <= 0:
        return 1
    count = 1  # initial frame at t=0
    count += num_steps // frame_skip
    if num_steps % frame_skip != 0:
        count += 1  # final frame when last step is not on a skip boundary
    return count
