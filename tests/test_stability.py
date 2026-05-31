"""Tests for explicit solver stability checks."""

import pytest

from heat2d_solver.config import SimulationParams
from heat2d_solver.grid import Grid
from heat2d_solver.validation import (
    explicit_stability_limit,
    is_explicit_stable,
    validate_explicit_stability,
)
from heat2d_solver.config import SimulationConfig, SolverConfig


def _make_grid_and_config(dt: float) -> tuple[Grid, SimulationConfig]:
    params = SimulationParams(
        width=1.0,
        height=1.0,
        nx=51,
        ny=51,
        dt=dt,
        total_time=0.01,
        alpha=0.01,
    )
    grid = Grid.from_simulation_params(params)
    config = SimulationConfig(
        simulation=params,
        solver=SolverConfig(method="explicit"),
        initial_condition={"type": "uniform", "temperature": 0.0},
        boundary_conditions={},
    )
    return grid, config


def test_equal_spacing_stability_limit() -> None:
    grid, _ = _make_grid_and_config(dt=0.0001)
    expected = grid.dx**2 / (4.0 * 0.01)
    assert explicit_stability_limit(grid, 0.01) == pytest.approx(expected, rel=1e-10)


def test_is_explicit_stable_for_small_dt() -> None:
    grid, config = _make_grid_and_config(dt=0.0001)
    assert is_explicit_stable(grid, config.simulation.alpha, config.simulation.dt)


def test_validate_explicit_stability_raises_for_large_dt() -> None:
    grid, config = _make_grid_and_config(dt=0.02)
    with pytest.raises(ValueError, match="Unstable time step"):
        validate_explicit_stability(grid, config)
