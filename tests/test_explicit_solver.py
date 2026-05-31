"""Tests for the explicit finite difference solver."""

import numpy as np
import pytest

from heat2d_solver.boundary_conditions import BoundaryConditionManager
from heat2d_solver.config import SimulationConfig, SimulationParams, SolverConfig
from heat2d_solver.grid import Grid
from heat2d_solver.solvers.explicit import ExplicitSolver


def _make_solver(dt: float = 0.0001) -> ExplicitSolver:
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
        solver=SolverConfig(),
        initial_condition={"type": "uniform", "temperature": 0.0},
        boundary_conditions={
            "left": {"type": "dirichlet", "value": 0.0},
            "right": {"type": "dirichlet", "value": 0.0},
            "top": {"type": "dirichlet", "value": 0.0},
            "bottom": {"type": "dirichlet", "value": 0.0},
        },
    )
    boundary_manager = BoundaryConditionManager(config.boundary_conditions)
    solver = ExplicitSolver(
        grid=grid,
        alpha=params.alpha,
        dt=dt,
        boundary_manager=boundary_manager,
        config=config,
    )
    solver.validate()
    return solver


def test_output_shape_matches_input() -> None:
    solver = _make_solver()
    u = np.zeros((51, 51))
    u[25, 25] = 100.0
    u = solver.apply_boundaries(u)
    result = solver.step(u)
    assert result.shape == u.shape


def test_no_nan_values() -> None:
    solver = _make_solver()
    u = np.zeros((51, 51))
    u[25, 25] = 100.0
    u = solver.apply_boundaries(u)
    for _ in range(20):
        u = solver.step(u)
    assert not np.isnan(u).any()


def test_heat_diffuses_outward() -> None:
    solver = _make_solver()
    u = np.zeros((51, 51))
    u[25, 25] = 100.0
    u = solver.apply_boundaries(u)
    initial_center = u[25, 25]
    for _ in range(50):
        u = solver.step(u)
    assert u[25, 25] < initial_center
    assert u[24, 25] > 0.0
    assert u[26, 25] > 0.0


def test_stable_dt_passes_validation() -> None:
    solver = _make_solver(dt=0.0001)
    solver.validate()


def test_unstable_dt_raises_value_error() -> None:
    with pytest.raises(ValueError, match="Unstable time step"):
        _make_solver(dt=0.02)
