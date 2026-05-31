"""Numerical correctness tests for the explicit heat equation solver."""

import numpy as np
import pytest

from heat2d_solver.boundary_conditions import BoundaryConditionManager
from heat2d_solver.config import SimulationConfig, SimulationParams, SolverConfig
from heat2d_solver.grid import Grid
from heat2d_solver.simulation import SimulationRunner
from heat2d_solver.solvers import create_solver


def _dirichlet_solver(nx: int, ny: int, dt: float, alpha: float):
    params = SimulationParams(1.0, 1.0, nx, ny, dt, dt * 100, alpha)
    grid = Grid.from_simulation_params(params)
    config = SimulationConfig(
        simulation=params,
        solver=SolverConfig(method="explicit"),
        initial_condition={"type": "uniform", "temperature": 0.0},
        boundary_conditions={
            "left": {"type": "dirichlet", "value": 0.0},
            "right": {"type": "dirichlet", "value": 0.0},
            "top": {"type": "dirichlet", "value": 0.0},
            "bottom": {"type": "dirichlet", "value": 0.0},
        },
    )
    boundary_manager = BoundaryConditionManager(config.boundary_conditions)
    solver = create_solver(config, grid, boundary_manager)
    return grid, solver, boundary_manager, config.num_steps


def test_separable_mode_decays_toward_zero() -> None:
    """A discrete sine mode on Dirichlet boundaries should decay, not grow."""
    grid, solver, boundary_manager, num_steps = _dirichlet_solver(51, 51, 0.0001, 0.01)
    xx, yy = grid.meshgrid()
    u = np.sin(np.pi * xx) * np.sin(np.pi * yy)
    u = boundary_manager.apply(u)
    initial_peak = float(u.max())

    for _ in range(num_steps):
        u = solver.step(u)

    assert u.max() < initial_peak
    assert u.min() >= -1e-12
    assert np.allclose(u[0, :], 0.0, atol=1e-10)
    assert np.allclose(u[-1, :], 0.0, atol=1e-10)


def test_all_neumann_preserves_mean_temperature() -> None:
    config = SimulationConfig.from_dict(
        {
            "simulation": {
                "width": 1.0,
                "height": 1.0,
                "nx": 41,
                "ny": 41,
                "dt": 0.0001,
                "total_time": 0.01,
                "alpha": 0.01,
            },
            "solver": {"method": "explicit"},
            "initial_condition": {"type": "uniform", "temperature": 5.0},
            "boundary_conditions": {
                "left": {"type": "neumann"},
                "right": {"type": "neumann"},
                "top": {"type": "neumann"},
                "bottom": {"type": "neumann"},
            },
            "output": {"save_animation": False},
        }
    )
    result = SimulationRunner(config).run()
    assert result.final_temperature.mean() == pytest.approx(5.0, rel=1e-3, abs=1e-3)
