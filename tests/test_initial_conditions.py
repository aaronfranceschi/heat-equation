"""Tests for initial condition generators."""

import numpy as np
import pytest

from heat2d_solver.config import SimulationParams
from heat2d_solver.grid import Grid
from heat2d_solver.initial_conditions import create_initial_condition


def _make_grid(nx: int = 51, ny: int = 51) -> Grid:
    params = SimulationParams(
        width=1.0,
        height=1.0,
        nx=nx,
        ny=ny,
        dt=0.0001,
        total_time=0.01,
        alpha=0.01,
    )
    return Grid.from_simulation_params(params)


def test_uniform_field_is_constant() -> None:
    grid = _make_grid()
    field = create_initial_condition(grid, {"type": "uniform", "temperature": 42.0})
    assert np.allclose(field, 42.0)


def test_hotspot_creates_hot_area() -> None:
    grid = _make_grid()
    field = create_initial_condition(
        grid,
        {
            "type": "hotspot",
            "x": 0.5,
            "y": 0.5,
            "temperature": 100.0,
            "radius": 0.1,
            "background_temperature": 0.0,
        },
    )
    center_index = grid.nx // 2
    assert field[center_index, center_index] == 100.0
    assert field[0, 0] == 0.0


def test_gaussian_maximum_near_center() -> None:
    grid = _make_grid()
    field = create_initial_condition(
        grid,
        {
            "type": "gaussian",
            "center_x": 0.5,
            "center_y": 0.5,
            "peak_temperature": 100.0,
            "sigma": 0.08,
            "background_temperature": 0.0,
        },
    )
    center_index = grid.nx // 2
    assert field[center_index, center_index] == pytest.approx(field.max(), rel=1e-3)


def test_random_field_respects_bounds() -> None:
    grid = _make_grid()
    field = create_initial_condition(
        grid,
        {
            "type": "random",
            "min_temperature": 5.0,
            "max_temperature": 10.0,
            "seed": 123,
        },
    )
    assert field.min() >= 5.0
    assert field.max() <= 10.0
