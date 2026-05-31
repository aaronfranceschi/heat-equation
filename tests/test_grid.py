"""Tests for grid spacing calculations."""

from heat2d_solver.config import SimulationParams
from heat2d_solver.grid import Grid


def test_dx_dy_calculated_correctly() -> None:
    params = SimulationParams(
        width=2.0,
        height=3.0,
        nx=101,
        ny=151,
        dt=0.001,
        total_time=0.1,
        alpha=0.01,
    )
    grid = Grid.from_simulation_params(params)
    assert grid.dx == 2.0 / 100
    assert grid.dy == 3.0 / 150
    assert grid.x[0] == 0.0
    assert grid.x[-1] == 2.0
    assert grid.y[-1] == 3.0
    assert grid.shape == (101, 151)
