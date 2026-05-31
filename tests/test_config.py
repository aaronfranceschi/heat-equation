"""Tests for configuration loading and validation."""

from pathlib import Path

import pytest

from heat2d_solver.config import SimulationConfig


EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"


def test_yaml_loads_gaussian_example() -> None:
    config = SimulationConfig.from_yaml(EXAMPLES_DIR / "gaussian.yaml")
    assert config.simulation.nx == 150
    assert config.simulation.ny == 150
    assert config.solver.method == "explicit"
    assert config.initial_condition["type"] == "gaussian"
    assert config.num_steps == 2000


def test_missing_required_simulation_field_raises() -> None:
    with pytest.raises(ValueError, match="Missing required simulation fields"):
        SimulationConfig.from_dict(
            {
                "simulation": {"width": 1.0, "height": 1.0, "nx": 10, "ny": 10},
                "initial_condition": {"type": "uniform", "temperature": 0},
                "boundary_conditions": {},
            }
        )


def test_missing_top_level_section_raises() -> None:
    with pytest.raises(ValueError, match="Missing required configuration sections"):
        SimulationConfig.from_dict({"simulation": {}})


def test_invalid_grid_size_raises() -> None:
    with pytest.raises(ValueError, match="at least 3"):
        SimulationConfig.from_dict(
            {
                "simulation": {
                    "width": 1.0,
                    "height": 1.0,
                    "nx": 2,
                    "ny": 2,
                    "dt": 0.001,
                    "total_time": 0.01,
                    "alpha": 0.1,
                },
                "initial_condition": {"type": "uniform", "temperature": 0},
                "boundary_conditions": {},
            }
        )
