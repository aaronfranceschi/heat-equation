"""Tests for extended configuration validation."""

from pathlib import Path

import pytest

from heat2d_solver.config import SimulationConfig
from heat2d_solver.validation import validate_simulation_config


EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"


def test_validate_command_path_loads_example() -> None:
    config = SimulationConfig.from_yaml(EXAMPLES_DIR / "gaussian.yaml")
    grid = validate_simulation_config(config)
    assert grid.nx == 150


def test_invalid_frame_skip_rejected() -> None:
    with pytest.raises(ValueError, match="frame_skip"):
        SimulationConfig.from_dict(
            {
                "simulation": {
                    "width": 1.0,
                    "height": 1.0,
                    "nx": 10,
                    "ny": 10,
                    "dt": 0.001,
                    "total_time": 0.01,
                    "alpha": 0.1,
                },
                "initial_condition": {"type": "uniform", "temperature": 0.0},
                "boundary_conditions": {},
                "output": {"frame_skip": 0},
            }
        )


def test_non_integer_time_ratio_rejected() -> None:
    config = SimulationConfig.from_dict(
        {
            "simulation": {
                "width": 1.0,
                "height": 1.0,
                "nx": 10,
                "ny": 10,
                "dt": 0.001,
                "total_time": 0.0145,
                "alpha": 0.1,
            },
            "initial_condition": {"type": "uniform", "temperature": 0.0},
            "boundary_conditions": {},
        }
    )
    with pytest.raises(ValueError, match="integer multiple"):
        _ = config.num_steps


def test_missing_initial_condition_fields_rejected() -> None:
    with pytest.raises(ValueError, match="missing required fields"):
        SimulationConfig.from_dict(
            {
                "simulation": {
                    "width": 1.0,
                    "height": 1.0,
                    "nx": 10,
                    "ny": 10,
                    "dt": 0.001,
                    "total_time": 0.01,
                    "alpha": 0.1,
                },
                "initial_condition": {"type": "gaussian"},
                "boundary_conditions": {},
            }
        )


def test_invalid_animation_format_rejected() -> None:
    with pytest.raises(ValueError, match="animation_format"):
        SimulationConfig.from_dict(
            {
                "simulation": {
                    "width": 1.0,
                    "height": 1.0,
                    "nx": 10,
                    "ny": 10,
                    "dt": 0.001,
                    "total_time": 0.01,
                    "alpha": 0.1,
                },
                "initial_condition": {"type": "uniform", "temperature": 0.0},
                "boundary_conditions": {},
                "output": {"animation_format": "avi"},
            }
        )
