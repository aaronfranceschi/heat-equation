"""Tests for the simulation runner."""

from pathlib import Path

import numpy as np
import pytest

from heat2d_solver.config import SimulationConfig
from heat2d_solver.simulation import SimulationRunner
from heat2d_solver.validation import expected_frame_count


EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"


def test_simulation_completes() -> None:
    config = SimulationConfig.from_yaml(EXAMPLES_DIR / "hotspot.yaml")
    config.simulation.nx = 40
    config.simulation.ny = 40
    config.simulation.total_time = 0.001
    config.output.frame_skip = 2

    runner = SimulationRunner(config)
    result = runner.run()

    assert result.final_temperature.shape == (40, 40)
    assert len(result.frames) >= 2
    assert len(result.times) == len(result.frames)
    assert result.times[0] == 0.0
    assert result.metadata["completed_steps"] == config.num_steps


def test_frames_are_stored_at_expected_intervals() -> None:
    config = SimulationConfig.from_yaml(EXAMPLES_DIR / "hotspot.yaml")
    config.simulation.nx = 30
    config.simulation.ny = 30
    config.simulation.total_time = 0.0005
    config.output.frame_skip = 5

    result = SimulationRunner(config).run()
    expected = expected_frame_count(config.num_steps, config.output.frame_skip)
    assert len(result.frames) == expected


def test_frames_not_stored_when_animation_disabled() -> None:
    config = SimulationConfig.from_yaml(EXAMPLES_DIR / "hotspot.yaml")
    config.simulation.nx = 20
    config.simulation.ny = 20
    config.simulation.total_time = 0.0001
    config.output.save_animation = False

    result = SimulationRunner(config).run()
    assert result.frames == []
    assert result.times == []


def test_final_output_has_correct_shape() -> None:
    config = SimulationConfig.from_yaml(EXAMPLES_DIR / "gaussian.yaml")
    config.simulation.nx = 25
    config.simulation.ny = 25
    config.simulation.total_time = 0.0002

    result = SimulationRunner(config).run()
    assert result.final_temperature.shape == (25, 25)
    assert not np.isnan(result.final_temperature).any()


def test_implicit_solver_rejected_at_startup() -> None:
    config = SimulationConfig.from_yaml(EXAMPLES_DIR / "gaussian.yaml")
    config.solver.method = "implicit"
    with pytest.raises(ValueError, match="not implemented"):
        SimulationRunner(config)
