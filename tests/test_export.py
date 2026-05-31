"""Tests for export utilities."""

from pathlib import Path

import numpy as np
import pytest

from heat2d_solver.config import SimulationConfig
from heat2d_solver.export import export_simulation_results
from heat2d_solver.simulation import SimulationRunner


EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"


@pytest.fixture
def small_result(tmp_path: Path):
    config = SimulationConfig.from_yaml(EXAMPLES_DIR / "hotspot.yaml")
    config.simulation.nx = 20
    config.simulation.ny = 20
    config.simulation.total_time = 0.0001
    config.output.frame_skip = 5
    config.output.save_animation = False
    result = SimulationRunner(config).run()
    return result, tmp_path


def test_export_writes_core_artifacts(small_result) -> None:
    result, tmp_path = small_result
    saved = export_simulation_results(result, tmp_path)

    assert saved["config"].exists()
    assert saved["summary"].exists()
    assert saved["final_image"].exists()
    assert saved["npy"].exists()
    assert saved["csv"].exists()

    csv_data = np.loadtxt(saved["csv"], delimiter=",")
    assert csv_data.shape == result.final_temperature.shape
