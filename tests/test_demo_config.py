"""Tests for web demo configuration helpers."""

from heat2d_solver.demo_config import auto_total_time, build_demo_config, estimate_demo_duration, snap_total_time


def _demo_params(diffusion_rate: float) -> dict:
    return {
        "grid_size": 60,
        "heat_x": 0.5,
        "heat_y": 0.5,
        "peak_temperature": 100.0,
        "diffusion_rate": diffusion_rate,
        "boundary": "Fixed Temperature (Cold)",
    }


def test_wood_runs_longer_than_copper() -> None:
    wood = build_demo_config(_demo_params(0.015))
    copper = build_demo_config(_demo_params(0.13))
    assert wood.simulation.total_time > copper.simulation.total_time
    assert wood.simulation.total_time >= 5.0
    assert copper.simulation.total_time <= 2.0


def test_custom_duration_overrides_auto() -> None:
    params = _demo_params(0.10)
    params["simulation_duration"] = 3.0
    config = build_demo_config(params)
    assert abs(config.simulation.total_time - 3.0) < 0.02


def test_estimate_demo_duration_matches_build() -> None:
    alpha = 0.035
    grid_size = 60
    estimated = estimate_demo_duration(grid_size, alpha)
    built = build_demo_config(_demo_params(alpha))
    assert abs(estimated - built.simulation.total_time) < 1e-9


def test_auto_total_time_snaps_to_step_count() -> None:
    dt = 0.001
    total = auto_total_time(0.10, dt)
    steps = round(total / dt)
    assert abs(total - steps * dt) < 1e-12
