"""Shared demo configuration builder for the web UI."""

from __future__ import annotations

from typing import Any

from heat2d_solver.config import OutputConfig, SimulationConfig, SimulationParams, SolverConfig
from heat2d_solver.grid import Grid
from heat2d_solver.validation import explicit_stability_limit

BOUNDARY_OPTIONS: dict[str, tuple[str, float]] = {
    "Fixed Temperature (Cold)": ("dirichlet", 0.0),
    "Insulated Edges": ("neumann", 0.0),
    "Periodic (Wrapping)": ("periodic", 0.0),
}

GAUSSIAN_SIGMA = 0.15
DURATION_LENGTH_SCALE = 0.5
DURATION_FACTOR = 0.65
DURATION_MIN = 0.08
DURATION_MAX = 20.0


def estimate_demo_duration(grid_size: int, alpha: float) -> float:
    """Return the recommended simulation duration for a grid size and diffusivity."""
    preview = Grid.from_simulation_params(
        SimulationParams(1.0, 1.0, grid_size, grid_size, 1e-5, 0.01, alpha)
    )
    return auto_total_time(alpha, stable_dt(preview, alpha))


def auto_total_time(alpha: float, dt: float) -> float:
    """Pick a simulation duration that shows useful spread for the given diffusivity."""
    characteristic = (DURATION_LENGTH_SCALE**2) / alpha
    total_time = max(DURATION_MIN, min(DURATION_MAX, characteristic * DURATION_FACTOR))
    return snap_total_time(total_time, dt)


def stable_dt(grid: Grid, alpha: float) -> float:
    """Return a stable explicit time step for the given grid and diffusivity."""
    return explicit_stability_limit(grid, alpha) * 0.45


def snap_total_time(total_time: float, dt: float) -> float:
    """Snap duration to an integer number of steps."""
    steps = max(1, int(round(total_time / dt)))
    return steps * dt


def build_boundary_conditions(label: str) -> dict[str, dict[str, Any]]:
    """Build uniform boundary conditions from a demo UI label."""
    bc_type, value = BOUNDARY_OPTIONS[label]
    if bc_type == "dirichlet":
        spec: dict[str, Any] = {"type": "dirichlet", "value": value}
    else:
        spec = {"type": bc_type}
    return {"left": spec, "right": spec, "top": spec, "bottom": spec}


def build_demo_config(params: dict[str, Any]) -> SimulationConfig:
    """Construct a SimulationConfig from demo UI parameters."""
    grid_size = int(params["grid_size"])
    alpha = float(params["diffusion_rate"])

    preview = Grid.from_simulation_params(
        SimulationParams(1.0, 1.0, grid_size, grid_size, 1e-5, 0.01, alpha)
    )
    dt = stable_dt(preview, alpha)
    total_time = auto_total_time(alpha, dt)
    if params.get("simulation_duration") is not None:
        total_time = snap_total_time(float(params["simulation_duration"]), dt)
    frame_skip = max(1, int(round(total_time / dt / 80)))
    peak = float(params["peak_temperature"])

    return SimulationConfig(
        simulation=SimulationParams(1.0, 1.0, grid_size, grid_size, dt, total_time, alpha),
        solver=SolverConfig(method="explicit"),
        initial_condition={
            "type": "gaussian",
            "center_x": float(params["heat_x"]),
            "center_y": float(params["heat_y"]),
            "peak_temperature": peak,
            "sigma": GAUSSIAN_SIGMA,
            "background_temperature": 0.0,
        },
        boundary_conditions=build_boundary_conditions(str(params["boundary"])),
        output=OutputConfig(
            save_final_image=False,
            save_animation=True,
            save_data=False,
            animation_format="mp4",
            frame_interval=50,
            frame_skip=frame_skip,
            max_frames=300,
            vmin=0.0,
            vmax=peak,
        ),
    )


def demo_params_from_defaults() -> dict[str, Any]:
    """Return default demo parameters matching the product mockup."""
    return {
        "grid_size": 60,
        "heat_x": 0.5,
        "heat_y": 0.5,
        "peak_temperature": 100.0,
        "diffusion_rate": 0.10,
        "boundary": "Fixed Temperature (Cold)",
    }
