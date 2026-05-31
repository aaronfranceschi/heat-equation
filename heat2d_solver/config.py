"""Configuration dataclasses and YAML loading for heat equation simulations."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


REQUIRED_SIMULATION_FIELDS = ("width", "height", "nx", "ny", "dt", "total_time", "alpha")
REQUIRED_TOP_LEVEL_SECTIONS = ("simulation", "initial_condition", "boundary_conditions")
VALID_ANIMATION_FORMATS = frozenset({"gif", "mp4"})
KNOWN_SOLVER_METHODS = frozenset({"explicit", "implicit", "crank_nicolson"})

INITIAL_CONDITION_REQUIRED_KEYS: dict[str, tuple[str, ...]] = {
    "uniform": ("temperature",),
    "hotspot": ("x", "y", "temperature", "radius"),
    "gaussian": ("center_x", "center_y", "peak_temperature", "sigma"),
    "multiple_hotspots": ("hotspots",),
    "random": (),
    "custom_matrix": ("path",),
}


@dataclass
class SimulationParams:
    """Physical and numerical parameters for the simulation domain."""

    width: float
    height: float
    nx: int
    ny: int
    dt: float
    total_time: float
    alpha: float


@dataclass
class SolverConfig:
    """Solver selection and related options."""

    method: str = "explicit"


@dataclass
class OutputConfig:
    """Output and export settings."""

    directory: str = "outputs"
    save_final_image: bool = True
    save_animation: bool = True
    save_data: bool = True
    animation_format: str = "gif"
    frame_interval: int = 30
    frame_skip: int = 5
    max_frames: int = 500
    vmin: float | None = None
    vmax: float | None = None


@dataclass
class SimulationConfig:
    """Complete simulation configuration loaded from YAML or constructed directly."""

    simulation: SimulationParams
    solver: SolverConfig
    initial_condition: dict[str, Any]
    boundary_conditions: dict[str, Any]
    output: OutputConfig = field(default_factory=OutputConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> SimulationConfig:
        """Load and validate a simulation configuration from a YAML file."""
        config_path = Path(path)
        if not config_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_path}")

        with config_path.open("r", encoding="utf-8") as handle:
            raw = yaml.safe_load(handle)

        if not isinstance(raw, dict):
            raise ValueError(f"Configuration file must contain a YAML mapping: {config_path}")

        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> SimulationConfig:
        """Parse a raw dictionary into a validated SimulationConfig."""
        _validate_top_level(raw)

        simulation_raw = raw["simulation"]
        if not isinstance(simulation_raw, dict):
            raise ValueError("'simulation' section must be a mapping")

        missing = [key for key in REQUIRED_SIMULATION_FIELDS if key not in simulation_raw]
        if missing:
            raise ValueError(f"Missing required simulation fields: {', '.join(missing)}")

        simulation = SimulationParams(
            width=float(simulation_raw["width"]),
            height=float(simulation_raw["height"]),
            nx=int(simulation_raw["nx"]),
            ny=int(simulation_raw["ny"]),
            dt=float(simulation_raw["dt"]),
            total_time=float(simulation_raw["total_time"]),
            alpha=float(simulation_raw["alpha"]),
        )
        _validate_simulation_params(simulation)

        solver_raw = raw.get("solver", {})
        if not isinstance(solver_raw, dict):
            raise ValueError("'solver' section must be a mapping")
        solver = SolverConfig(method=str(solver_raw.get("method", "explicit")).lower())
        _validate_solver_config(solver)

        initial_condition = raw["initial_condition"]
        if not isinstance(initial_condition, dict):
            raise ValueError("'initial_condition' section must be a mapping")
        if "type" not in initial_condition:
            raise ValueError("'initial_condition' must include a 'type' field")
        _validate_initial_condition_keys(initial_condition)

        boundary_conditions = raw["boundary_conditions"]
        if not isinstance(boundary_conditions, dict):
            raise ValueError("'boundary_conditions' section must be a mapping")

        output_raw = raw.get("output", {})
        if not isinstance(output_raw, dict):
            raise ValueError("'output' section must be a mapping")
        output = OutputConfig(
            directory=str(output_raw.get("directory", "outputs")),
            save_final_image=bool(output_raw.get("save_final_image", True)),
            save_animation=bool(output_raw.get("save_animation", True)),
            save_data=bool(output_raw.get("save_data", True)),
            animation_format=str(output_raw.get("animation_format", "gif")).lower(),
            frame_interval=int(output_raw.get("frame_interval", 30)),
            frame_skip=int(output_raw.get("frame_skip", 5)),
            max_frames=int(output_raw.get("max_frames", 500)),
            vmin=_optional_float(output_raw.get("vmin")),
            vmax=_optional_float(output_raw.get("vmax")),
        )
        _validate_output_config(output)

        return cls(
            simulation=simulation,
            solver=solver,
            initial_condition=initial_condition,
            boundary_conditions=boundary_conditions,
            output=output,
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert the configuration back to a plain dictionary."""
        return {
            "simulation": {
                "width": self.simulation.width,
                "height": self.simulation.height,
                "nx": self.simulation.nx,
                "ny": self.simulation.ny,
                "dt": self.simulation.dt,
                "total_time": self.simulation.total_time,
                "alpha": self.simulation.alpha,
            },
            "solver": {"method": self.solver.method},
            "initial_condition": self.initial_condition,
            "boundary_conditions": self.boundary_conditions,
            "output": {
                "directory": self.output.directory,
                "save_final_image": self.output.save_final_image,
                "save_animation": self.output.save_animation,
                "save_data": self.output.save_data,
                "animation_format": self.output.animation_format,
                "frame_interval": self.output.frame_interval,
                "frame_skip": self.output.frame_skip,
                "max_frames": self.output.max_frames,
                "vmin": self.output.vmin,
                "vmax": self.output.vmax,
            },
        }

    @property
    def num_steps(self) -> int:
        """Return the number of time steps, rounded when ``total_time / dt`` is near-integer."""
        ratio = self.simulation.total_time / self.simulation.dt
        steps = int(round(ratio))
        if steps < 1:
            raise ValueError(
                "total_time is smaller than dt; at least one time step is required."
            )
        if abs(ratio - steps) > 1e-6:
            simulated = steps * self.simulation.dt
            raise ValueError(
                "total_time must be an integer multiple of dt. "
                f"Got total_time={self.simulation.total_time}, dt={self.simulation.dt}, "
                f"nearest integer step count={steps} (simulated time {simulated} s)."
            )
        return steps

    @property
    def simulated_time(self) -> float:
        """Return the actual simulated duration ``num_steps * dt``."""
        return self.num_steps * self.simulation.dt


def _validate_top_level(raw: dict[str, Any]) -> None:
    """Ensure required top-level YAML sections are present."""
    missing = [key for key in REQUIRED_TOP_LEVEL_SECTIONS if key not in raw]
    if missing:
        raise ValueError(f"Missing required configuration sections: {', '.join(missing)}")


def _validate_simulation_params(params: SimulationParams) -> None:
    """Validate simulation parameter ranges."""
    if params.width <= 0 or params.height <= 0:
        raise ValueError("Domain width and height must be positive")
    if params.nx < 3 or params.ny < 3:
        raise ValueError("Grid dimensions nx and ny must be at least 3")
    if params.dt <= 0:
        raise ValueError("Time step dt must be positive")
    if params.total_time <= 0:
        raise ValueError("total_time must be positive")
    if params.alpha <= 0:
        raise ValueError("Thermal diffusivity alpha must be positive")


def _validate_solver_config(solver: SolverConfig) -> None:
    """Validate solver name at parse time."""
    if solver.method not in KNOWN_SOLVER_METHODS:
        supported = ", ".join(sorted(KNOWN_SOLVER_METHODS))
        raise ValueError(f"Unknown solver method '{solver.method}'. Supported: {supported}")


def _validate_initial_condition_keys(initial_condition: dict[str, Any]) -> None:
    """Validate required keys for the selected initial condition type."""
    ic_type = str(initial_condition.get("type", "")).lower()
    required = INITIAL_CONDITION_REQUIRED_KEYS.get(ic_type)
    if required is None:
        supported = ", ".join(sorted(INITIAL_CONDITION_REQUIRED_KEYS))
        raise ValueError(f"Unknown initial condition type '{ic_type}'. Supported: {supported}")

    missing = [key for key in required if key not in initial_condition]
    if missing:
        raise ValueError(
            f"initial_condition type '{ic_type}' missing required fields: {', '.join(missing)}"
        )


def _validate_output_config(output: OutputConfig) -> None:
    """Validate output-related settings."""
    if output.frame_skip < 1:
        raise ValueError("output.frame_skip must be >= 1")
    if output.frame_interval < 1:
        raise ValueError("output.frame_interval must be >= 1")
    if output.max_frames < 2:
        raise ValueError("output.max_frames must be >= 2")
    if output.animation_format not in VALID_ANIMATION_FORMATS:
        supported = ", ".join(sorted(VALID_ANIMATION_FORMATS))
        raise ValueError(
            f"output.animation_format must be one of: {supported}. "
            f"Got '{output.animation_format}'."
        )


def _optional_float(value: Any) -> float | None:
    """Convert a value to float when present."""
    if value is None:
        return None
    return float(value)
