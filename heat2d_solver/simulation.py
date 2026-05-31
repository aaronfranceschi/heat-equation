"""Simulation orchestration for 2D heat equation solves."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from heat2d_solver.boundary_conditions import BoundaryConditionManager
from heat2d_solver.config import SimulationConfig
from heat2d_solver.grid import Grid
from heat2d_solver.initial_conditions import create_initial_condition
from heat2d_solver.solvers import create_solver
from heat2d_solver.validation import build_run_summary, validate_simulation_config

logger = logging.getLogger(__name__)


@dataclass
class SimulationResult:
    """Container for simulation outputs and metadata."""

    final_temperature: np.ndarray
    frames: list[np.ndarray]
    times: list[float]
    config: SimulationConfig
    metadata: dict[str, Any] = field(default_factory=dict)
    grid: Grid | None = None


class SimulationRunner:
    """Run a configured heat equation simulation."""

    def __init__(self, config: SimulationConfig) -> None:
        self.config = config
        self.grid = validate_simulation_config(config)
        self.boundary_manager = BoundaryConditionManager(config.boundary_conditions)
        self.solver = create_solver(config, self.grid, self.boundary_manager)

    def run(self) -> SimulationResult:
        """Execute the time integration and collect selected frames."""
        config = self.config
        u = create_initial_condition(self.grid, config.initial_condition)
        u = self.boundary_manager.apply(u)

        num_steps = config.num_steps
        frame_skip = config.output.frame_skip
        store_frames = config.output.save_animation
        max_frames = config.output.max_frames

        frames: list[np.ndarray] = []
        times: list[float] = []
        if store_frames:
            frames.append(u.copy())
            times.append(0.0)

        logger.info(
            "Starting simulation: %dx%d grid, %d steps, dt=%.3e",
            self.grid.nx,
            self.grid.ny,
            num_steps,
            config.simulation.dt,
        )

        current_time = 0.0
        frames_capped = False
        for step in range(1, num_steps + 1):
            u = self.solver.step(u)
            current_time = step * config.simulation.dt

            if store_frames and (step % frame_skip == 0 or step == num_steps):
                if len(frames) >= max_frames:
                    if not frames_capped:
                        logger.warning(
                            "Frame storage reached max_frames=%d; "
                            "later frames will replace the previous final frame.",
                            max_frames,
                        )
                        frames_capped = True
                    frames[-1] = u.copy()
                    times[-1] = current_time
                else:
                    frames.append(u.copy())
                    times.append(current_time)

        if np.isnan(u).any() or np.isinf(u).any():
            raise RuntimeError(
                "Simulation produced non-finite values. "
                "Reduce dt or verify boundary/initial conditions."
            )

        metadata = build_run_summary(config, self.grid)
        metadata["completed_steps"] = num_steps
        metadata["final_time"] = current_time
        metadata["num_frames"] = len(frames)
        metadata["frames_capped"] = frames_capped
        metadata["temperature_min"] = float(np.min(u))
        metadata["temperature_max"] = float(np.max(u))
        metadata["temperature_mean"] = float(np.mean(u))

        logger.info(
            "Simulation complete: t=%.6f, T range [%.4f, %.4f]",
            current_time,
            metadata["temperature_min"],
            metadata["temperature_max"],
        )

        return SimulationResult(
            final_temperature=u,
            frames=frames,
            times=times,
            config=config,
            metadata=metadata,
            grid=self.grid,
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> SimulationRunner:
        """Create a runner from a YAML configuration file."""
        config = SimulationConfig.from_yaml(path)
        return cls(config)


def resolve_output_directory(
    config: SimulationConfig,
    *,
    timestamp: bool = True,
    override: Path | None = None,
) -> Path:
    """Resolve the directory where run artifacts should be written."""
    base = Path(override) if override is not None else Path(config.output.directory)

    if not timestamp:
        return base

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if base.name.startswith("run_") or base == Path("outputs"):
        return Path("outputs") / f"run_{stamp}"
    return base.parent / f"{base.name}_{stamp}"
