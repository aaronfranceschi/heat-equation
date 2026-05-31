"""Export utilities for simulation outputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from heat2d_solver.config import SimulationConfig
from heat2d_solver.grid import Grid
from heat2d_solver.simulation import SimulationResult
from heat2d_solver.visualization import animate_heatmap, plot_heatmap


def save_temperature_npy(temperature: np.ndarray, path: str | Path) -> Path:
    """Save a temperature array to a NumPy .npy file."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, temperature)
    return output_path


def save_temperature_csv(temperature: np.ndarray, path: str | Path) -> Path:
    """Save a temperature array to a CSV file."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(output_path, temperature, delimiter=",")
    return output_path


def save_config_copy(config: SimulationConfig, path: str | Path) -> Path:
    """Write a copy of the simulation configuration to YAML."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config.to_dict(), handle, sort_keys=False)
    return output_path


def save_summary_json(metadata: dict[str, Any], path: str | Path) -> Path:
    """Save simulation metadata to a JSON summary file."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    def _json_default(value: Any) -> Any:
        if isinstance(value, (np.integer, np.floating)):
            return value.item()
        raise TypeError(f"Object of type {type(value)!r} is not JSON serializable")

    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, default=_json_default)
    return output_path


def save_final_image(
    temperature: np.ndarray,
    grid: Grid,
    path: str | Path,
    vmin: float | None = None,
    vmax: float | None = None,
) -> Path:
    """Save a final-state heatmap image."""
    output_path = Path(path)
    plot_heatmap(
        temperature,
        grid,
        title="Final Temperature Field",
        output_path=output_path,
        vmin=vmin,
        vmax=vmax,
    )
    return output_path


def save_animation(
    result: SimulationResult,
    path: str | Path,
    frame_interval: int = 30,
    vmin: float | None = None,
    vmax: float | None = None,
) -> Path:
    """Save an animation from stored simulation frames."""
    if result.grid is None:
        raise ValueError("SimulationResult must include a grid to save animation")

    output_path = Path(path)
    animate_heatmap(
        result.frames,
        result.times,
        result.grid,
        output_path,
        frame_interval=frame_interval,
        vmin=vmin,
        vmax=vmax,
    )
    return output_path


def export_simulation_results(result: SimulationResult, output_dir: str | Path) -> dict[str, Path]:
    """Export all configured artifacts for a completed simulation."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    config = result.config
    grid = result.grid
    if grid is None:
        raise ValueError("SimulationResult must include a grid for export")

    saved: dict[str, Path] = {}
    metadata = dict(result.metadata)
    metadata["output_directory"] = str(output_path.resolve())
    saved["config"] = save_config_copy(config, output_path / "config.yaml")
    saved["summary"] = save_summary_json(metadata, output_path / "summary.json")

    if config.output.save_final_image:
        saved["final_image"] = save_final_image(
            result.final_temperature,
            grid,
            output_path / "final_temperature.png",
            vmin=config.output.vmin,
            vmax=config.output.vmax,
        )

    if config.output.save_data:
        saved["npy"] = save_temperature_npy(
            result.final_temperature,
            output_path / "final_temperature.npy",
        )
        saved["csv"] = save_temperature_csv(
            result.final_temperature,
            output_path / "final_temperature.csv",
        )

    if config.output.save_animation and result.frames:
        animation_name = (
            "animation.mp4"
            if config.output.animation_format == "mp4"
            else "animation.gif"
        )
        saved["animation"] = save_animation(
            result,
            output_path / animation_name,
            frame_interval=config.output.frame_interval,
            vmin=config.output.vmin,
            vmax=config.output.vmax,
        )

    return saved
