"""Initial temperature field generators."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from heat2d_solver.config import INITIAL_CONDITION_REQUIRED_KEYS
from heat2d_solver.grid import Grid


def validate_initial_condition(config: dict[str, Any], grid: Grid) -> None:
    """Validate that an initial condition can be constructed for the grid."""
    ic_type = str(config.get("type", "")).lower()
    if ic_type not in INITIAL_CONDITION_REQUIRED_KEYS:
        supported = ", ".join(sorted(INITIAL_CONDITION_REQUIRED_KEYS))
        raise ValueError(f"Unknown initial condition type '{ic_type}'. Supported: {supported}")

    if ic_type == "custom_matrix":
        path = Path(config["path"])
        if not path.exists():
            raise FileNotFoundError(f"Custom initial condition file not found: {path}")
        field = np.load(path) if path.suffix.lower() == ".npy" else np.loadtxt(path, delimiter=",")
        field = np.asarray(field, dtype=float)
        if field.shape != grid.shape:
            raise ValueError(
                f"Custom matrix shape {field.shape} does not match grid shape {grid.shape}"
            )


def create_initial_condition(grid: Grid, config: dict[str, Any]) -> np.ndarray:
    """Build an initial temperature field from a configuration mapping."""
    ic_type = str(config.get("type", "")).lower()
    builders = {
        "uniform": _uniform,
        "hotspot": _hotspot,
        "gaussian": _gaussian,
        "multiple_hotspots": _multiple_hotspots,
        "random": _random,
        "custom_matrix": _custom_matrix,
    }
    if ic_type not in builders:
        supported = ", ".join(sorted(builders))
        raise ValueError(f"Unknown initial condition type '{ic_type}'. Supported: {supported}")
    return builders[ic_type](grid, config)


def _uniform(grid: Grid, config: dict[str, Any]) -> np.ndarray:
    temperature = float(config.get("temperature", 0.0))
    return np.full(grid.shape, temperature, dtype=float)


def _hotspot(grid: Grid, config: dict[str, Any]) -> np.ndarray:
    x0 = float(config["x"]) * grid.width
    y0 = float(config["y"]) * grid.height
    temperature = float(config["temperature"])
    radius = float(config["radius"]) * min(grid.width, grid.height)
    background = float(config.get("background_temperature", 0.0))

    xx, yy = grid.meshgrid()
    distance = np.sqrt((xx - x0) ** 2 + (yy - y0) ** 2)
    field = np.full(grid.shape, background, dtype=float)
    field[distance <= radius] = temperature
    return field


def _gaussian(grid: Grid, config: dict[str, Any]) -> np.ndarray:
    center_x = float(config["center_x"]) * grid.width
    center_y = float(config["center_y"]) * grid.height
    peak = float(config["peak_temperature"])
    sigma = float(config["sigma"]) * min(grid.width, grid.height)
    background = float(config.get("background_temperature", 0.0))

    if sigma <= 0:
        raise ValueError("Gaussian initial condition requires sigma > 0")

    xx, yy = grid.meshgrid()
    exponent = -((xx - center_x) ** 2 + (yy - center_y) ** 2) / (2.0 * sigma**2)
    return background + peak * np.exp(exponent)


def _multiple_hotspots(grid: Grid, config: dict[str, Any]) -> np.ndarray:
    background = float(config.get("background_temperature", 0.0))
    field = np.full(grid.shape, background, dtype=float)
    hotspots = config.get("hotspots", [])
    if not hotspots:
        raise ValueError("'multiple_hotspots' requires a non-empty 'hotspots' list")

    for index, hotspot in enumerate(hotspots):
        if not isinstance(hotspot, dict):
            raise ValueError(f"initial_condition.hotspots[{index}] must be a mapping")
        missing = [key for key in ("x", "y", "temperature", "radius") if key not in hotspot]
        if missing:
            raise ValueError(
                f"initial_condition.hotspots[{index}] missing fields: {', '.join(missing)}"
            )
        piece = _hotspot(
            grid,
            {
                "x": hotspot["x"],
                "y": hotspot["y"],
                "temperature": hotspot["temperature"],
                "radius": hotspot["radius"],
                "background_temperature": background,
            },
        )
        field = np.maximum(field, piece)
    return field


def _random(grid: Grid, config: dict[str, Any]) -> np.ndarray:
    min_temperature = float(config.get("min_temperature", 0.0))
    max_temperature = float(config.get("max_temperature", 1.0))
    if min_temperature > max_temperature:
        raise ValueError("min_temperature must be <= max_temperature")

    seed = config.get("seed")
    rng = np.random.default_rng(seed)
    return rng.uniform(min_temperature, max_temperature, size=grid.shape)


def _custom_matrix(grid: Grid, config: dict[str, Any]) -> np.ndarray:
    path = Path(config["path"])
    if not path.exists():
        raise FileNotFoundError(f"Custom initial condition file not found: {path}")

    if path.suffix.lower() == ".npy":
        field = np.load(path)
    elif path.suffix.lower() == ".csv":
        field = np.loadtxt(path, delimiter=",")
    else:
        raise ValueError("custom_matrix supports .npy and .csv files only")

    field = np.asarray(field, dtype=float)
    if field.shape != grid.shape:
        raise ValueError(
            f"Custom matrix shape {field.shape} does not match grid shape {grid.shape}"
        )
    return field
