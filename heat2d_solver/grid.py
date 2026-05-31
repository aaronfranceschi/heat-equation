"""Spatial grid definition for 2D heat equation simulations."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from heat2d_solver.config import SimulationParams


@dataclass(frozen=True)
class Grid:
    """Structured 2D grid with uniform spacing.

    Temperature arrays use shape ``(nx, ny)`` where the first index corresponds
    to the x coordinate and the second index to the y coordinate. Node ``i``
    along x is located at ``x[i] = i * dx`` with ``dx = width / (nx - 1)``.
    """

    width: float
    height: float
    nx: int
    ny: int
    dx: float
    dy: float
    x: np.ndarray
    y: np.ndarray

    @classmethod
    def from_simulation_params(cls, params: SimulationParams) -> Grid:
        """Create a grid from simulation parameters."""
        dx = params.width / (params.nx - 1)
        dy = params.height / (params.ny - 1)
        x = np.linspace(0.0, params.width, params.nx)
        y = np.linspace(0.0, params.height, params.ny)
        return cls(
            width=params.width,
            height=params.height,
            nx=params.nx,
            ny=params.ny,
            dx=dx,
            dy=dy,
            x=x,
            y=y,
        )

    @property
    def shape(self) -> tuple[int, int]:
        """Return the temperature array shape ``(nx, ny)``."""
        return self.nx, self.ny

    def meshgrid(self) -> tuple[np.ndarray, np.ndarray]:
        """Return 2D coordinate meshes with ``indexing='ij'``."""
        return np.meshgrid(self.x, self.y, indexing="ij")
