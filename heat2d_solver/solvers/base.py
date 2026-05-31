"""Abstract base class for heat equation time-stepping solvers."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from heat2d_solver.boundary_conditions import BoundaryConditionManager
from heat2d_solver.grid import Grid


class BaseSolver(ABC):
    """Abstract finite-difference solver interface."""

    def __init__(
        self,
        grid: Grid,
        alpha: float,
        dt: float,
        boundary_manager: BoundaryConditionManager,
    ) -> None:
        self.grid = grid
        self.alpha = alpha
        self.dt = dt
        self.boundary_manager = boundary_manager

    @abstractmethod
    def step(self, u: np.ndarray) -> np.ndarray:
        """Advance the temperature field by one time step."""

    @abstractmethod
    def validate(self) -> None:
        """Validate solver-specific requirements such as stability."""

    def apply_boundaries(self, u: np.ndarray) -> np.ndarray:
        """Apply boundary conditions to a temperature field."""
        return self.boundary_manager.apply(u)
