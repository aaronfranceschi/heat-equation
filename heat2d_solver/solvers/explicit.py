"""Explicit forward-time central-space (FTCS) finite difference solver."""

from __future__ import annotations

import numpy as np

from heat2d_solver.config import SimulationConfig
from heat2d_solver.solvers.base import BaseSolver
from heat2d_solver.validation import validate_explicit_stability


class ExplicitSolver(BaseSolver):
    """Vectorized explicit FTCS solver for the 2D heat equation.

    Interior nodes are updated with the standard five-point Laplacian stencil.
    Boundary values from the previous time level enter the stencil; boundary
    conditions are then re-applied to the updated field.
    """

    def __init__(self, *args, config: SimulationConfig | None = None, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._config = config

    def validate(self) -> None:
        """Ensure the explicit time step satisfies the CFL stability condition."""
        if self._config is not None:
            validate_explicit_stability(self.grid, self._config)
            return

        from heat2d_solver.validation import is_explicit_stable

        if not is_explicit_stable(self.grid, self.alpha, self.dt):
            raise ValueError(
                "Unstable time step for explicit solver. Reduce dt or use an implicit solver."
            )

    def step(self, u: np.ndarray) -> np.ndarray:
        """Perform one explicit FTCS update on interior grid points."""
        dx2 = self.grid.dx**2
        dy2 = self.grid.dy**2
        factor = self.alpha * self.dt

        u_new = u.copy()
        interior = u[1:-1, 1:-1]
        laplacian_x = (u[2:, 1:-1] - 2.0 * interior + u[:-2, 1:-1]) / dx2
        laplacian_y = (u[1:-1, 2:] - 2.0 * interior + u[1:-1, :-2]) / dy2
        u_new[1:-1, 1:-1] = interior + factor * (laplacian_x + laplacian_y)

        return self.apply_boundaries(u_new)
