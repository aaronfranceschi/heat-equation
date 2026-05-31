"""Crank-Nicolson finite difference solver placeholder."""

from __future__ import annotations

import numpy as np

from heat2d_solver.solvers.base import BaseSolver


class CrankNicolsonSolver(BaseSolver):
    """Crank-Nicolson solver (not yet implemented)."""

    def validate(self) -> None:
        """Crank-Nicolson validation is deferred until implementation."""
        return None

    def step(self, u: np.ndarray) -> np.ndarray:
        """Raise until the Crank-Nicolson solver is implemented."""
        raise NotImplementedError(
            "Crank-Nicolson solver is not yet implemented. Use solver.method: explicit."
        )
