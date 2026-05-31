"""Implicit finite difference solver placeholder."""

from __future__ import annotations

import numpy as np

from heat2d_solver.solvers.base import BaseSolver


class ImplicitSolver(BaseSolver):
    """Backward Euler implicit solver (not yet implemented)."""

    def validate(self) -> None:
        """Implicit solvers are unconditionally stable for this scheme."""
        return None

    def step(self, u: np.ndarray) -> np.ndarray:
        """Raise until the implicit solver is implemented."""
        raise NotImplementedError(
            "Implicit solver is not yet implemented. Use solver.method: explicit."
        )
