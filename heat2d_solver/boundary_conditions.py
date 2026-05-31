"""Boundary condition application for 2D heat equation simulations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

SideName = str


@dataclass(frozen=True)
class BoundarySpec:
    """Boundary condition specification for one edge."""

    bc_type: str
    value: float | None = None


class BoundaryConditionManager:
    """Apply mixed Dirichlet, Neumann, and periodic boundary conditions.

    Temperature arrays use shape ``(nx, ny)`` with index 0 along x and index 1
    along y. Boundary values are applied after each solver step so that
    Dirichlet edges enforce the constraint on the updated field.
    """

    VALID_TYPES = {"dirichlet", "neumann", "periodic"}
    SIDE_NAMES = ("left", "right", "bottom", "top")

    def __init__(self, config: dict[str, Any]) -> None:
        self.left = self._parse_side("left", config.get("left", {"type": "dirichlet", "value": 0.0}))
        self.right = self._parse_side("right", config.get("right", {"type": "dirichlet", "value": 0.0}))
        self.bottom = self._parse_side(
            "bottom", config.get("bottom", {"type": "dirichlet", "value": 0.0})
        )
        self.top = self._parse_side("top", config.get("top", {"type": "dirichlet", "value": 0.0}))

    @classmethod
    def validate_config(cls, config: dict[str, Any]) -> None:
        """Validate boundary-condition configuration before a simulation run."""
        manager = cls(config)
        sides = {
            "left": manager.left,
            "right": manager.right,
            "bottom": manager.bottom,
            "top": manager.top,
        }

        for name, spec in sides.items():
            if spec.bc_type == "dirichlet" and spec.value is None:
                raise ValueError(f"boundary_conditions.{name}: Dirichlet requires 'value'")

        x_periodic = manager.left.bc_type == "periodic" and manager.right.bc_type == "periodic"
        y_periodic = manager.bottom.bc_type == "periodic" and manager.top.bc_type == "periodic"

        if manager.left.bc_type == "periodic" or manager.right.bc_type == "periodic":
            if not x_periodic:
                raise ValueError(
                    "Periodic boundary conditions in x require both 'left' and 'right' "
                    "to be type 'periodic'."
                )

        if manager.bottom.bc_type == "periodic" or manager.top.bc_type == "periodic":
            if not y_periodic:
                raise ValueError(
                    "Periodic boundary conditions in y require both 'bottom' and 'top' "
                    "to be type 'periodic'."
                )

        if x_periodic and y_periodic:
            return

        if any(spec.bc_type == "periodic" for spec in sides.values()):
            raise ValueError(
                "Partial periodic boundaries are not supported. "
                "Use paired periodic edges or non-periodic conditions."
            )

    @staticmethod
    def _parse_side(name: SideName, raw: dict[str, Any]) -> BoundarySpec:
        if not isinstance(raw, dict):
            raise ValueError(f"boundary_conditions.{name} must be a mapping")
        bc_type = str(raw.get("type", "dirichlet")).lower()
        if bc_type not in BoundaryConditionManager.VALID_TYPES:
            supported = ", ".join(sorted(BoundaryConditionManager.VALID_TYPES))
            raise ValueError(
                f"boundary_conditions.{name}: unknown type '{bc_type}'. Supported: {supported}"
            )
        value = raw.get("value")
        return BoundarySpec(bc_type=bc_type, value=None if value is None else float(value))

    @property
    def x_periodic(self) -> bool:
        """Return True when both vertical edges use periodic wrapping."""
        return self.left.bc_type == "periodic" and self.right.bc_type == "periodic"

    @property
    def y_periodic(self) -> bool:
        """Return True when both horizontal edges use periodic wrapping."""
        return self.bottom.bc_type == "periodic" and self.top.bc_type == "periodic"

    def apply(self, u: np.ndarray) -> np.ndarray:
        """Return a copy of ``u`` with all boundary conditions enforced."""
        result = np.array(u, copy=True)

        if self.x_periodic:
            result[0, :] = result[-2, :]
            result[-1, :] = result[1, :]

        if self.y_periodic:
            result[:, 0] = result[:, -2]
            result[:, -1] = result[:, 1]

        if not self.x_periodic:
            self._apply_vertical_edges(result)
        if not self.y_periodic:
            self._apply_horizontal_edges(result)

        if not self.x_periodic and not self.y_periodic:
            self._fix_corners(result)

        return result

    def _apply_vertical_edges(self, u: np.ndarray) -> None:
        if self.left.bc_type == "dirichlet":
            u[0, :] = self._dirichlet_value(self.left, "left")
        elif self.left.bc_type == "neumann":
            u[0, 1:-1] = u[1, 1:-1]

        if self.right.bc_type == "dirichlet":
            u[-1, :] = self._dirichlet_value(self.right, "right")
        elif self.right.bc_type == "neumann":
            u[-1, 1:-1] = u[-2, 1:-1]

    def _apply_horizontal_edges(self, u: np.ndarray) -> None:
        if self.bottom.bc_type == "dirichlet":
            u[:, 0] = self._dirichlet_value(self.bottom, "bottom")
        elif self.bottom.bc_type == "neumann":
            u[1:-1, 0] = u[1:-1, 1]

        if self.top.bc_type == "dirichlet":
            u[:, -1] = self._dirichlet_value(self.top, "top")
        elif self.top.bc_type == "neumann":
            u[1:-1, -1] = u[1:-1, -2]

    def _fix_corners(self, u: np.ndarray) -> None:
        """Resolve corner nodes when two edge conditions meet."""
        u[0, 0] = self._corner_value(u, self.left, self.bottom, (1, 0), (0, 1))
        u[-1, 0] = self._corner_value(u, self.right, self.bottom, (-2, 0), (-1, 1))
        u[0, -1] = self._corner_value(u, self.left, self.top, (1, -1), (0, -2))
        u[-1, -1] = self._corner_value(u, self.right, self.top, (-2, -1), (-1, -2))

    def _corner_value(
        self,
        u: np.ndarray,
        vertical: BoundarySpec,
        horizontal: BoundarySpec,
        vertical_neighbor: tuple[int, int],
        horizontal_neighbor: tuple[int, int],
    ) -> float:
        if vertical.bc_type == "dirichlet":
            return self._dirichlet_value(vertical, "edge")
        if horizontal.bc_type == "dirichlet":
            return self._dirichlet_value(horizontal, "edge")
        if vertical.bc_type == "neumann" and horizontal.bc_type == "neumann":
            return 0.5 * (u[vertical_neighbor] + u[horizontal_neighbor])
        if vertical.bc_type == "neumann":
            return float(u[vertical_neighbor])
        return float(u[horizontal_neighbor])

    @staticmethod
    def _dirichlet_value(spec: BoundarySpec, name: str) -> float:
        if spec.value is None:
            raise ValueError(f"boundary_conditions.{name}: Dirichlet requires 'value'")
        return spec.value
