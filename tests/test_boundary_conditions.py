"""Tests for boundary condition application."""

import numpy as np
import pytest

from heat2d_solver.boundary_conditions import BoundaryConditionManager


def _base_field(size: int = 5) -> np.ndarray:
    field = np.arange(size * size, dtype=float).reshape(size, size)
    return field


def test_dirichlet_keeps_edges_fixed() -> None:
    manager = BoundaryConditionManager(
        {
            "left": {"type": "dirichlet", "value": 0.0},
            "right": {"type": "dirichlet", "value": 0.0},
            "top": {"type": "dirichlet", "value": 0.0},
            "bottom": {"type": "dirichlet", "value": 0.0},
        }
    )
    result = manager.apply(_base_field())
    assert np.all(result[0, :] == 0.0)
    assert np.all(result[-1, :] == 0.0)
    assert np.all(result[:, 0] == 0.0)
    assert np.all(result[:, -1] == 0.0)


def test_neumann_copies_neighboring_interior_values() -> None:
    field = _base_field()
    manager = BoundaryConditionManager(
        {
            "left": {"type": "neumann"},
            "right": {"type": "neumann"},
            "top": {"type": "neumann"},
            "bottom": {"type": "neumann"},
        }
    )
    result = manager.apply(field)
    assert np.allclose(result[0, 1:-1], result[1, 1:-1])
    assert np.allclose(result[-1, 1:-1], result[-2, 1:-1])
    assert np.allclose(result[1:-1, 0], result[1:-1, 1])
    assert np.allclose(result[1:-1, -1], result[1:-1, -2])
    assert result[0, 0] == pytest.approx(0.5 * (result[1, 0] + result[0, 1]))


def test_periodic_wraps_values() -> None:
    field = _base_field()
    manager = BoundaryConditionManager(
        {
            "left": {"type": "periodic"},
            "right": {"type": "periodic"},
            "top": {"type": "periodic"},
            "bottom": {"type": "periodic"},
        }
    )
    result = manager.apply(field)
    assert np.allclose(result[0, :], result[-2, :])
    assert np.allclose(result[-1, :], result[1, :])
    assert np.allclose(result[:, 0], result[:, -2])
    assert np.allclose(result[:, -1], result[:, 1])


def test_partial_periodic_config_rejected() -> None:
    with pytest.raises(ValueError, match="both 'left' and 'right'"):
        BoundaryConditionManager.validate_config(
            {
                "left": {"type": "periodic"},
                "right": {"type": "dirichlet", "value": 0.0},
                "top": {"type": "dirichlet", "value": 0.0},
                "bottom": {"type": "dirichlet", "value": 0.0},
            }
        )


def test_dirichlet_missing_value_rejected_at_validation() -> None:
    with pytest.raises(ValueError, match="boundary_conditions.left"):
        BoundaryConditionManager.validate_config(
            {
                "left": {"type": "dirichlet"},
                "right": {"type": "dirichlet", "value": 0.0},
                "top": {"type": "dirichlet", "value": 0.0},
                "bottom": {"type": "dirichlet", "value": 0.0},
            }
        )
