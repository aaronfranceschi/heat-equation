"""Tests for the FastAPI web demo."""

from fastapi.testclient import TestClient

from heat2d_solver.web_api import app

client = TestClient(app)


def test_index_served() -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert "2D Heat Equation" in response.text


def test_defaults_endpoint() -> None:
    response = client.get("/api/defaults")
    assert response.status_code == 200
    data = response.json()
    assert data["grid_size"] == 60
    assert data["peak_temperature"] == 100.0


def test_preview_updates_duration_for_material() -> None:
    wood = client.post(
        "/api/preview",
        json={
            "grid_size": 60,
            "heat_x": 0.5,
            "heat_y": 0.5,
            "peak_temperature": 100.0,
            "diffusion_rate": 0.015,
            "boundary": "Fixed Temperature (Cold)",
        },
    )
    copper = client.post(
        "/api/preview",
        json={
            "grid_size": 60,
            "heat_x": 0.5,
            "heat_y": 0.5,
            "peak_temperature": 100.0,
            "diffusion_rate": 0.13,
            "boundary": "Fixed Temperature (Cold)",
        },
    )
    assert wood.status_code == 200
    assert copper.status_code == 200
    assert wood.json()["total_time"] > copper.json()["total_time"]


def test_simulate_honors_custom_duration() -> None:
    response = client.post(
        "/api/simulate",
        json={
            "grid_size": 40,
            "heat_x": 0.5,
            "heat_y": 0.5,
            "peak_temperature": 100.0,
            "diffusion_rate": 0.01,
            "simulation_duration": 0.5,
            "boundary": "Fixed Temperature (Cold)",
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert abs(data["total_time"] - 0.5) < 0.05


def test_preview_endpoint() -> None:
    response = client.post(
        "/api/preview",
        json={
            "grid_size": 40,
            "heat_x": 0.5,
            "heat_y": 0.5,
            "peak_temperature": 100.0,
            "diffusion_rate": 0.01,
            "boundary": "Fixed Temperature (Cold)",
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert len(data["frames"]) == 1
    assert data["nx"] == 40


def test_simulate_endpoint() -> None:
    response = client.post(
        "/api/simulate",
        json={
            "grid_size": 40,
            "heat_x": 0.5,
            "heat_y": 0.5,
            "peak_temperature": 100.0,
            "diffusion_rate": 0.01,
            "boundary": "Fixed Temperature (Cold)",
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert len(data["frames"]) >= 2
    assert len(data["times"]) == len(data["frames"])
