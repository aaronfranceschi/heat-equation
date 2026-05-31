"""FastAPI backend for the heat diffusion web demo."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from heat2d_solver.demo_config import (
    BOUNDARY_OPTIONS,
    build_demo_config,
    demo_params_from_defaults,
)
from heat2d_solver.initial_conditions import create_initial_condition
from heat2d_solver.grid import Grid
from heat2d_solver.simulation import SimulationRunner
from heat2d_solver.validation import validate_simulation_config

WEB_DIR = Path(__file__).resolve().parent.parent / "web"

app = FastAPI(title="2D Heat Diffusion Demo", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class DemoParams(BaseModel):
    """Parameters sent from the web demo UI."""

    grid_size: int = Field(default=60, ge=20, le=80)
    heat_x: float = Field(default=0.5, ge=0.0, le=1.0)
    heat_y: float = Field(default=0.5, ge=0.0, le=1.0)
    peak_temperature: float = Field(default=100.0, ge=0.0, le=160.0)
    diffusion_rate: float = Field(default=0.10, ge=0.001, le=0.15)
    simulation_duration: float | None = Field(default=None, ge=0.05, le=20.0)
    boundary: str = Field(default="Fixed Temperature (Cold)")

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(exclude_none=True)


class SimulateResponse(BaseModel):
    """Simulation frames and metadata for client-side rendering."""

    times: list[float]
    frames: list[list[list[float]]]
    nx: int
    ny: int
    peak_temperature: float
    total_time: float


def _params_dict(params: DemoParams) -> dict[str, Any]:
    data = params.to_dict()
    if data["boundary"] not in BOUNDARY_OPTIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown boundary condition. Options: {list(BOUNDARY_OPTIONS)}",
        )
    return data


def _run_simulation(params: DemoParams):
    config = build_demo_config(_params_dict(params))
    validate_simulation_config(config)
    return SimulationRunner(config).run()


@app.get("/")
async def index() -> FileResponse:
    """Serve the demo shell."""
    return FileResponse(WEB_DIR / "index.html")


@app.get("/api/defaults")
async def defaults() -> DemoParams:
    """Return default demo parameters."""
    return DemoParams(**demo_params_from_defaults())


@app.post("/api/simulate", response_model=SimulateResponse)
async def simulate(params: DemoParams) -> SimulateResponse:
    """Run a heat diffusion simulation and return frame data."""
    try:
        result = _run_simulation(params)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    if not result.frames:
        raise HTTPException(status_code=500, detail="Simulation produced no frames.")

    frames = [frame.tolist() for frame in result.frames]
    return SimulateResponse(
        times=[float(t) for t in result.times],
        frames=frames,
        nx=result.config.simulation.nx,
        ny=result.config.simulation.ny,
        peak_temperature=float(params.peak_temperature),
        total_time=float(result.metadata.get("final_time", result.config.simulation.total_time)),
    )


@app.post("/api/preview", response_model=SimulateResponse)
async def preview(params: DemoParams) -> SimulateResponse:
    """Return the initial temperature field before time integration."""
    try:
        config = build_demo_config(_params_dict(params))
        validate_simulation_config(config)
        grid = Grid.from_simulation_params(config.simulation)
        field = create_initial_condition(grid, config.initial_condition)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return SimulateResponse(
        times=[0.0],
        frames=[field.tolist()],
        nx=config.simulation.nx,
        ny=config.simulation.ny,
        peak_temperature=float(params.peak_temperature),
        total_time=float(config.simulation.total_time),
    )


if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")
