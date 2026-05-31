"""Visualization utilities for temperature fields and animations."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter, FFMpegWriter

from heat2d_solver.grid import Grid


def plot_heatmap(
    temperature: np.ndarray,
    grid: Grid,
    title: str = "Temperature Field",
    output_path: str | Path | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    show: bool = False,
) -> None:
    """Plot a 2D temperature heatmap with colorbar and axis labels."""
    fig, ax = plt.subplots(figsize=(8, 6))
    extent = [0.0, grid.width, 0.0, grid.height]
    image = ax.imshow(
        temperature.T,
        origin="lower",
        extent=extent,
        aspect="auto",
        cmap="inferno",
        vmin=vmin,
        vmax=vmax,
    )
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(title)
    fig.colorbar(image, ax=ax, label="Temperature")
    fig.tight_layout()

    if output_path is not None:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def animate_heatmap(
    frames: list[np.ndarray],
    times: list[float],
    grid: Grid,
    output_path: str | Path,
    frame_interval: int = 30,
    vmin: float | None = None,
    vmax: float | None = None,
) -> None:
    """Create and save an animated heatmap as GIF or MP4."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if vmin is None:
        vmin = float(min(frame.min() for frame in frames))
    if vmax is None:
        vmax = float(max(frame.max() for frame in frames))

    fig, ax = plt.subplots(figsize=(8, 6))
    extent = [0.0, grid.width, 0.0, grid.height]
    image = ax.imshow(
        frames[0].T,
        origin="lower",
        extent=extent,
        aspect="auto",
        cmap="inferno",
        vmin=vmin,
        vmax=vmax,
    )
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    title = ax.set_title(f"Temperature (t = {times[0]:.5f} s)")
    fig.colorbar(image, ax=ax, label="Temperature")

    def update(frame_index: int) -> tuple:
        image.set_data(frames[frame_index].T)
        title.set_text(f"Temperature (t = {times[frame_index]:.5f} s)")
        return image, title

    animation = FuncAnimation(
        fig,
        update,
        frames=len(frames),
        interval=frame_interval,
        blit=False,
    )

    suffix = output_path.suffix.lower()
    if suffix == ".gif":
        writer = PillowWriter(fps=max(1, 1000 // frame_interval))
        animation.save(output_path, writer=writer)
    elif suffix == ".mp4":
        writer = FFMpegWriter(fps=max(1, 1000 // frame_interval))
        animation.save(output_path, writer=writer)
    else:
        plt.close(fig)
        raise ValueError("Animation output must use .gif or .mp4 extension")

    plt.close(fig)


def plot_surface_3d(
    temperature: np.ndarray,
    grid: Grid,
    title: str = "Temperature Surface",
    output_path: str | Path | None = None,
    show: bool = False,
) -> None:
    """Plot a 3D surface of the temperature field."""
    xx, yy = grid.meshgrid()
    fig = plt.figure(figsize=(9, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(xx, yy, temperature, cmap="inferno", linewidth=0, antialiased=True)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("Temperature")
    ax.set_title(title)
    fig.tight_layout()

    if output_path is not None:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
