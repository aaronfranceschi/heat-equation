"""Command-line interface for heat2d-solver."""

from __future__ import annotations

import logging
import traceback
from pathlib import Path

import typer

from heat2d_solver.config import SimulationConfig
from heat2d_solver.export import export_simulation_results
from heat2d_solver.simulation import SimulationRunner, resolve_output_directory
from heat2d_solver.validation import build_run_summary, validate_simulation_config

app = typer.Typer(help="2D heat equation finite-difference solver")
logger = logging.getLogger(__name__)

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
EXAMPLES_DIR = PACKAGE_ROOT / "examples"


def _configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def _print_run_summary(config: SimulationConfig, output_dir: Path) -> None:
    grid = validate_simulation_config(config)
    summary = build_run_summary(config, grid)
    typer.echo("Simulation summary")
    typer.echo(f"  Grid size: {grid.nx} x {grid.ny}")
    typer.echo(f"  dx: {grid.dx:.6e}, dy: {grid.dy:.6e}")
    typer.echo(f"  dt: {config.simulation.dt:.6e}")
    typer.echo(f"  Total steps: {config.num_steps}")
    typer.echo(f"  Simulated time: {config.simulated_time:.6e}")
    typer.echo(f"  Solver method: {config.solver.method}")
    typer.echo(f"  Stability status: {summary.get('stability_status', 'unknown')}")
    typer.echo(f"  Output directory: {output_dir}")


def _handle_cli_error(exc: Exception, verbose: bool) -> None:
    typer.echo(f"Error: {exc}", err=True)
    if verbose:
        typer.echo(traceback.format_exc(), err=True)
    raise typer.Exit(code=1) from exc


@app.command("run")
def run_command(
    config: Path = typer.Option(..., "--config", "-c", help="Path to YAML configuration"),
    output_dir: Path | None = typer.Option(
        None,
        "--output-dir",
        "-o",
        help="Override the output directory from the config file",
    ),
    timestamp: bool = typer.Option(
        True,
        "--timestamp/--no-timestamp",
        help="Append a timestamp to the output directory name",
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Enable debug logging"),
) -> None:
    """Run a heat equation simulation from a YAML configuration file."""
    _configure_logging(verbose)

    try:
        simulation_config = SimulationConfig.from_yaml(config)
        resolved_output = resolve_output_directory(
            simulation_config,
            timestamp=timestamp,
            override=output_dir,
        )

        _print_run_summary(simulation_config, resolved_output)

        runner = SimulationRunner(simulation_config)
        result = runner.run()
        result.metadata["output_directory"] = str(resolved_output.resolve())
        saved = export_simulation_results(result, resolved_output)

        typer.echo("Export complete:")
        for name, path in saved.items():
            typer.echo(f"  {name}: {path}")
        typer.echo("Simulation finished successfully.")
    except (ValueError, FileNotFoundError, RuntimeError, NotImplementedError) as exc:
        _handle_cli_error(exc, verbose)


@app.command("validate")
def validate_command(
    config: Path = typer.Option(..., "--config", "-c", help="Path to YAML configuration"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Show traceback on failure"),
) -> None:
    """Validate a configuration file without running the simulation."""
    try:
        simulation_config = SimulationConfig.from_yaml(config)
        grid = validate_simulation_config(simulation_config)
        summary = build_run_summary(simulation_config, grid)

        typer.echo("Configuration is valid.")
        typer.echo(f"  Grid size: {grid.nx} x {grid.ny}")
        typer.echo(f"  dx: {grid.dx:.6e}, dy: {grid.dy:.6e}")
        typer.echo(f"  dt: {simulation_config.simulation.dt:.6e}")
        typer.echo(f"  Total steps: {simulation_config.num_steps}")
        typer.echo(f"  Simulated time: {simulation_config.simulated_time:.6e}")
        typer.echo(f"  Solver method: {simulation_config.solver.method}")
        typer.echo(f"  Stability status: {summary.get('stability_status', 'unknown')}")
        typer.echo(f"  Initial condition: {summary.get('initial_condition_type')}")
        typer.echo(f"  Output directory (default): {simulation_config.output.directory}")
    except (ValueError, FileNotFoundError, NotImplementedError) as exc:
        _handle_cli_error(exc, verbose)


@app.command("list-examples")
def list_examples_command() -> None:
    """List bundled example configuration files."""
    if not EXAMPLES_DIR.exists():
        typer.echo(f"No examples directory found at {EXAMPLES_DIR}.")
        raise typer.Exit(code=1)

    yaml_files = sorted(EXAMPLES_DIR.glob("*.yaml"))
    if not yaml_files:
        typer.echo("No example YAML files found.")
        raise typer.Exit(code=1)

    typer.echo("Available example configurations:")
    for example in yaml_files:
        typer.echo(f"  {example}")


def main() -> None:
    """Entry point for ``python -m heat2d_solver.cli``."""
    app()


if __name__ == "__main__":
    main()
