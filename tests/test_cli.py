"""Tests for the CLI."""

from pathlib import Path

from typer.testing import CliRunner

from heat2d_solver.cli import app

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"
runner = CliRunner()


def test_validate_example_config() -> None:
    result = runner.invoke(app, ["validate", "--config", str(EXAMPLES_DIR / "gaussian.yaml")])
    assert result.exit_code == 0
    assert "Configuration is valid." in result.stdout


def test_list_examples() -> None:
    result = runner.invoke(app, ["list-examples"])
    assert result.exit_code == 0
    assert "gaussian.yaml" in result.stdout


def test_run_creates_output(tmp_path: Path) -> None:
    result = runner.invoke(
        app,
        [
            "run",
            "--config",
            str(EXAMPLES_DIR / "hotspot.yaml"),
            "--output-dir",
            str(tmp_path / "cli_run"),
            "--no-timestamp",
        ],
    )
    assert result.exit_code == 0, result.stdout
    assert (tmp_path / "cli_run" / "final_temperature.png").exists()
    assert (tmp_path / "cli_run" / "summary.json").exists()
