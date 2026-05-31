# heat2d-solver

Production-level Python package for solving and visualizing the **2D heat equation** using finite difference methods.

## Overview

`heat2d-solver` simulates temperature diffusion on a structured 2D grid. Configure the domain, time stepping, thermal diffusivity, initial temperature field, boundary conditions, solver method, and export options through YAML files or the Python API.

The package is designed as a modular scientific computing tool with:

- Vectorized NumPy solvers
- YAML-driven configuration
- CLI for batch runs
- Matplotlib visualization and export
- Pytest test suite

## The 2D Heat Equation

The tool solves:

\[
\frac{\partial u}{\partial t} = \alpha \left( \frac{\partial^2 u}{\partial x^2} + \frac{\partial^2 u}{\partial y^2} \right)
\]

Where:

- `u` is temperature
- `α` is thermal diffusivity
- `x`, `y` are spatial coordinates
- `t` is time

## Installation

Requires **Python 3.11+**.

```bash
cd heat-equation-simulator
python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux/macOS
source .venv/bin/activate

pip install -e ".[dev]"
```

### Web demo (recommended)

Pixel-accurate HTML UI with FastAPI backend:

```bash
pip install -e ".[web,dev]"
heat2d-web
```

Or:

```bash
uvicorn heat2d_solver.web_api:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000**

Or install from `requirements.txt`:

```bash
pip install -r requirements.txt
pip install -e .
```

## Quick Start

Validate a configuration:

```bash
python -m heat2d_solver.cli validate --config examples/gaussian.yaml
```

Run a simulation:

```bash
python -m heat2d_solver.cli run --config examples/gaussian.yaml
```

Run with a fixed output directory (no timestamp):

```bash
python -m heat2d_solver.cli run --config examples/gaussian.yaml --output-dir outputs/my_run --no-timestamp
```

List bundled examples:

```bash
python -m heat2d_solver.cli list-examples
```

## Example YAML Configuration

```yaml
simulation:
  width: 1.0
  height: 1.0
  nx: 150
  ny: 150
  dt: 0.00001
  total_time: 0.02
  alpha: 0.01

solver:
  method: explicit

initial_condition:
  type: gaussian
  center_x: 0.5
  center_y: 0.5
  peak_temperature: 100
  sigma: 0.06
  background_temperature: 0

boundary_conditions:
  left:
    type: dirichlet
    value: 0
  right:
    type: dirichlet
    value: 0
  top:
    type: dirichlet
    value: 0
  bottom:
    type: dirichlet
    value: 0

output:
  directory: outputs/run_gaussian
  save_final_image: true
  save_animation: true
  save_data: true
  animation_format: gif
  frame_interval: 30
  frame_skip: 5
  max_frames: 500
```

### Configuration validation

The loader checks configuration early and reports clear errors:

- `total_time` must be an integer multiple of `dt`
- `output.frame_skip`, `frame_interval`, and `max_frames` must be valid
- `output.animation_format` must be `gif` or `mp4`
- Initial conditions must include required fields for their type
- Dirichlet boundaries require a `value`
- Periodic boundaries must be paired (`left`/`right` or `bottom`/`top`)
- Only implemented solvers can be run (`explicit` in the current release)

Use `validate` before long runs:

```bash
python -m heat2d_solver.cli validate --config examples/gaussian.yaml
```

## Solver Methods

| Method | Status | Notes |
|--------|--------|-------|
| `explicit` | Implemented | Forward-Time Central-Space (FTCS), vectorized NumPy |
| `implicit` | Planned | Placeholder with `NotImplementedError` |
| `crank_nicolson` | Planned | Placeholder with `NotImplementedError` |

### Explicit Stability

For the explicit solver, the time step must satisfy:

\[
\Delta t \le \frac{1}{2\alpha\left(\frac{1}{\Delta x^2} + \frac{1}{\Delta y^2}\right)}
\]

For equal spacing (`dx = dy`):

\[
\Delta t \le \frac{\Delta x^2}{4\alpha}
\]

If `dt` is too large, the solver raises:

```text
Unstable time step for explicit solver. Reduce dt or use an implicit solver.
```

## Boundary Conditions

Each edge (`left`, `right`, `top`, `bottom`) supports mixed conditions:

| Type | Description |
|------|-------------|
| `dirichlet` | Fixed temperature at the boundary (`value`) |
| `neumann` | Zero-flux (insulated): edge copies neighboring interior values |
| `periodic` | Opposite edges wrap together |

Example insulated plate: see `examples/insulated_plate.yaml`.

## Initial Condition Types

| Type | Parameters |
|------|------------|
| `uniform` | `temperature` |
| `hotspot` | `x`, `y`, `temperature`, `radius`, `background_temperature` |
| `gaussian` | `center_x`, `center_y`, `peak_temperature`, `sigma`, `background_temperature` |
| `multiple_hotspots` | `hotspots` (list), `background_temperature` |
| `random` | `min_temperature`, `max_temperature`, `seed` |
| `custom_matrix` | `path` to `.npy` or `.csv` file |

Coordinates `x`, `y`, `center_x`, `center_y`, `radius`, and `sigma` are normalized to the domain extent.

## Output Files

Each run creates a timestamped folder such as `outputs/run_20260530_143022/` (or `outputs/run_gaussian_20260530_143022/` when using a named config directory). Use `--output-dir` and `--no-timestamp` for fixed paths.
| File | Description |
|------|-------------|
| `config.yaml` | Copy of the run configuration |
| `final_temperature.png` | Final heatmap |
| `animation.gif` or `animation.mp4` | Time evolution animation |
| `final_temperature.npy` | Final temperature array |
| `final_temperature.csv` | Final temperature CSV export |
| `summary.json` | Run metadata and statistics |

## Python API

```python
from heat2d_solver import SimulationConfig, SimulationRunner
from heat2d_solver.export import export_simulation_results
from heat2d_solver.simulation import resolve_output_directory

config = SimulationConfig.from_yaml("examples/gaussian.yaml")
runner = SimulationRunner(config)
result = runner.run()
export_simulation_results(result, resolve_output_directory(config))
```

## Project Structure

```text
heat2d_solver/
├── heat2d_solver/          # Main package
│   ├── config.py
│   ├── grid.py
│   ├── initial_conditions.py
│   ├── boundary_conditions.py
│   ├── simulation.py
│   ├── validation.py
│   ├── visualization.py
│   ├── export.py
│   ├── cli.py
│   └── solvers/
├── examples/               # Example YAML configs
├── notebooks/              # Demo notebook
├── tests/                  # Pytest suite
└── outputs/                # Generated results
```

## Testing

```bash
pytest
```

With coverage:

```bash
pytest --cov=heat2d_solver
```

## Future Improvements

- Implement implicit and Crank-Nicolson solvers
- Optional Numba acceleration for large grids
- Adaptive time stepping
- Variable thermal diffusivity fields
- Parallel execution and checkpointing
- Comparison against analytical solutions

## License

MIT
