"""Launch the heat diffusion web demo."""

from __future__ import annotations

import uvicorn


def main() -> None:
    """Run the FastAPI web server."""
    uvicorn.run(
        "heat2d_solver.web_api:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
    )


if __name__ == "__main__":
    main()
