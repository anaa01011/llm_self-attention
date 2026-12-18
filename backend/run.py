"""Run the auth API with uvicorn.

Usage:
    python -m backend.run            # http://127.0.0.1:8000 (local dev)
    python -m backend.run --reload   # auto-reload for development

In a container / on a PaaS the host and port come from the environment:
    HOST=0.0.0.0 PORT=8000 python -m backend.run

Binding to 0.0.0.0 is required inside Docker: a server on 127.0.0.1 is only
reachable from inside the container, so published ports would never answer.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import uvicorn

# Make `backend` importable no matter what the process working directory is
# (Docker, Render, Fly and Railway all launch from different places).
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Deep Reasoning LLM auth API.")
    parser.add_argument(
        "--host",
        default=os.getenv("HOST", "127.0.0.1"),
        help="bind address (default: $HOST or 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.getenv("PORT", "8000")),
        help="bind port (default: $PORT or 8000)",
    )
    parser.add_argument("--reload", action="store_true", help="auto-reload on code changes")
    args = parser.parse_args()

    uvicorn.run(
        "backend.app:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="info",
    )


if __name__ == "__main__":
    main()