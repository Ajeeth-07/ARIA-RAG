"""
Entry point — starts the FastAPI server.

Usage:
    python run.py
    python run.py --reload   (for development)
"""

import sys
import os

# Force UTF-8 output on Windows (prevents UnicodeEncodeError for ✓ ⚠ etc.)
if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if sys.stderr.encoding != "utf-8":
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# Add project root to Python path BEFORE any other imports
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

import uvicorn
import config


if __name__ == "__main__":
    reload_mode = "--reload" in sys.argv

    print(f"AI RAG Server starting...")
    print(f"Project root: {PROJECT_ROOT}")

    if reload_mode:
        # For reload mode on Windows, we must set PYTHONPATH at OS level
        # before spawning the subprocess
        os.environ["PYTHONPATH"] = PROJECT_ROOT
        uvicorn.run(
            "api.server:app",
            host=config.API_HOST,
            port=config.API_PORT,
            reload=True,
            reload_dirs=[PROJECT_ROOT],
            env_file=None,
        )
    else:
        # Direct mode — no subprocess, no path issues
        from api.server import app
        uvicorn.run(
            app,
            host=config.API_HOST,
            port=config.API_PORT,
        )
