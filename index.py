"""
Vercel Python / Flask entrypoint for JobGuard AI.

Adds `jobguard_ai_new/jobguard_ai` to sys.path and exposes the Flask `app`
instance so Vercel's Python runtime can serve the application from the
repository root without restructuring the existing project folder.
"""

import os
import sys

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
APP_DIR = os.path.join(ROOT_DIR, "jobguard_ai_new", "jobguard_ai")

if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from app import app  # noqa: E402, F401

if __name__ == "__main__":
    app.run(
        host=os.environ.get("JOBGUARD_HOST", "127.0.0.1"),
        port=int(os.environ.get("JOBGUARD_PORT", "5000")),
        debug=os.environ.get("JOBGUARD_DEBUG") == "1",
    )
