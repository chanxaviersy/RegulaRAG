"""The FastAPI application for the regulation service.

This module is the entry point used by ``uvicorn regulrag.server:app``.
"""

from __future__ import annotations

from regulrag.api import create_app

app = create_app()
