"""Vercel serverless ASGI entrypoint exposing the hardened FastAPI application."""

from pathlib import Path
import sys
from typing import Awaitable, Callable

from fastapi import Request, Response

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.main import app  # noqa: E402


def _normalize_vercel_path(request: Request) -> None:
    """Normalize Vercel /api/index rewrite paths to FastAPI routes."""
    path = request.scope.get("path", "")
    if path in {"/api/index", "/api/index/"}:
        request.scope["path"] = "/"
        request.scope["raw_path"] = b"/"
    elif path.startswith("/api/index/"):
        trimmed = path[len("/api/index"):]
        request.scope["path"] = trimmed
        request.scope["raw_path"] = trimmed.encode("utf-8")


if not getattr(app.state, "vercel_path_middleware_added", False):
    app.middleware_stack = None

    @app.middleware("http")
    async def normalize_vercel_path_middleware(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        """Ensure requests hitting /api/index resolve cleanly inside FastAPI."""
        _normalize_vercel_path(request)
        return await call_next(request)

    app.state.vercel_path_middleware_added = True
    app.middleware_stack = app.build_middleware_stack()

__all__ = ["app"]
