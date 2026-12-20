"""FastAPI application: /api routes + static web UI at /."""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from .api import router
from .config import VERSION, settings
from .jobs import get_manager

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")




class _NoCacheStatic(StaticFiles):
    """Static files that the browser revalidates, so frontend updates show up on reload."""

    async def get_response(self, path, scope):
        resp = await super().get_response(path, scope)
        resp.headers["Cache-Control"] = "no-cache"
        return resp

@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings.jobs_dir.mkdir(parents=True, exist_ok=True)
    mgr = get_manager()
    mgr.start()
    yield
    mgr.stop()


def create_app() -> FastAPI:
    app = FastAPI(title="Open Enhance", version=VERSION, lifespan=lifespan)
    origins = settings.cors_origins or ["*"]
    app.add_middleware(CORSMiddleware, allow_origins=origins, allow_credentials="*" not in origins,
                       allow_methods=["*"], allow_headers=["*"], expose_headers=["Content-Disposition"])
    app.include_router(router, prefix="/api")
    if (settings.web_dir / "index.html").exists():
        app.mount("/", _NoCacheStatic(directory=str(settings.web_dir), html=True), name="web")
    else:
        @app.get("/", response_class=HTMLResponse)
        def _no_ui():
            return "<h1>Open Enhance API</h1><p>web/ UI not found. API docs at <a href='/docs'>/docs</a>.</p>"
    return app


app = create_app()
