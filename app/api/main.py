"""FastAPI application entrypoint with lifecycle management, CORS, and static frontend hosting."""

from contextlib import asynccontextmanager
import logging
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes import router as api_router
from app.config import get_settings
from app.service import AppService

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

FRONTEND_DIR = Path(__file__).resolve().parent.parent.parent / "frontend"


def create_app(settings=None) -> FastAPI:
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        svc = AppService(cfg)
        svc.bootstrap_default_manual_if_empty()
        app.state.service = svc
        try:
            yield
        finally:
            svc.close()

    app = FastAPI(
        title="AeroVantage X9 Technical Document Intelligence",
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(api_router)

    if FRONTEND_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

        @app.get("/", include_in_schema=False)
        async def serve_index():
            return FileResponse(str(FRONTEND_DIR / "index.html"))

        @app.get("/favicon.ico", include_in_schema=False)
        async def serve_favicon():
            from fastapi.responses import Response
            return Response(status_code=204)

    return app


app = create_app()
