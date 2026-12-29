"""FastAPI entry point: `uvicorn app.main:app`."""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.api.routes import public, router
from app.config import get_settings
from app.container import Container, build_container
from app.exceptions import DocuMindError

logger = logging.getLogger("documind")


def create_app(container: Container | None = None) -> FastAPI:
    """Build the app; tests pass a prepared container."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        settings = container.settings if container else get_settings()
        logging.basicConfig(
            level=settings.log_level.upper(),
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        )
        app.state.container = container or build_container(settings)
        yield

    app = FastAPI(title="DocuMind API", version="1.0.0", lifespan=lifespan)

    @app.exception_handler(DocuMindError)
    async def handle_known(_: Request, exc: DocuMindError):
        return JSONResponse({"detail": str(exc)}, status_code=exc.status_code)

    @app.exception_handler(Exception)
    async def handle_unknown(_: Request, exc: Exception):
        logger.error("Unhandled error", exc_info=exc)
        return JSONResponse({"detail": "Internal server error."}, status_code=500)

    app.include_router(public)
    app.include_router(router)
    return app


app = create_app()
