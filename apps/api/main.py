"""FastAPI entrypoint for the formal piano timbre UI backend."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from apps.api.config import PROJECT_ROOT, settings
from apps.api.errors import register_error_handlers
from apps.api.routers import analyze, audio, batch, health, history, models, reports, visualization


def create_app() -> FastAPI:
    settings.ensure_runtime_dirs()
    app = FastAPI(title=settings.app_name, version=settings.version)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.allowed_origins),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    register_error_handlers(app)
    app.include_router(health.router)
    app.include_router(models.router)
    app.include_router(audio.router)
    app.include_router(analyze.router)
    app.include_router(visualization.router)
    app.include_router(batch.router)
    app.include_router(history.router)
    app.include_router(reports.router)
    return app


app = create_app()


def main() -> None:
    import uvicorn

    uvicorn.run(
        "apps.api.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=False,
        app_dir=str(PROJECT_ROOT),
    )


if __name__ == "__main__":
    main()
