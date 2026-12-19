"""FastAPI application entrypoint for EvaLLM."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routes import router
from core.config import get_settings
from db.session import dispose_db, init_db


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize PostgreSQL/SQLite tables on startup and dispose cleanly on shutdown."""
    await init_db()
    yield
    await dispose_db()


def create_app() -> FastAPI:
    """Create and configure the EvaLLM FastAPI application."""
    settings = get_settings()
    app = FastAPI(
        title="EvaLLM — Automated Agent Evaluation Engine",
        version="0.1.0",
        description=(
            "Parallel AI agent simulation loops, deterministic & LLM-as-a-Judge validators, "
            "PostgreSQL trajectory histories, Langfuse tracing, and human alignment benchmarking."
        ),
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(router)
    return app


app = create_app()
