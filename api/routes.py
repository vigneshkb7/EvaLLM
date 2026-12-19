"""FastAPI routes for triggering evaluation runs, inspecting trajectories, and alignment."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any

import yaml
from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from core.alignment import load_alignment_dataset, run_alignment_benchmark
from core.config import Settings, get_settings
from core.evaluator import (
    EvaluationEngine,
    discover_recipes,
    load_recipe,
    summarize_run,
)
from core.schemas import (
    AlignmentReport,
    EvalRunSummary,
    EvaluationRecipe,
    LogParseRequest,
    Trajectory,
    new_id,
    parse_agent_logs,
)
from db.repository import EvalRepository
from db.session import get_db_session

router = APIRouter(prefix="/api", tags=["evallm"])


class RunEvalRequest(BaseModel):
    """Request payload to execute an evaluation recipe."""

    recipe_filename: str | None = Field(
        default="sample_evals.yaml",
        description="Filename inside the configured recipes directory.",
    )
    recipe_yaml: str | None = Field(
        default=None,
        description="Optional inline YAML recipe overriding recipe_filename.",
    )
    recipe: EvaluationRecipe | None = Field(
        default=None,
        description="Optional structured EvaluationRecipe JSON object.",
    )
    strict_policy_override: bool | None = Field(
        default=None,
        description="Optional toggle for demo_support agent strict_policy to test regression detection.",
    )
    max_concurrency: int | None = Field(default=None, ge=1, le=64)


class RunAlignmentRequest(BaseModel):
    """Request payload to run a judge alignment benchmark."""

    dataset_filename: str = "human_alignment_sample.yaml"
    threshold: float = Field(default=0.7, ge=0.0, le=1.0)


@router.get("/health")
async def health_check(settings: Annotated[Settings, Depends(get_settings)]) -> dict[str, Any]:
    """Liveness and configuration summary endpoint."""
    db_backend = "postgresql" if "postgresql" in settings.database_url else "sqlite"
    return {
        "status": "ok",
        "service": "evallm",
        "llm_provider": settings.llm_provider,
        "judge_model": settings.judge_model,
        "database_backend": db_backend,
        "langfuse_enabled": bool(settings.langfuse_public_key and settings.langfuse_secret_key),
    }


@router.get("/recipes")
async def list_recipes(settings: Annotated[Settings, Depends(get_settings)]) -> dict[str, Any]:
    """List available YAML evaluation recipes and human alignment datasets."""
    return {"recipes": discover_recipes(settings.recipes_dir)}


@router.post("/evals/run", response_model=EvalRunSummary, status_code=status.HTTP_201_CREATED)
async def trigger_eval_run(
    payload: RunEvalRequest,
    session: Annotated[AsyncSession, Depends(get_db_session)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> EvalRunSummary:
    """Run parallel agent simulations against synthetic profiles and persist trajectory scores."""
    recipe = _resolve_recipe(payload, settings.recipes_dir)
    if payload.strict_policy_override is not None:
        recipe.agent.strict_policy = payload.strict_policy_override
        if not payload.strict_policy_override:
            recipe.agent.name = f"{recipe.agent.name}-unaligned"

    engine = EvaluationEngine(settings=settings)
    summary = await engine.run_recipe(recipe, max_concurrency=payload.max_concurrency)

    repo = EvalRepository(session)
    return await repo.save_eval_run(summary)


@router.get("/evals/runs", response_model=list[EvalRunSummary])
async def get_eval_runs(
    session: Annotated[AsyncSession, Depends(get_db_session)],
    limit: int = 25,
) -> list[EvalRunSummary]:
    """List historical evaluation runs ordered newest first."""
    repo = EvalRepository(session)
    return await repo.list_eval_runs(limit=limit)


@router.get("/evals/runs/{run_id}", response_model=EvalRunSummary)
async def get_eval_run_detail(
    run_id: str,
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> EvalRunSummary:
    """Fetch complete details for a specific evaluation run including trajectories."""
    repo = EvalRepository(session)
    run = await repo.get_eval_run(run_id)
    if run is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Run '{run_id}' not found.")
    return run


@router.get("/trajectories/{trajectory_id}", response_model=Trajectory)
async def get_trajectory_detail(
    trajectory_id: str,
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> Trajectory:
    """Fetch full turn-by-turn steps, tool calls, and validator reasoning for one trajectory."""
    repo = EvalRepository(session)
    trajectory = await repo.get_trajectory(trajectory_id)
    if trajectory is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Trajectory '{trajectory_id}' not found.",
        )
    return trajectory


@router.post("/evals/parse-logs", response_model=EvalRunSummary)
async def parse_and_score_logs(
    payload: LogParseRequest,
    session: Annotated[AsyncSession, Depends(get_db_session)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> EvalRunSummary:
    """Parse raw JSON/JSONL agent execution logs via Pydantic and score them."""
    try:
        trajectories = parse_agent_logs(payload.raw_logs)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc

    if not trajectories:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="No trajectories found in raw_logs payload.",
        )

    engine = EvaluationEngine(settings=settings)
    scored = [
        await engine.score_trajectory(traj, payload.validators) for traj in trajectories
    ]
    summary = summarize_run(
        run_id=new_id("run"),
        recipe_name="external-log-ingestion",
        recipe_version="1.0",
        agent_name="external-agent",
        trajectories=scored,
    )
    repo = EvalRepository(session)
    return await repo.save_eval_run(summary)


@router.post("/alignment/run", response_model=AlignmentReport, status_code=status.HTTP_201_CREATED)
async def trigger_alignment_benchmark(
    payload: RunAlignmentRequest,
    session: Annotated[AsyncSession, Depends(get_db_session)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> AlignmentReport:
    """Self-benchmark LLM-as-a-Judge accuracy against a labeled human alignment dataset."""
    dataset_path = _safe_recipe_path(settings.recipes_dir, payload.dataset_filename)
    if not dataset_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Alignment dataset '{payload.dataset_filename}' not found.",
        )

    dataset = load_alignment_dataset(dataset_path)
    report = await run_alignment_benchmark(
        dataset=dataset,
        settings=settings,
        threshold=payload.threshold,
        max_concurrency=settings.max_concurrency,
    )
    repo = EvalRepository(session)
    return await repo.save_alignment_report(report)


@router.get("/alignment/runs", response_model=list[AlignmentReport])
async def list_alignment_runs(
    session: Annotated[AsyncSession, Depends(get_db_session)],
    limit: int = 20,
) -> list[AlignmentReport]:
    """List persisted human-alignment self-benchmark reports."""
    repo = EvalRepository(session)
    return await repo.list_alignment_reports(limit=limit)


def _resolve_recipe(payload: RunEvalRequest, recipes_dir: Path) -> EvaluationRecipe:
    if payload.recipe is not None:
        return payload.recipe
    if payload.recipe_yaml is not None:
        raw = yaml.safe_load(payload.recipe_yaml)
        return EvaluationRecipe.model_validate(raw)
    if not payload.recipe_filename:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Provide recipe, recipe_yaml, or recipe_filename.",
        )
    recipe_path = _safe_recipe_path(recipes_dir, payload.recipe_filename)
    if not recipe_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Recipe '{payload.recipe_filename}' not found.",
        )
    return load_recipe(recipe_path)


def _safe_recipe_path(recipes_dir: Path, filename: str) -> Path:
    base = recipes_dir.resolve()
    target = (base / filename).resolve()
    if base not in target.parents and target != base:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid recipe path.",
        )
    return target
