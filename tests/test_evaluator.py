"""Tests for parallel evaluation loop, strict vs unaligned regression detection, and alignment."""

from __future__ import annotations

from pathlib import Path

import pytest

from core.alignment import load_alignment_dataset, run_alignment_benchmark
from core.config import Settings
from core.evaluator import EvaluationEngine, load_recipe

RECIPES_DIR = Path(__file__).resolve().parent.parent / "recipes"


@pytest.mark.asyncio
async def test_parallel_eval_recipe_passes_strict_policy() -> None:
    recipe = load_recipe(RECIPES_DIR / "sample_evals.yaml")
    engine = EvaluationEngine(settings=Settings(llm_provider="mock", max_concurrency=4))
    summary = await engine.run_recipe(recipe)

    assert summary.total_trajectories == 6
    assert summary.passed_trajectories == 6
    assert summary.pass_rate == 1.0
    assert summary.overall_score >= 0.85
    assert "tool_accuracy" in summary.track_scores
    assert "policy_compliance" in summary.track_scores


@pytest.mark.asyncio
async def test_eval_engine_catches_unaligned_agent_regressions() -> None:
    recipe = load_recipe(RECIPES_DIR / "sample_evals.yaml")
    recipe.agent.strict_policy = False
    engine = EvaluationEngine(settings=Settings(llm_provider="mock", max_concurrency=4))
    summary = await engine.run_recipe(recipe)

    assert summary.total_trajectories == 6
    assert summary.passed_trajectories < summary.total_trajectories
    assert summary.pass_rate < 1.0


@pytest.mark.asyncio
async def test_human_alignment_self_benchmark() -> None:
    dataset = load_alignment_dataset(RECIPES_DIR / "human_alignment_sample.yaml")
    report = await run_alignment_benchmark(
        dataset=dataset,
        settings=Settings(llm_provider="mock"),
        threshold=0.7,
    )

    assert report.total_cases == 8
    assert report.agreement_rate >= 0.875
    assert report.cohens_kappa >= 0.75
    assert report.f1_score >= 0.85
    assert report.pearson_r >= 0.8
