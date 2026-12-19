"""Parallel evaluation engine running synthetic simulations, validators, and score tracks."""

from __future__ import annotations

import asyncio
from collections import defaultdict
from pathlib import Path

import yaml

from core.config import Settings, get_settings
from core.observability import LangfuseObserver
from core.schemas import (
    EvalRunSummary,
    EvalScenario,
    EvaluationRecipe,
    ScoreTrackSpec,
    Trajectory,
    ValidatorResult,
    ValidatorSpec,
    new_id,
    utc_now,
)
from core.simulator import UserSimulator, create_agent_adapter, run_simulation
from core.validators import ValidatorRegistry, create_default_registry


def load_recipe(path: Path) -> EvaluationRecipe:
    """Parse and validate an EvaluationRecipe YAML file."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return EvaluationRecipe.model_validate(raw)


def discover_recipes(recipes_dir: Path) -> list[dict[str, str]]:
    """List YAML evaluation recipes and alignment datasets in the recipes directory."""
    if not recipes_dir.exists():
        return []
    items: list[dict[str, str]] = []
    for path in sorted(recipes_dir.glob("*.yaml")) + sorted(recipes_dir.glob("*.yml")):
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        kind = "alignment" if "cases" in raw else "evaluation"
        items.append(
            {
                "filename": path.name,
                "name": str(raw.get("name", path.stem)),
                "kind": kind,
                "description": str(raw.get("description", "")),
            }
        )
    return items


class EvaluationEngine:
    """Coordinates parallel agent simulations, validator execution, and score rollup."""

    def __init__(
        self,
        settings: Settings | None = None,
        registry: ValidatorRegistry | None = None,
        observer: LangfuseObserver | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.registry = registry or create_default_registry(self.settings)
        self.observer = observer or LangfuseObserver(self.settings)

    async def run_recipe(
        self,
        recipe: EvaluationRecipe,
        *,
        max_concurrency: int | None = None,
    ) -> EvalRunSummary:
        """Execute all scenario × trial simulations concurrently and aggregate scores."""
        run_id = new_id("run")
        created_at = utc_now()
        concurrency = max_concurrency or min(recipe.max_concurrency, self.settings.max_concurrency)
        semaphore = asyncio.Semaphore(max(1, concurrency))

        profiles = recipe.profile_map()
        agent = create_agent_adapter(recipe.agent, self.settings)
        simulator = UserSimulator(self.settings)
        track_specs = {track.name: track for track in recipe.score_tracks}

        async def execute_job(
            scenario: EvalScenario,
            trial_idx: int,
        ) -> Trajectory:
            profile = profiles.get(scenario.profile_id)
            if profile is None:
                raise ValueError(
                    f"Scenario '{scenario.id}' references unknown profile '{scenario.profile_id}'."
                )
            async with semaphore:
                trajectory = await run_simulation(
                    scenario=scenario,
                    profile=profile,
                    agent=agent,
                    simulator=simulator,
                    trial_index=trial_idx,
                )
                scored = await self.score_trajectory(
                    trajectory=trajectory,
                    validators=scenario.validators,
                    track_specs=track_specs,
                )
                trace_id = self.observer.record_trajectory(run_id, recipe.name, scored)
                scored.trace_id = trace_id
                return scored

        jobs = [
            execute_job(scenario, trial_idx)
            for scenario in recipe.scenarios
            for trial_idx in range(scenario.trials)
        ]
        trajectories = list(await asyncio.gather(*jobs))
        self.observer.flush()

        return summarize_run(
            run_id=run_id,
            recipe_name=recipe.name,
            recipe_version=recipe.version,
            agent_name=recipe.agent.name,
            trajectories=trajectories,
            created_at=created_at,
        )

    async def score_trajectory(
        self,
        trajectory: Trajectory,
        validators: list[ValidatorSpec],
        track_specs: dict[str, ScoreTrackSpec] | None = None,
    ) -> Trajectory:
        """Run all validators on a trajectory and compute score tracks & overall verdict."""
        results: list[ValidatorResult] = []
        if validators:
            results = list(
                await asyncio.gather(
                    *(self.registry.validate(trajectory, spec) for spec in validators)
                )
            )

        track_scores = _compute_track_scores(results)
        overall_score = _compute_overall_score(results, track_scores, track_specs or {})

        # A trajectory passes iff every validator passed (or if no validators, it completed).
        passed = (
            trajectory.status == "completed"
            and all(r.passed for r in results)
        )

        trajectory.validator_results = results
        trajectory.track_scores = track_scores
        trajectory.overall_score = overall_score
        trajectory.passed = passed
        return trajectory


def _compute_track_scores(results: list[ValidatorResult]) -> dict[str, float]:
    by_track: dict[str, list[ValidatorResult]] = defaultdict(list)
    for res in results:
        by_track[res.track].append(res)

    scores: dict[str, float] = {}
    for track, items in by_track.items():
        total_weight = sum(item.weight for item in items)
        if total_weight <= 0:
            scores[track] = 0.0
        else:
            weighted = sum(item.score * item.weight for item in items) / total_weight
            scores[track] = round(weighted, 4)
    return scores


def _compute_overall_score(
    results: list[ValidatorResult],
    track_scores: dict[str, float],
    track_specs: dict[str, ScoreTrackSpec],
) -> float:
    if not results:
        return 1.0
    if track_specs and track_scores:
        total_weight = 0.0
        weighted_sum = 0.0
        for track_name, score in track_scores.items():
            weight = track_specs[track_name].weight if track_name in track_specs else 1.0
            weighted_sum += score * weight
            total_weight += weight
        if total_weight > 0:
            return round(weighted_sum / total_weight, 4)

    total_weight = sum(r.weight for r in results)
    return round(sum(r.score * r.weight for r in results) / total_weight, 4) if total_weight else 0.0


def summarize_run(
    *,
    run_id: str,
    recipe_name: str,
    recipe_version: str,
    agent_name: str,
    trajectories: list[Trajectory],
    created_at=None,
) -> EvalRunSummary:
    """Aggregate trajectory outcomes into an EvalRunSummary."""
    total = len(trajectories)
    passed_count = sum(1 for t in trajectories if t.passed)
    pass_rate = round(passed_count / total, 4) if total else 0.0
    overall_score = (
        round(sum(t.overall_score for t in trajectories) / total, 4) if total else 0.0
    )
    avg_latency = (
        round(sum(t.total_latency_ms for t in trajectories) / total, 2) if total else 0.0
    )
    total_tokens = sum(t.total_tokens for t in trajectories)

    track_accum: dict[str, list[float]] = defaultdict(list)
    for traj in trajectories:
        for track_name, score in traj.track_scores.items():
            track_accum[track_name].append(score)

    track_scores = {
        track: round(sum(vals) / len(vals), 4) for track, vals in track_accum.items()
    }

    return EvalRunSummary(
        id=run_id,
        recipe_name=recipe_name,
        recipe_version=recipe_version,
        agent_name=agent_name,
        status="completed",
        total_trajectories=total,
        passed_trajectories=passed_count,
        pass_rate=pass_rate,
        overall_score=overall_score,
        track_scores=track_scores,
        avg_latency_ms=avg_latency,
        total_tokens=total_tokens,
        created_at=created_at or utc_now(),
        completed_at=utc_now(),
        trajectories=trajectories,
    )
