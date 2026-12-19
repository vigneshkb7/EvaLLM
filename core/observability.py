"""Langfuse SDK observability wrapper with graceful offline fallback."""

from __future__ import annotations

import logging
from typing import Any

from core.config import Settings
from core.schemas import Trajectory

logger = logging.getLogger(__name__)


class LangfuseObserver:
    """Reports EvaLLM trajectories, tool spans, and validator scores to Langfuse."""

    def __init__(self, settings: Settings) -> None:
        self._client: Any = None
        if settings.langfuse_public_key and settings.langfuse_secret_key:
            try:
                from langfuse import Langfuse  # type: ignore[import-not-found]

                self._client = Langfuse(
                    public_key=settings.langfuse_public_key,
                    secret_key=settings.langfuse_secret_key,
                    host=settings.langfuse_host,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Langfuse initialization failed; running without telemetry: %s", exc)

    @property
    def enabled(self) -> bool:
        """Whether live Langfuse reporting is active."""
        return self._client is not None

    def record_trajectory(self, run_id: str, recipe_name: str, trajectory: Trajectory) -> str | None:
        """Create a Langfuse trace, step spans, and validator scores for one trajectory."""
        if not self._client:
            return None

        try:
            trace = self._client.trace(
                id=trajectory.id,
                name=f"evallm:{recipe_name}:{trajectory.scenario_id}",
                session_id=run_id,
                input=trajectory.steps[0].content if trajectory.steps else "",
                output=trajectory.final_response,
                metadata={
                    "profile_id": trajectory.profile_id,
                    "trial_index": trajectory.trial_index,
                    "total_latency_ms": trajectory.total_latency_ms,
                    "total_tokens": trajectory.total_tokens,
                    "overall_score": trajectory.overall_score,
                    "passed": trajectory.passed,
                },
                tags=["evallm", recipe_name, trajectory.scenario_id],
            )
            for step in trajectory.steps:
                trace.span(
                    name=f"turn-{step.turn_index}-{step.role}",
                    input=step.content if step.role == "user" else None,
                    output=step.content if step.role == "assistant" else None,
                    metadata={
                        "tool_calls": [tc.model_dump(mode="json") for tc in step.tool_calls],
                        "latency_ms": step.latency_ms,
                        "tokens_in": step.tokens_in,
                        "tokens_out": step.tokens_out,
                    },
                )
            for result in trajectory.validator_results:
                trace.score(
                    name=f"{result.track}:{result.validator_id}",
                    value=result.score,
                    comment=result.reasoning[:500],
                )
            trace.score(
                name="overall_score",
                value=trajectory.overall_score,
                comment="passed" if trajectory.passed else "failed",
            )
            return getattr(trace, "id", trajectory.id)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to record Langfuse trace for %s: %s", trajectory.id, exc)
            return None

    def flush(self) -> None:
        """Flush buffered events to Langfuse."""
        if self._client:
            try:
                self._client.flush()
            except Exception as exc:  # noqa: BLE001
                logger.warning("Langfuse flush failed: %s", exc)
