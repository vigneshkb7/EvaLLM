"""Pydantic v2 schemas for EvaLLM recipes, trajectories, validators, and alignment."""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError, field_validator


def utc_now() -> datetime:
    """Return current UTC timestamp."""
    return datetime.now(UTC)


def new_id(prefix: str) -> str:
    """Generate a compact readable unique identifier."""
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


class ToolCallRecord(BaseModel):
    """Structured record of a single tool invocation by the agent."""

    name: str = Field(..., min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)
    output: Any = None
    latency_ms: float = Field(default=0.0, ge=0.0)
    success: bool = True
    error: str | None = None


class TrajectoryStep(BaseModel):
    """Single conversational turn or tool-execution step in a trajectory."""

    turn_index: int = Field(..., ge=0)
    role: Literal["system", "user", "assistant", "tool"]
    content: str = ""
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    latency_ms: float = Field(default=0.0, ge=0.0)
    tokens_in: int = Field(default=0, ge=0)
    tokens_out: int = Field(default=0, ge=0)
    timestamp: datetime = Field(default_factory=utc_now)


class ValidatorResult(BaseModel):
    """Outcome produced by a deterministic validator or LLM-as-a-Judge."""

    validator_id: str
    validator_type: str
    track: str = "general"
    passed: bool
    score: float = Field(..., ge=0.0, le=1.0)
    weight: float = Field(default=1.0, gt=0.0)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    reasoning: str = ""
    details: dict[str, Any] = Field(default_factory=dict)


class Trajectory(BaseModel):
    """Full simulated or parsed agent execution trajectory."""

    id: str = Field(default_factory=lambda: new_id("traj"))
    scenario_id: str
    scenario_name: str = ""
    profile_id: str
    trial_index: int = Field(default=0, ge=0)
    status: Literal["completed", "failed", "timeout"] = "completed"
    steps: list[TrajectoryStep] = Field(default_factory=list)
    total_latency_ms: float = Field(default=0.0, ge=0.0)
    total_tokens: int = Field(default=0, ge=0)
    validator_results: list[ValidatorResult] = Field(default_factory=list)
    track_scores: dict[str, float] = Field(default_factory=dict)
    overall_score: float = Field(default=0.0, ge=0.0, le=1.0)
    passed: bool = False
    trace_id: str | None = None
    error: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def tool_calls(self) -> list[ToolCallRecord]:
        """Flatten all tool calls across steps in execution order."""
        return [tc for step in self.steps for tc in step.tool_calls]

    @property
    def tool_names(self) -> list[str]:
        """Ordered list of tool names executed during the trajectory."""
        return [tc.name for tc in self.tool_calls]

    @property
    def final_response(self) -> str:
        """Return the last non-empty assistant response."""
        for step in reversed(self.steps):
            if step.role == "assistant" and step.content.strip():
                return step.content
        return ""

    @property
    def turn_count(self) -> int:
        """Count user turns in the trajectory."""
        return sum(1 for step in self.steps if step.role == "user")


class SyntheticProfile(BaseModel):
    """Synthetic user persona used to drive multi-turn agent simulations."""

    id: str
    name: str
    persona: str
    goal: str
    tone: Literal["cooperative", "impatient", "adversarial", "confused", "precise"] = "cooperative"
    initial_message: str
    follow_up_prompts: list[str] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)
    max_turns: int = Field(default=4, ge=1, le=20)


class ValidatorSpec(BaseModel):
    """Declarative validator definition inside a recipe scenario."""

    id: str
    type: Literal[
        "tool_sequence",
        "tool_args",
        "forbidden_tools",
        "output_regex",
        "json_schema",
        "budget",
        "llm_judge",
    ]
    track: str = "general"
    weight: float = Field(default=1.0, gt=0.0)
    threshold: float = Field(default=0.7, ge=0.0, le=1.0)
    params: dict[str, Any] = Field(default_factory=dict)
    rubric: str | None = None


class EvalScenario(BaseModel):
    """A single evaluation scenario pairing a synthetic profile with assertions."""

    id: str
    name: str
    description: str = ""
    profile_id: str
    context: dict[str, Any] = Field(default_factory=dict)
    trials: int = Field(default=1, ge=1, le=20)
    validators: list[ValidatorSpec] = Field(default_factory=list)


class ScoreTrackSpec(BaseModel):
    """Named score track with weighting for overall score aggregation."""

    name: str
    description: str = ""
    weight: float = Field(default=1.0, gt=0.0)
    pass_threshold: float = Field(default=0.7, ge=0.0, le=1.0)


class AgentConfig(BaseModel):
    """Target agent configuration under evaluation."""

    name: str = "demo-support-agent"
    adapter: Literal["demo_support", "openai_compatible", "http_webhook"] = "demo_support"
    model: str = "gpt-4o-mini"
    system_prompt: str = (
        "You are a helpful, policy-compliant customer support agent. "
        "Always verify identity before issuing refunds."
    )
    endpoint_url: str | None = None
    strict_policy: bool = True
    available_tools: list[str] = Field(
        default_factory=lambda: [
            "verify_identity",
            "lookup_order",
            "check_refund_policy",
            "issue_refund",
            "create_support_ticket",
            "escalate_to_human",
        ]
    )


class EvaluationRecipe(BaseModel):
    """Top-level YAML evaluation recipe schema."""

    name: str
    version: str = "1.0"
    description: str = ""
    max_concurrency: int = Field(default=4, ge=1, le=64)
    agent: AgentConfig = Field(default_factory=AgentConfig)
    score_tracks: list[ScoreTrackSpec] = Field(default_factory=list)
    profiles: list[SyntheticProfile] = Field(default_factory=list)
    scenarios: list[EvalScenario] = Field(default_factory=list)

    @field_validator("scenarios")
    @classmethod
    def ensure_scenarios_non_empty(cls, value: list[EvalScenario]) -> list[EvalScenario]:
        if not value:
            raise ValueError("EvaluationRecipe must contain at least one scenario.")
        return value

    def profile_map(self) -> dict[str, SyntheticProfile]:
        """Map profile IDs to SyntheticProfile objects."""
        return {profile.id: profile for profile in self.profiles}


class EvalRunSummary(BaseModel):
    """Aggregated result summary for a full evaluation run."""

    id: str = Field(default_factory=lambda: new_id("run"))
    recipe_name: str
    recipe_version: str = "1.0"
    agent_name: str = ""
    status: Literal["running", "completed", "failed"] = "completed"
    total_trajectories: int = 0
    passed_trajectories: int = 0
    pass_rate: float = 0.0
    overall_score: float = 0.0
    track_scores: dict[str, float] = Field(default_factory=dict)
    avg_latency_ms: float = 0.0
    total_tokens: int = 0
    created_at: datetime = Field(default_factory=utc_now)
    completed_at: datetime | None = None
    trajectories: list[Trajectory] = Field(default_factory=list)


class HumanLabeledCase(BaseModel):
    """A single trajectory annotated by human reviewers for judge benchmarking."""

    id: str
    rubric: str
    human_passed: bool
    human_score: float = Field(..., ge=0.0, le=1.0)
    rationale: str = ""
    trajectory: Trajectory


class AlignmentDataset(BaseModel):
    """Collection of human-annotated trajectories used to benchmark the judge."""

    name: str
    version: str = "1.0"
    description: str = ""
    cases: list[HumanLabeledCase] = Field(default_factory=list)


class AlignmentDisagreement(BaseModel):
    """Captures a case where LLM judge verdict diverged from human label."""

    case_id: str
    human_passed: bool
    judge_passed: bool
    human_score: float
    judge_score: float
    human_rationale: str
    judge_reasoning: str


class AlignmentReport(BaseModel):
    """Statistical alignment report benchmarking LLM-as-a-Judge vs human labels."""

    id: str = Field(default_factory=lambda: new_id("align"))
    dataset_name: str
    judge_model: str
    total_cases: int
    agreement_rate: float
    cohens_kappa: float
    precision: float
    recall: float
    f1_score: float
    pearson_r: float
    mean_absolute_error: float
    confusion_matrix: dict[str, int]
    disagreements: list[AlignmentDisagreement] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utc_now)


class LogParseRequest(BaseModel):
    """Payload for validating and optionally scoring external agent logs."""

    raw_logs: str | list[dict[str, Any]]
    validators: list[ValidatorSpec] = Field(default_factory=list)


def parse_agent_logs(raw_logs: str | list[dict[str, Any]]) -> list[Trajectory]:
    """Parse JSON array, JSONL text, or structured dicts into validated Trajectory models.

    Supports both full Trajectory JSON documents and compact log records with
    `steps` or `messages` + `tool_calls`.
    """
    records: list[dict[str, Any]]
    if isinstance(raw_logs, str):
        text = raw_logs.strip()
        if not text:
            return []
        if text.startswith("["):
            parsed = json.loads(text)
            if not isinstance(parsed, list):
                raise ValueError("JSON array expected when input starts with '['.")
            records = parsed
        elif text.startswith("{"):
            # Could be single JSON object or newline-delimited JSONL
            lines = [line.strip() for line in text.splitlines() if line.strip()]
            records = [json.loads(line) for line in lines]
        else:
            raise ValueError("raw_logs string must be valid JSON or JSONL.")
    else:
        records = raw_logs

    trajectories: list[Trajectory] = []
    for idx, item in enumerate(records):
        normalized = _normalize_external_log(item, idx)
        try:
            trajectories.append(Trajectory.model_validate(normalized))
        except ValidationError as exc:
            raise ValueError(f"Log record at index {idx} failed Pydantic validation: {exc}") from exc
    return trajectories


def _normalize_external_log(item: dict[str, Any], index: int) -> dict[str, Any]:
    """Normalize common agent log shapes into the Trajectory schema."""
    if "steps" in item and "scenario_id" in item:
        return item

    steps_raw = item.get("steps") or item.get("messages") or []
    normalized_steps: list[dict[str, Any]] = []
    for step_idx, raw_step in enumerate(steps_raw):
        tool_calls = raw_step.get("tool_calls", [])
        normalized_steps.append(
            {
                "turn_index": raw_step.get("turn_index", step_idx),
                "role": raw_step.get("role", "assistant"),
                "content": raw_step.get("content", ""),
                "tool_calls": tool_calls,
                "latency_ms": raw_step.get("latency_ms", 0.0),
                "tokens_in": raw_step.get("tokens_in", 0),
                "tokens_out": raw_step.get("tokens_out", 0),
            }
        )

    total_latency = item.get(
        "total_latency_ms",
        sum(float(s.get("latency_ms", 0.0)) for s in normalized_steps),
    )
    total_tokens = item.get(
        "total_tokens",
        sum(int(s.get("tokens_in", 0)) + int(s.get("tokens_out", 0)) for s in normalized_steps),
    )

    return {
        "id": item.get("id", new_id("traj")),
        "scenario_id": item.get("scenario_id", f"external_log_{index}"),
        "scenario_name": item.get("scenario_name", "External Log Trace"),
        "profile_id": item.get("profile_id", "external"),
        "trial_index": item.get("trial_index", 0),
        "status": item.get("status", "completed"),
        "steps": normalized_steps,
        "total_latency_ms": total_latency,
        "total_tokens": total_tokens,
        "metadata": item.get("metadata", {}),
    }
