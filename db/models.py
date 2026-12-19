"""SQLAlchemy 2.0 ORM models for PostgreSQL trajectory histories and alignment benchmarks."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    """Base declarative class for all EvaLLM tables."""


class EvalRunORM(Base):
    """Top-level evaluation run record."""

    __tablename__ = "eval_runs"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    recipe_name: Mapped[str] = mapped_column(String(200), index=True)
    recipe_version: Mapped[str] = mapped_column(String(50), default="1.0")
    agent_name: Mapped[str] = mapped_column(String(200), default="")
    status: Mapped[str] = mapped_column(String(32), default="completed")
    total_trajectories: Mapped[int] = mapped_column(Integer, default=0)
    passed_trajectories: Mapped[int] = mapped_column(Integer, default=0)
    pass_rate: Mapped[float] = mapped_column(Float, default=0.0)
    overall_score: Mapped[float] = mapped_column(Float, default=0.0)
    track_scores: Mapped[dict[str, float]] = mapped_column(JSON, default=dict)
    avg_latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    total_tokens: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    trajectories: Mapped[list[TrajectoryORM]] = relationship(
        back_populates="run",
        cascade="all, delete-orphan",
        order_by="TrajectoryORM.scenario_id, TrajectoryORM.trial_index",
    )


class TrajectoryORM(Base):
    """Individual agent simulation or parsed trajectory record."""

    __tablename__ = "trajectories"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    run_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("eval_runs.id", ondelete="CASCADE"), index=True
    )
    scenario_id: Mapped[str] = mapped_column(String(120), index=True)
    scenario_name: Mapped[str] = mapped_column(String(255), default="")
    profile_id: Mapped[str] = mapped_column(String(120), index=True)
    trial_index: Mapped[int] = mapped_column(Integer, default=0)
    status: Mapped[str] = mapped_column(String(32), default="completed")
    total_latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    total_tokens: Mapped[int] = mapped_column(Integer, default=0)
    track_scores: Mapped[dict[str, float]] = mapped_column(JSON, default=dict)
    overall_score: Mapped[float] = mapped_column(Float, default=0.0)
    passed: Mapped[bool] = mapped_column(Boolean, default=False)
    trace_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    meta_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)

    run: Mapped[EvalRunORM] = relationship(back_populates="trajectories")
    steps: Mapped[list[TrajectoryStepORM]] = relationship(
        back_populates="trajectory",
        cascade="all, delete-orphan",
        order_by="TrajectoryStepORM.id",
    )
    validator_results: Mapped[list[ValidatorResultORM]] = relationship(
        back_populates="trajectory",
        cascade="all, delete-orphan",
        order_by="ValidatorResultORM.id",
    )


class TrajectoryStepORM(Base):
    """Turn-level message and tool-execution history for a trajectory."""

    __tablename__ = "trajectory_steps"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    trajectory_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("trajectories.id", ondelete="CASCADE"), index=True
    )
    turn_index: Mapped[int] = mapped_column(Integer, default=0)
    role: Mapped[str] = mapped_column(String(32))
    content: Mapped[str] = mapped_column(Text, default="")
    tool_calls: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    tokens_in: Mapped[int] = mapped_column(Integer, default=0)
    tokens_out: Mapped[int] = mapped_column(Integer, default=0)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True))

    trajectory: Mapped[TrajectoryORM] = relationship(back_populates="steps")


class ValidatorResultORM(Base):
    """Per-validator verdict and reasoning attached to a trajectory."""

    __tablename__ = "validator_results"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    trajectory_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("trajectories.id", ondelete="CASCADE"), index=True
    )
    validator_id: Mapped[str] = mapped_column(String(120))
    validator_type: Mapped[str] = mapped_column(String(64))
    track: Mapped[str] = mapped_column(String(120), default="general")
    passed: Mapped[bool] = mapped_column(Boolean, default=False)
    score: Mapped[float] = mapped_column(Float, default=0.0)
    weight: Mapped[float] = mapped_column(Float, default=1.0)
    confidence: Mapped[float] = mapped_column(Float, default=1.0)
    reasoning: Mapped[str] = mapped_column(Text, default="")
    details: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)

    trajectory: Mapped[TrajectoryORM] = relationship(back_populates="validator_results")


class AlignmentRunORM(Base):
    """Self-benchmarking alignment report persisted for judge calibration tracking."""

    __tablename__ = "alignment_runs"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    dataset_name: Mapped[str] = mapped_column(String(200), index=True)
    judge_model: Mapped[str] = mapped_column(String(120))
    total_cases: Mapped[int] = mapped_column(Integer, default=0)
    agreement_rate: Mapped[float] = mapped_column(Float, default=0.0)
    cohens_kappa: Mapped[float] = mapped_column(Float, default=0.0)
    precision: Mapped[float] = mapped_column(Float, default=0.0)
    recall: Mapped[float] = mapped_column(Float, default=0.0)
    f1_score: Mapped[float] = mapped_column(Float, default=0.0)
    pearson_r: Mapped[float] = mapped_column(Float, default=0.0)
    mean_absolute_error: Mapped[float] = mapped_column(Float, default=0.0)
    confusion_matrix: Mapped[dict[str, int]] = mapped_column(JSON, default=dict)
    disagreements: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
