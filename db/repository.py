"""Repository helpers for persisting and querying EvaLLM runs, trajectories, and alignment."""

from __future__ import annotations

from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from core.schemas import (
    AlignmentDisagreement,
    AlignmentReport,
    EvalRunSummary,
    ToolCallRecord,
    Trajectory,
    TrajectoryStep,
    ValidatorResult,
)
from db.models import (
    AlignmentRunORM,
    EvalRunORM,
    TrajectoryORM,
    TrajectoryStepORM,
    ValidatorResultORM,
)


class EvalRepository:
    """Async repository encapsulating persistence for evaluation and alignment runs."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def save_eval_run(self, summary: EvalRunSummary) -> EvalRunSummary:
        """Persist a full evaluation run along with trajectories, steps, and validator verdicts."""
        run_orm = EvalRunORM(
            id=summary.id,
            recipe_name=summary.recipe_name,
            recipe_version=summary.recipe_version,
            agent_name=summary.agent_name,
            status=summary.status,
            total_trajectories=summary.total_trajectories,
            passed_trajectories=summary.passed_trajectories,
            pass_rate=summary.pass_rate,
            overall_score=summary.overall_score,
            track_scores=summary.track_scores,
            avg_latency_ms=summary.avg_latency_ms,
            total_tokens=summary.total_tokens,
            created_at=summary.created_at,
            completed_at=summary.completed_at,
        )

        for traj in summary.trajectories:
            traj_orm = TrajectoryORM(
                id=traj.id,
                run_id=summary.id,
                scenario_id=traj.scenario_id,
                scenario_name=traj.scenario_name,
                profile_id=traj.profile_id,
                trial_index=traj.trial_index,
                status=traj.status,
                total_latency_ms=traj.total_latency_ms,
                total_tokens=traj.total_tokens,
                track_scores=traj.track_scores,
                overall_score=traj.overall_score,
                passed=traj.passed,
                trace_id=traj.trace_id,
                error=traj.error,
                meta_json=traj.metadata,
            )
            for step in traj.steps:
                traj_orm.steps.append(
                    TrajectoryStepORM(
                        turn_index=step.turn_index,
                        role=step.role,
                        content=step.content,
                        tool_calls=[tc.model_dump(mode="json") for tc in step.tool_calls],
                        latency_ms=step.latency_ms,
                        tokens_in=step.tokens_in,
                        tokens_out=step.tokens_out,
                        timestamp=step.timestamp,
                    )
                )
            for res in traj.validator_results:
                traj_orm.validator_results.append(
                    ValidatorResultORM(
                        validator_id=res.validator_id,
                        validator_type=res.validator_type,
                        track=res.track,
                        passed=res.passed,
                        score=res.score,
                        weight=res.weight,
                        confidence=res.confidence,
                        reasoning=res.reasoning,
                        details=res.details,
                    )
                )
            run_orm.trajectories.append(traj_orm)

        self.session.add(run_orm)
        await self.session.commit()
        return summary

    async def list_eval_runs(self, limit: int = 25) -> list[EvalRunSummary]:
        """List recent evaluation runs ordered by creation time descending."""
        stmt = (
            select(EvalRunORM)
            .order_by(desc(EvalRunORM.created_at))
            .limit(limit)
        )
        rows = (await self.session.execute(stmt)).scalars().all()
        return [_run_orm_to_schema(row, include_trajectories=False) for row in rows]

    async def get_eval_run(self, run_id: str) -> EvalRunSummary | None:
        """Fetch a single evaluation run with all trajectories, steps, and validator results."""
        stmt = (
            select(EvalRunORM)
            .where(EvalRunORM.id == run_id)
            .options(
                selectinload(EvalRunORM.trajectories).selectinload(TrajectoryORM.steps),
                selectinload(EvalRunORM.trajectories).selectinload(TrajectoryORM.validator_results),
            )
        )
        row = (await self.session.execute(stmt)).scalar_one_or_none()
        if row is None:
            return None
        return _run_orm_to_schema(row, include_trajectories=True)

    async def get_trajectory(self, trajectory_id: str) -> Trajectory | None:
        """Fetch one trajectory with complete turn history and validator verdicts."""
        stmt = (
            select(TrajectoryORM)
            .where(TrajectoryORM.id == trajectory_id)
            .options(
                selectinload(TrajectoryORM.steps),
                selectinload(TrajectoryORM.validator_results),
            )
        )
        row = (await self.session.execute(stmt)).scalar_one_or_none()
        if row is None:
            return None
        return _trajectory_orm_to_schema(row)

    async def save_alignment_report(self, report: AlignmentReport) -> AlignmentReport:
        """Persist a judge alignment benchmark report."""
        orm = AlignmentRunORM(
            id=report.id,
            dataset_name=report.dataset_name,
            judge_model=report.judge_model,
            total_cases=report.total_cases,
            agreement_rate=report.agreement_rate,
            cohens_kappa=report.cohens_kappa,
            precision=report.precision,
            recall=report.recall,
            f1_score=report.f1_score,
            pearson_r=report.pearson_r,
            mean_absolute_error=report.mean_absolute_error,
            confusion_matrix=report.confusion_matrix,
            disagreements=[d.model_dump(mode="json") for d in report.disagreements],
            created_at=report.created_at,
        )
        self.session.add(orm)
        await self.session.commit()
        return report

    async def list_alignment_reports(self, limit: int = 20) -> list[AlignmentReport]:
        """List recent alignment benchmark runs."""
        stmt = (
            select(AlignmentRunORM)
            .order_by(desc(AlignmentRunORM.created_at))
            .limit(limit)
        )
        rows = (await self.session.execute(stmt)).scalars().all()
        return [
            AlignmentReport(
                id=row.id,
                dataset_name=row.dataset_name,
                judge_model=row.judge_model,
                total_cases=row.total_cases,
                agreement_rate=row.agreement_rate,
                cohens_kappa=row.cohens_kappa,
                precision=row.precision,
                recall=row.recall,
                f1_score=row.f1_score,
                pearson_r=row.pearson_r,
                mean_absolute_error=row.mean_absolute_error,
                confusion_matrix=row.confusion_matrix,
                disagreements=[
                    AlignmentDisagreement.model_validate(item) for item in row.disagreements
                ],
                created_at=row.created_at,
            )
            for row in rows
        ]


def _run_orm_to_schema(row: EvalRunORM, *, include_trajectories: bool) -> EvalRunSummary:
    trajectories = (
        [_trajectory_orm_to_schema(t) for t in row.trajectories]
        if include_trajectories
        else []
    )
    return EvalRunSummary(
        id=row.id,
        recipe_name=row.recipe_name,
        recipe_version=row.recipe_version,
        agent_name=row.agent_name,
        status=row.status,  # type: ignore[arg-type]
        total_trajectories=row.total_trajectories,
        passed_trajectories=row.passed_trajectories,
        pass_rate=row.pass_rate,
        overall_score=row.overall_score,
        track_scores=row.track_scores or {},
        avg_latency_ms=row.avg_latency_ms,
        total_tokens=row.total_tokens,
        created_at=row.created_at,
        completed_at=row.completed_at,
        trajectories=trajectories,
    )


def _trajectory_orm_to_schema(row: TrajectoryORM) -> Trajectory:
    steps = [
        TrajectoryStep(
            turn_index=step.turn_index,
            role=step.role,  # type: ignore[arg-type]
            content=step.content,
            tool_calls=[ToolCallRecord.model_validate(tc) for tc in (step.tool_calls or [])],
            latency_ms=step.latency_ms,
            tokens_in=step.tokens_in,
            tokens_out=step.tokens_out,
            timestamp=step.timestamp,
        )
        for step in row.steps
    ]
    results = [
        ValidatorResult(
            validator_id=res.validator_id,
            validator_type=res.validator_type,
            track=res.track,
            passed=res.passed,
            score=res.score,
            weight=res.weight,
            confidence=res.confidence,
            reasoning=res.reasoning,
            details=res.details or {},
        )
        for res in row.validator_results
    ]
    return Trajectory(
        id=row.id,
        scenario_id=row.scenario_id,
        scenario_name=row.scenario_name,
        profile_id=row.profile_id,
        trial_index=row.trial_index,
        status=row.status,  # type: ignore[arg-type]
        steps=steps,
        total_latency_ms=row.total_latency_ms,
        total_tokens=row.total_tokens,
        validator_results=results,
        track_scores=row.track_scores or {},
        overall_score=row.overall_score,
        passed=row.passed,
        trace_id=row.trace_id,
        error=row.error,
        metadata=row.meta_json or {},
    )
