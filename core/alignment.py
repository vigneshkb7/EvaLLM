"""Self-benchmarking engine measuring LLM-as-a-Judge accuracy against human alignment datasets."""

from __future__ import annotations

import asyncio
import math
from pathlib import Path

import yaml

from core.config import Settings
from core.schemas import (
    AlignmentDataset,
    AlignmentDisagreement,
    AlignmentReport,
    ValidatorSpec,
)
from core.validators.llm_judge import LLMJudgeValidator


def load_alignment_dataset(path: Path) -> AlignmentDataset:
    """Load a YAML human-labeled trajectory dataset."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return AlignmentDataset.model_validate(raw)


async def run_alignment_benchmark(
    dataset: AlignmentDataset,
    settings: Settings,
    *,
    threshold: float = 0.7,
    max_concurrency: int = 4,
) -> AlignmentReport:
    """Benchmark LLMJudgeValidator against human annotations and compute alignment metrics."""
    judge = LLMJudgeValidator(settings)
    semaphore = asyncio.Semaphore(max_concurrency)

    async def evaluate_case(index: int, case_id: str, rubric: str, trajectory):
        spec = ValidatorSpec(
            id=f"align_{case_id}",
            type="llm_judge",
            track="alignment",
            threshold=threshold,
            rubric=rubric,
        )
        async with semaphore:
            result = await judge.validate(trajectory, spec)
        return index, result

    tasks = [
        evaluate_case(idx, case.id, case.rubric, case.trajectory)
        for idx, case in enumerate(dataset.cases)
    ]
    evaluated = await asyncio.gather(*tasks)
    evaluated.sort(key=lambda item: item[0])

    tp = fp = tn = fn = 0
    human_scores: list[float] = []
    judge_scores: list[float] = []
    abs_errors: list[float] = []
    disagreements: list[AlignmentDisagreement] = []
    judge_model_name = "heuristic-rubric-judge"

    for idx, result in evaluated:
        case = dataset.cases[idx]
        judge_model_name = str(result.details.get("judge_model", judge_model_name))
        h_pass = case.human_passed
        j_pass = result.passed

        if h_pass and j_pass:
            tp += 1
        elif not h_pass and j_pass:
            fp += 1
        elif not h_pass and not j_pass:
            tn += 1
        else:
            fn += 1

        human_scores.append(case.human_score)
        judge_scores.append(result.score)
        abs_errors.append(abs(case.human_score - result.score))

        if h_pass != j_pass:
            disagreements.append(
                AlignmentDisagreement(
                    case_id=case.id,
                    human_passed=h_pass,
                    judge_passed=j_pass,
                    human_score=case.human_score,
                    judge_score=result.score,
                    human_rationale=case.rationale,
                    judge_reasoning=result.reasoning,
                )
            )

    total = len(dataset.cases)
    agreement_rate = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1_score = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    kappa = _cohens_kappa(tp=tp, fp=fp, tn=tn, fn=fn)
    pearson_r = _pearson_correlation(human_scores, judge_scores)
    mae = sum(abs_errors) / total if total else 0.0

    return AlignmentReport(
        dataset_name=dataset.name,
        judge_model=judge_model_name,
        total_cases=total,
        agreement_rate=round(agreement_rate, 4),
        cohens_kappa=round(kappa, 4),
        precision=round(precision, 4),
        recall=round(recall, 4),
        f1_score=round(f1_score, 4),
        pearson_r=round(pearson_r, 4),
        mean_absolute_error=round(mae, 4),
        confusion_matrix={"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        disagreements=disagreements,
    )


def _cohens_kappa(*, tp: int, fp: int, tn: int, fn: int) -> float:
    total = tp + fp + tn + fn
    if total == 0:
        return 0.0
    po = (tp + tn) / total
    p_yes_human = (tp + fn) / total
    p_yes_judge = (tp + fp) / total
    p_no_human = (tn + fp) / total
    p_no_judge = (tn + fn) / total
    pe = (p_yes_human * p_yes_judge) + (p_no_human * p_no_judge)
    if math.isclose(1.0 - pe, 0.0):
        return 1.0 if math.isclose(po, 1.0) else 0.0
    return (po - pe) / (1.0 - pe)


def _pearson_correlation(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    num = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    den_x = math.sqrt(sum((x - mean_x) ** 2 for x in xs))
    den_y = math.sqrt(sum((y - mean_y) ** 2 for y in ys))
    if math.isclose(den_x * den_y, 0.0):
        return 0.0
    return num / (den_x * den_y)
