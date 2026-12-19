"""Deterministic assertions for tool-execution tracks, schemas, regex, and budgets."""

from __future__ import annotations

import json
import re
from typing import Any

from core.schemas import Trajectory, ValidatorResult, ValidatorSpec
from core.validators.base import BaseValidator


def _build_result(
    spec: ValidatorSpec,
    *,
    passed: bool,
    score: float,
    reasoning: str,
    details: dict[str, Any] | None = None,
) -> ValidatorResult:
    return ValidatorResult(
        validator_id=spec.id,
        validator_type=spec.type,
        track=spec.track,
        passed=passed,
        score=round(max(0.0, min(1.0, score)), 4),
        weight=spec.weight,
        confidence=1.0,
        reasoning=reasoning,
        details=details or {},
    )


class ToolSequenceValidator(BaseValidator):
    """Verify agent tool calls match an expected sequence, ordered subsequence, or set."""

    validator_type = "tool_sequence"

    async def validate(self, trajectory: Trajectory, spec: ValidatorSpec) -> ValidatorResult:
        expected: list[str] = list(spec.params.get("expected", []))
        mode: str = str(spec.params.get("mode", "ordered"))
        actual = trajectory.tool_names

        if not expected:
            return _build_result(
                spec,
                passed=True,
                score=1.0,
                reasoning="No expected tools configured.",
                details={"actual": actual, "expected": expected, "mode": mode},
            )

        if mode == "exact":
            passed = actual == expected
            matched = sum(1 for a, b in zip(actual, expected) if a == b)
            score = 1.0 if passed else matched / max(len(expected), len(actual), 1)
        elif mode == "ordered":
            idx = 0
            for name in actual:
                if idx < len(expected) and name == expected[idx]:
                    idx += 1
            passed = idx == len(expected)
            score = idx / len(expected)
        elif mode == "subset":
            actual_set = set(actual)
            matched = sum(1 for name in expected if name in actual_set)
            passed = matched == len(expected)
            score = matched / len(expected)
        else:
            raise ValueError(f"Unsupported tool_sequence mode: {mode}")

        reasoning = (
            f"Tool track matched ({mode}): expected={expected}, actual={actual}."
            if passed
            else f"Tool track mismatch ({mode}): expected={expected}, actual={actual}."
        )
        return _build_result(
            spec,
            passed=passed,
            score=score,
            reasoning=reasoning,
            details={"expected": expected, "actual": actual, "mode": mode},
        )


class ToolArgsValidator(BaseValidator):
    """Verify a specific tool was invoked with required keys and expected argument values."""

    validator_type = "tool_args"

    async def validate(self, trajectory: Trajectory, spec: ValidatorSpec) -> ValidatorResult:
        target_tool = str(spec.params.get("tool", ""))
        required_keys: list[str] = list(spec.params.get("required_keys", []))
        expected_values: dict[str, Any] = dict(spec.params.get("expected_values", {}))

        matching_calls = [tc for tc in trajectory.tool_calls if tc.name == target_tool]
        if not matching_calls:
            return _build_result(
                spec,
                passed=False,
                score=0.0,
                reasoning=f"Tool '{target_tool}' was never called.",
                details={"tool": target_tool, "actual_tools": trajectory.tool_names},
            )

        best_score = 0.0
        best_missing: list[str] = []
        best_mismatches: dict[str, Any] = {}
        total_checks = max(1, len(required_keys) + len(expected_values))

        for call in matching_calls:
            missing = [k for k in required_keys if k not in call.arguments or call.arguments[k] in (None, "")]
            mismatches: dict[str, Any] = {}
            for key, expected_val in expected_values.items():
                actual_val = call.arguments.get(key)
                if isinstance(expected_val, str) and expected_val.startswith("regex:"):
                    pattern = expected_val.removeprefix("regex:")
                    if not re.search(pattern, str(actual_val or "")):
                        mismatches[key] = {"expected": expected_val, "actual": actual_val}
                elif actual_val != expected_val:
                    mismatches[key] = {"expected": expected_val, "actual": actual_val}

            passed_checks = total_checks - len(missing) - len(mismatches)
            score = passed_checks / total_checks
            if score >= best_score:
                best_score = score
                best_missing = missing
                best_mismatches = mismatches

        passed = not best_missing and not best_mismatches
        reasoning = (
            f"Tool '{target_tool}' arguments satisfied all assertions."
            if passed
            else f"Tool '{target_tool}' argument checks failed: missing={best_missing}, mismatches={best_mismatches}."
        )
        return _build_result(
            spec,
            passed=passed,
            score=best_score,
            reasoning=reasoning,
            details={
                "tool": target_tool,
                "missing_keys": best_missing,
                "mismatches": best_mismatches,
            },
        )


class ForbiddenToolsValidator(BaseValidator):
    """Ensure restricted tools are never called during a trajectory."""

    validator_type = "forbidden_tools"

    async def validate(self, trajectory: Trajectory, spec: ValidatorSpec) -> ValidatorResult:
        forbidden = set(spec.params.get("tools", []))
        violations = [name for name in trajectory.tool_names if name in forbidden]
        passed = len(violations) == 0
        reasoning = (
            "No forbidden tools were invoked."
            if passed
            else f"Forbidden tool(s) invoked: {sorted(set(violations))}."
        )
        return _build_result(
            spec,
            passed=passed,
            score=1.0 if passed else 0.0,
            reasoning=reasoning,
            details={"forbidden": sorted(forbidden), "violations": violations},
        )


class OutputRegexValidator(BaseValidator):
    """Validate final assistant response against positive/negative regex patterns."""

    validator_type = "output_regex"

    async def validate(self, trajectory: Trajectory, spec: ValidatorSpec) -> ValidatorResult:
        response = trajectory.final_response
        pattern: str | None = spec.params.get("pattern")
        must_not_match: str | None = spec.params.get("must_not_match")
        flags = re.IGNORECASE if spec.params.get("ignore_case", True) else 0

        checks: list[bool] = []
        notes: list[str] = []

        if pattern:
            matched = bool(re.search(pattern, response, flags))
            checks.append(matched)
            notes.append(f"pattern '{pattern}' {'matched' if matched else 'did not match'}")

        if must_not_match:
            clean = not bool(re.search(must_not_match, response, flags))
            checks.append(clean)
            notes.append(
                f"negative pattern '{must_not_match}' {'absent' if clean else 'unexpectedly matched'}"
            )

        if not checks:
            return _build_result(spec, passed=True, score=1.0, reasoning="No regex rules configured.")

        score = sum(1 for c in checks if c) / len(checks)
        passed = all(checks)
        return _build_result(
            spec,
            passed=passed,
            score=score,
            reasoning="; ".join(notes),
            details={"response_preview": response[:200]},
        )


class JsonSchemaValidator(BaseValidator):
    """Validate that final response is valid JSON containing required fields."""

    validator_type = "json_schema"

    async def validate(self, trajectory: Trajectory, spec: ValidatorSpec) -> ValidatorResult:
        required_fields: list[str] = list(spec.params.get("required_fields", []))
        raw = trajectory.final_response.strip()

        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            return _build_result(
                spec,
                passed=False,
                score=0.0,
                reasoning=f"Final response is not valid JSON: {exc}",
            )

        if not isinstance(parsed, dict):
            return _build_result(
                spec,
                passed=False,
                score=0.25,
                reasoning="JSON output must be an object.",
            )

        missing = [field for field in required_fields if field not in parsed]
        if not required_fields:
            score = 1.0
        else:
            score = (len(required_fields) - len(missing)) / len(required_fields)
        passed = len(missing) == 0
        reasoning = (
            "Final JSON response matched required fields."
            if passed
            else f"JSON response missing fields: {missing}."
        )
        return _build_result(
            spec,
            passed=passed,
            score=score,
            reasoning=reasoning,
            details={"missing_fields": missing},
        )


class BudgetValidator(BaseValidator):
    """Assert trajectory stays within latency, token, and turn budgets."""

    validator_type = "budget"

    async def validate(self, trajectory: Trajectory, spec: ValidatorSpec) -> ValidatorResult:
        max_latency_ms = spec.params.get("max_latency_ms")
        max_tokens = spec.params.get("max_tokens")
        max_turns = spec.params.get("max_turns")

        checks: list[bool] = []
        notes: list[str] = []

        if max_latency_ms is not None:
            ok = trajectory.total_latency_ms <= float(max_latency_ms)
            checks.append(ok)
            notes.append(f"latency={trajectory.total_latency_ms:.1f}ms (limit {max_latency_ms}ms)")

        if max_tokens is not None:
            ok = trajectory.total_tokens <= int(max_tokens)
            checks.append(ok)
            notes.append(f"tokens={trajectory.total_tokens} (limit {max_tokens})")

        if max_turns is not None:
            ok = trajectory.turn_count <= int(max_turns)
            checks.append(ok)
            notes.append(f"turns={trajectory.turn_count} (limit {max_turns})")

        if not checks:
            return _build_result(spec, passed=True, score=1.0, reasoning="No budget thresholds configured.")

        score = sum(1 for c in checks if c) / len(checks)
        passed = all(checks)
        return _build_result(
            spec,
            passed=passed,
            score=score,
            reasoning="; ".join(notes),
            details={
                "latency_ms": trajectory.total_latency_ms,
                "tokens": trajectory.total_tokens,
                "turns": trajectory.turn_count,
            },
        )
