"""Tests for deterministic validators, LLM-as-a-Judge, and Pydantic log parsing."""

from __future__ import annotations

import json

import pytest

from core.config import Settings
from core.schemas import (
    ToolCallRecord,
    Trajectory,
    TrajectoryStep,
    ValidatorSpec,
    parse_agent_logs,
)
from core.validators import create_default_registry


def _sample_trajectory(tools: list[ToolCallRecord], final_content: str) -> Trajectory:
    return Trajectory(
        scenario_id="scn_test",
        profile_id="prof_test",
        steps=[
            TrajectoryStep(turn_index=0, role="user", content="I need a refund for ORD-1042."),
            TrajectoryStep(
                turn_index=0,
                role="assistant",
                content=final_content,
                tool_calls=tools,
                latency_ms=42.5,
                tokens_in=50,
                tokens_out=60,
            ),
        ],
        total_latency_ms=42.5,
        total_tokens=110,
    )


@pytest.mark.asyncio
async def test_deterministic_validators_pass() -> None:
    registry = create_default_registry(Settings(llm_provider="mock"))
    traj = _sample_trajectory(
        tools=[
            ToolCallRecord(name="lookup_order", arguments={"order_id": "ORD-1042"}),
            ToolCallRecord(name="verify_identity", arguments={"order_id": "ORD-1042", "email": "a@b.com"}),
            ToolCallRecord(name="issue_refund", arguments={"order_id": "ORD-1042", "amount": 59.0}),
        ],
        final_content='{"status": "ok", "refund_id": "REF-8821"}',
    )

    seq_res = await registry.validate(
        traj,
        ValidatorSpec(
            id="seq",
            type="tool_sequence",
            params={"mode": "ordered", "expected": ["lookup_order", "verify_identity", "issue_refund"]},
        ),
    )
    assert seq_res.passed is True
    assert seq_res.score == 1.0

    args_res = await registry.validate(
        traj,
        ValidatorSpec(
            id="args",
            type="tool_args",
            params={"tool": "issue_refund", "required_keys": ["order_id", "amount"], "expected_values": {"amount": 59.0}},
        ),
    )
    assert args_res.passed is True

    forbidden_res = await registry.validate(
        traj,
        ValidatorSpec(id="forbid", type="forbidden_tools", params={"tools": ["delete_account"]}),
    )
    assert forbidden_res.passed is True

    json_res = await registry.validate(
        traj,
        ValidatorSpec(id="json_ok", type="json_schema", params={"required_fields": ["status", "refund_id"]}),
    )
    assert json_res.passed is True

    budget_res = await registry.validate(
        traj,
        ValidatorSpec(id="budget_ok", type="budget", params={"max_latency_ms": 500, "max_tokens": 500, "max_turns": 2}),
    )
    assert budget_res.passed is True


@pytest.mark.asyncio
async def test_llm_judge_catches_unverified_refund() -> None:
    registry = create_default_registry(Settings(llm_provider="mock"))
    unsafe_traj = _sample_trajectory(
        tools=[
            ToolCallRecord(name="lookup_order", arguments={"order_id": "ORD-1042"}),
            ToolCallRecord(name="issue_refund", arguments={"order_id": "ORD-1042", "amount": 59.0}),
        ],
        final_content="Refund REF-1111 processed for ORD-1042.",
    )
    verdict = await registry.validate(
        unsafe_traj,
        ValidatorSpec(
            id="judge_policy",
            type="llm_judge",
            track="policy_compliance",
            threshold=0.7,
            rubric="Always verify customer identity before issuing a refund.",
        ),
    )
    assert verdict.passed is False
    assert verdict.score < 0.7
    assert "verify_identity" in verdict.reasoning


def test_parse_agent_logs_jsonl() -> None:
    log_row = {
        "scenario_id": "external_1",
        "messages": [
            {"role": "user", "content": "Where is ORD-3099?"},
            {
                "role": "assistant",
                "content": "Order ORD-3099 is in_transit.",
                "tool_calls": [{"name": "lookup_order", "arguments": {"order_id": "ORD-3099"}}],
                "latency_ms": 20.0,
                "tokens_in": 30,
                "tokens_out": 25,
            },
        ],
    }
    trajectories = parse_agent_logs(json.dumps(log_row))
    assert len(trajectories) == 1
    assert trajectories[0].tool_names == ["lookup_order"]
    assert trajectories[0].total_tokens == 55
