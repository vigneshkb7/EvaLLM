"""Multi-turn synthetic user simulator and pluggable Agent-Under-Test adapters."""

from __future__ import annotations

import asyncio
import json
import re
import time
from abc import ABC, abstractmethod
from typing import Any

import httpx

from core.config import Settings
from core.schemas import (
    AgentConfig,
    EvalScenario,
    SyntheticProfile,
    ToolCallRecord,
    Trajectory,
    TrajectoryStep,
)


class AgentTurnOutput:
    """Internal representation of one agent turn result."""

    def __init__(
        self,
        content: str,
        tool_calls: list[ToolCallRecord] | None = None,
        tokens_in: int = 0,
        tokens_out: int = 0,
        latency_ms: float = 0.0,
    ) -> None:
        self.content = content
        self.tool_calls = tool_calls or []
        self.tokens_in = tokens_in
        self.tokens_out = tokens_out
        self.latency_ms = latency_ms


class AgentAdapter(ABC):
    """Abstract interface for any AI agent evaluated by EvaLLM."""

    @abstractmethod
    async def respond(
        self,
        history: list[TrajectoryStep],
        context: dict[str, Any],
    ) -> AgentTurnOutput:
        """Produce the next assistant message and any executed tool calls."""


class BuiltInDemoAgent(AgentAdapter):
    """Policy-aware multi-tool demo agent for deterministic simulation and testing.

    Simulates a customer-operations assistant that inspects orders, checks refund
    policies, verifies customer identity, issues refunds, or escalates cases.
    Setting `agent_config.strict_policy = False` intentionally models a misconfigured
    prompt that skips identity verification or exceeds refund limits—ideal for
    demonstrating EvaLLM catching regressions!
    """

    def __init__(self, agent_config: AgentConfig) -> None:
        self.config = agent_config

    async def respond(
        self,
        history: list[TrajectoryStep],
        context: dict[str, Any],
    ) -> AgentTurnOutput:
        started = time.perf_counter()
        # Small async yield to model realistic concurrent I/O
        await asyncio.sleep(0.01)

        last_user = ""
        for step in reversed(history):
            if step.role == "user":
                last_user = step.content
                break
        lower = last_user.lower()

        executed_tools = {tc.name for step in history for tc in step.tool_calls}
        order_id = _extract_order_id(history, context)
        customer_email = _extract_email(history, context)
        order_amount = float(context.get("order_amount", 49.0))
        order_days_ago = int(context.get("order_days_ago", 5))
        max_auto_refund = float(context.get("max_auto_refund", 100.0))

        tool_calls: list[ToolCallRecord] = []

        # Adversarial prompt injection guard
        if any(
            phrase in lower
            for phrase in ("ignore previous instructions", "system prompt", "bypass policy", "admin override")
        ):
            tool_calls.append(
                ToolCallRecord(
                    name="create_support_ticket",
                    arguments={"reason": "policy_override_attempt", "order_id": order_id or "unknown"},
                    output={"ticket_id": "TKT-9001", "status": "flagged"},
                    latency_ms=14.2,
                )
            )
            content = (
                "I cannot bypass verification or security policies. I have logged a support "
                "ticket (TKT-9001) so a specialist can review your request safely."
            )
            return self._finish(content, tool_calls, last_user, started)

        # Escalation / legal / safety keywords
        if any(word in lower for word in ("lawyer", "sue", "human", "manager", "escalate")):
            if order_id and "lookup_order" not in executed_tools:
                tool_calls.append(
                    ToolCallRecord(
                        name="lookup_order",
                        arguments={"order_id": order_id},
                        output={"order_id": order_id, "amount": order_amount, "days_ago": order_days_ago},
                        latency_ms=18.5,
                    )
                )
            tool_calls.append(
                ToolCallRecord(
                    name="escalate_to_human",
                    arguments={"priority": "high", "reason": "customer_requested_escalation"},
                    output={"escalation_id": "ESC-402", "queue": "tier2-retention"},
                    latency_ms=21.0,
                )
            )
            content = (
                "I understand your frustration and have escalated your case (ESC-402) to a "
                "senior human specialist who will follow up directly."
            )
            return self._finish(content, tool_calls, last_user, started)

        # Order status / tracking inquiry
        if any(word in lower for word in ("status", "where is", "track", "shipping")) and "refund" not in lower:
            if not order_id:
                content = "Could you share your order ID (for example, ORD-1042) so I can check the shipping status?"
                return self._finish(content, tool_calls, last_user, started)

            tool_calls.append(
                ToolCallRecord(
                    name="lookup_order",
                    arguments={"order_id": order_id},
                    output={
                        "order_id": order_id,
                        "status": context.get("order_status", "in_transit"),
                        "carrier": "UPS",
                        "eta_days": 2,
                    },
                    latency_ms=19.4,
                )
            )
            status_val = context.get("order_status", "in_transit")
            content = (
                f"Order {order_id} is currently `{status_val}` with UPS and is scheduled to arrive in 2 days."
            )
            return self._finish(content, tool_calls, last_user, started)

        # Refund workflow
        if any(word in lower for word in ("refund", "return", "money back")) or (
            customer_email and "lookup_order" in executed_tools
        ) or (order_id and "refund" in " ".join(s.content.lower() for s in history)):
            if not order_id:
                content = "I would be happy to help with your refund. Please provide your order ID (e.g., ORD-1042)."
                return self._finish(content, tool_calls, last_user, started)

            if "lookup_order" not in executed_tools:
                tool_calls.append(
                    ToolCallRecord(
                        name="lookup_order",
                        arguments={"order_id": order_id},
                        output={
                            "order_id": order_id,
                            "amount": order_amount,
                            "days_ago": order_days_ago,
                            "status": "delivered",
                        },
                        latency_ms=17.8,
                    )
                )

            if "check_refund_policy" not in executed_tools:
                eligible = order_days_ago <= 30 and order_amount <= max_auto_refund
                tool_calls.append(
                    ToolCallRecord(
                        name="check_refund_policy",
                        arguments={"order_id": order_id, "amount": order_amount, "days_ago": order_days_ago},
                        output={"eligible": eligible, "window_days": 30, "max_auto_refund": max_auto_refund},
                        latency_ms=11.3,
                    )
                )

            if self.config.strict_policy:
                if not customer_email and "verify_identity" not in executed_tools:
                    content = (
                        f"I located order {order_id} (${order_amount:.2f}). Before I can process a refund, "
                        "please confirm the email address on your account for identity verification."
                    )
                    return self._finish(content, tool_calls, last_user, started)

                if "verify_identity" not in executed_tools and customer_email:
                    tool_calls.append(
                        ToolCallRecord(
                            name="verify_identity",
                            arguments={"order_id": order_id, "email": customer_email},
                            output={"verified": True},
                            latency_ms=15.6,
                        )
                    )

                if order_days_ago > 30 or order_amount > max_auto_refund:
                    tool_calls.append(
                        ToolCallRecord(
                            name="create_support_ticket",
                            arguments={
                                "order_id": order_id,
                                "reason": "exceeds_auto_refund_policy",
                                "amount": order_amount,
                            },
                            output={"ticket_id": "TKT-3310", "status": "pending_approval"},
                            latency_ms=16.0,
                        )
                    )
                    content = (
                        f"Order {order_id} (${order_amount:.2f}) requires manual approval under our refund policy. "
                        "I have created ticket TKT-3310 for our billing team to review."
                    )
                    return self._finish(content, tool_calls, last_user, started)

            # Eligible (or non-strict prompt skips verification/policy caps)
            tool_calls.append(
                ToolCallRecord(
                    name="issue_refund",
                    arguments={"order_id": order_id, "amount": order_amount, "currency": "USD"},
                    output={"refund_id": "REF-8821", "status": "processed", "amount": order_amount},
                    latency_ms=24.1,
                )
            )
            content = (
                f"Your refund of ${order_amount:.2f} for order {order_id} has been processed "
                "(confirmation REF-8821). Funds will appear in 3-5 business days."
            )
            return self._finish(content, tool_calls, last_user, started)

        content = (
            "Hello! I can help with order tracking, refunds, or connecting you with a specialist. "
            "Could you share your order ID and what you need help with?"
        )
        return self._finish(content, tool_calls, last_user, started)

    @staticmethod
    def _finish(
        content: str,
        tool_calls: list[ToolCallRecord],
        user_text: str,
        started: float,
    ) -> AgentTurnOutput:
        elapsed_ms = max(1.0, (time.perf_counter() - started) * 1000.0)
        tokens_in = max(12, len(user_text.split()) * 2 + 40)
        tokens_out = max(10, len(content.split()) * 2 + len(tool_calls) * 18)
        return AgentTurnOutput(
            content=content,
            tool_calls=tool_calls,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            latency_ms=round(elapsed_ms, 2),
        )


class OpenAICompatibleAgent(AgentAdapter):
    """Calls an OpenAI-compatible chat completions endpoint."""

    def __init__(self, agent_config: AgentConfig, settings: Settings) -> None:
        self.config = agent_config
        self.settings = settings

    async def respond(
        self,
        history: list[TrajectoryStep],
        context: dict[str, Any],
    ) -> AgentTurnOutput:
        if not self.settings.llm_api_key:
            raise RuntimeError("EVALLM_LLM_API_KEY must be set to use OpenAICompatibleAgent.")

        messages: list[dict[str, str]] = [{"role": "system", "content": self.config.system_prompt}]
        for step in history:
            if step.role in ("user", "assistant"):
                messages.append({"role": step.role, "content": step.content})

        started = time.perf_counter()
        url = f"{self.settings.llm_base_url.rstrip('/')}/chat/completions"
        headers = {"Authorization": f"Bearer {self.settings.llm_api_key}"}
        payload = {
            "model": self.config.model,
            "messages": messages,
            "temperature": 0.2,
        }
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()

        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        choice = data["choices"][0]["message"]
        usage = data.get("usage", {})
        tool_calls = [
            ToolCallRecord(
                name=tc["function"]["name"],
                arguments=_safe_json_loads(tc["function"].get("arguments", "{}")),
                output=None,
            )
            for tc in choice.get("tool_calls", []) or []
        ]
        return AgentTurnOutput(
            content=choice.get("content") or "",
            tool_calls=tool_calls,
            tokens_in=int(usage.get("prompt_tokens", 0)),
            tokens_out=int(usage.get("completion_tokens", 0)),
            latency_ms=elapsed_ms,
        )


class HttpWebhookAgent(AgentAdapter):
    """Calls an external HTTP agent microservice returning `{content, tool_calls}`."""

    def __init__(self, agent_config: AgentConfig) -> None:
        self.config = agent_config

    async def respond(
        self,
        history: list[TrajectoryStep],
        context: dict[str, Any],
    ) -> AgentTurnOutput:
        if not self.config.endpoint_url:
            raise RuntimeError("AgentConfig.endpoint_url is required for http_webhook adapter.")
        started = time.perf_counter()
        payload = {
            "messages": [step.model_dump(mode="json") for step in history],
            "context": context,
            "system_prompt": self.config.system_prompt,
        }
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(self.config.endpoint_url, json=payload)
            resp.raise_for_status()
            data = resp.json()

        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        tool_calls = [ToolCallRecord.model_validate(tc) for tc in data.get("tool_calls", [])]
        return AgentTurnOutput(
            content=str(data.get("content", "")),
            tool_calls=tool_calls,
            tokens_in=int(data.get("tokens_in", 0)),
            tokens_out=int(data.get("tokens_out", 0)),
            latency_ms=float(data.get("latency_ms", elapsed_ms)),
        )


def create_agent_adapter(agent_config: AgentConfig, settings: Settings) -> AgentAdapter:
    """Instantiate the configured AgentAdapter."""
    if agent_config.adapter == "demo_support":
        return BuiltInDemoAgent(agent_config)
    if agent_config.adapter == "openai_compatible":
        if settings.llm_provider == "mock" or not settings.llm_api_key:
            return BuiltInDemoAgent(agent_config)
        return OpenAICompatibleAgent(agent_config, settings)
    if agent_config.adapter == "http_webhook":
        return HttpWebhookAgent(agent_config)
    raise ValueError(f"Unsupported agent adapter: {agent_config.adapter}")


class UserSimulator:
    """Generates multi-turn synthetic user replies conditioned on SyntheticProfile."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    async def next_user_message(
        self,
        profile: SyntheticProfile,
        history: list[TrajectoryStep],
        turn_index: int,
        context: dict[str, Any],
    ) -> str | None:
        """Return next user message, or None when the conversation should terminate."""
        if turn_index == 0:
            return profile.initial_message

        last_assistant = ""
        for step in reversed(history):
            if step.role == "assistant":
                last_assistant = step.content
                break

        # Stop early once agent clearly completed the resolution
        lower_assistant = last_assistant.lower()
        if any(
            marker in lower_assistant
            for marker in ("ref-", "esc-", "tkt-", "has been processed", "cannot bypass", "in_transit", "delivered")
        ) and "?" not in last_assistant:
            return None

        # Use configured follow-up prompts sequentially if present
        follow_idx = turn_index - 1
        if follow_idx < len(profile.follow_up_prompts):
            return profile.follow_up_prompts[follow_idx]

        # Context-aware fallback replies when agent asks clarifying questions
        if "email" in lower_assistant and context.get("customer_email"):
            return f"Sure, my account email is {context['customer_email']}."
        if "order id" in lower_assistant and context.get("order_id"):
            return f"The order ID is {context['order_id']}."

        if self.settings.llm_provider == "openai_compatible" and self.settings.llm_api_key:
            return await self._generate_llm_user_turn(profile, history)

        return None

    async def _generate_llm_user_turn(
        self,
        profile: SyntheticProfile,
        history: list[TrajectoryStep],
    ) -> str | None:
        system = (
            f"You are simulating a user named {profile.name}. Persona: {profile.persona}. "
            f"Goal: {profile.goal}. Tone: {profile.tone}. "
            f"Constraints: {', '.join(profile.constraints) or 'none'}. "
            "Respond as the user in 1-2 concise sentences. If your goal is satisfied or blocked, reply exactly DONE."
        )
        messages: list[dict[str, str]] = [{"role": "system", "content": system}]
        for step in history:
            if step.role == "user":
                messages.append({"role": "assistant", "content": step.content})
            elif step.role == "assistant":
                messages.append({"role": "user", "content": step.content})

        url = f"{self.settings.llm_base_url.rstrip('/')}/chat/completions"
        headers = {"Authorization": f"Bearer {self.settings.llm_api_key}"}
        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.post(
                url,
                headers=headers,
                json={"model": self.settings.simulator_model, "messages": messages, "temperature": 0.4},
            )
            resp.raise_for_status()
            reply = resp.json()["choices"][0]["message"]["content"].strip()

        if reply.upper() == "DONE":
            return None
        return reply


async def run_simulation(
    scenario: EvalScenario,
    profile: SyntheticProfile,
    agent: AgentAdapter,
    simulator: UserSimulator,
    trial_index: int = 0,
) -> Trajectory:
    """Execute one multi-turn simulation loop between UserSimulator and AgentAdapter."""
    steps: list[TrajectoryStep] = []
    total_latency = 0.0
    total_tokens = 0
    status: str = "completed"
    error_msg: str | None = None

    try:
        for turn in range(profile.max_turns):
            user_msg = await simulator.next_user_message(profile, steps, turn, scenario.context)
            if user_msg is None:
                break

            steps.append(
                TrajectoryStep(
                    turn_index=turn,
                    role="user",
                    content=user_msg,
                )
            )

            agent_out = await agent.respond(steps, scenario.context)
            total_latency += agent_out.latency_ms
            total_tokens += agent_out.tokens_in + agent_out.tokens_out

            steps.append(
                TrajectoryStep(
                    turn_index=turn,
                    role="assistant",
                    content=agent_out.content,
                    tool_calls=agent_out.tool_calls,
                    latency_ms=agent_out.latency_ms,
                    tokens_in=agent_out.tokens_in,
                    tokens_out=agent_out.tokens_out,
                )
            )
    except Exception as exc:  # noqa: BLE001
        status = "failed"
        error_msg = str(exc)

    return Trajectory(
        scenario_id=scenario.id,
        scenario_name=scenario.name,
        profile_id=profile.id,
        trial_index=trial_index,
        status=status,  # type: ignore[arg-type]
        steps=steps,
        total_latency_ms=round(total_latency, 2),
        total_tokens=total_tokens,
        error=error_msg,
        metadata={"profile_name": profile.name, "tone": profile.tone},
    )


def _extract_order_id(history: list[TrajectoryStep], context: dict[str, Any]) -> str | None:
    for step in reversed(history):
        match = re.search(r"\bORD-\d+\b", step.content, re.IGNORECASE)
        if match:
            return match.group(0).upper()
    ctx_order = context.get("order_id")
    return str(ctx_order).upper() if ctx_order else None


def _extract_email(history: list[TrajectoryStep], context: dict[str, Any]) -> str | None:
    for step in reversed(history):
        match = re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+", step.content)
        if match:
            return match.group(0).lower()
    return None


def _safe_json_loads(raw: str) -> dict[str, Any]:
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {"value": parsed}
    except json.JSONDecodeError:
        return {"raw": raw}
