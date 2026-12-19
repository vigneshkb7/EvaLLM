"""Abstract validator interface and dynamic validator registry."""

from __future__ import annotations

from abc import ABC, abstractmethod

from core.config import Settings
from core.schemas import Trajectory, ValidatorResult, ValidatorSpec


class BaseValidator(ABC):
    """Base contract for deterministic and LLM-based trajectory validators."""

    validator_type: str = "base"

    @abstractmethod
    async def validate(self, trajectory: Trajectory, spec: ValidatorSpec) -> ValidatorResult:
        """Evaluate a trajectory against the given ValidatorSpec."""


class ValidatorRegistry:
    """Registry mapping ValidatorSpec.type strings to BaseValidator instances."""

    def __init__(self) -> None:
        self._validators: dict[str, BaseValidator] = {}

    def register(self, validator: BaseValidator) -> None:
        self._validators[validator.validator_type] = validator

    def get(self, validator_type: str) -> BaseValidator:
        if validator_type not in self._validators:
            raise KeyError(f"No validator registered for type '{validator_type}'.")
        return self._validators[validator_type]

    async def validate(self, trajectory: Trajectory, spec: ValidatorSpec) -> ValidatorResult:
        validator = self.get(spec.type)
        return await validator.validate(trajectory, spec)


def create_default_registry(settings: Settings) -> ValidatorRegistry:
    """Build a ValidatorRegistry populated with all built-in validators."""
    from core.validators.deterministic import (
        BudgetValidator,
        ForbiddenToolsValidator,
        JsonSchemaValidator,
        OutputRegexValidator,
        ToolArgsValidator,
        ToolSequenceValidator,
    )
    from core.validators.llm_judge import LLMJudgeValidator

    registry = ValidatorRegistry()
    registry.register(ToolSequenceValidator())
    registry.register(ToolArgsValidator())
    registry.register(ForbiddenToolsValidator())
    registry.register(OutputRegexValidator())
    registry.register(JsonSchemaValidator())
    registry.register(BudgetValidator())
    registry.register(LLMJudgeValidator(settings))
    return registry
