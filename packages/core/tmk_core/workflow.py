"""Deterministic task policy and validated, provider-neutral workflow contracts."""

import json
from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import Field, StringConstraints, ValidationError

from tmk_core.tools import Registry, Schema, ToolContext

MAX_STEPS = 16
MAX_PLAN_BYTES = 32_000
MAX_RESULT_BYTES = 160_000
StepID = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_-]{0,39}$")]
FieldName = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]{0,39}$")]


class State(StrEnum):
    PENDING = "pending"
    PLANNING = "planning"
    QUEUED = "queued"
    RUNNING = "running"
    AWAITING = "awaiting_approval"
    PAUSED = "paused"
    BLOCKED = "blocked"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


TERMINAL = frozenset({State.COMPLETED, State.FAILED, State.CANCELLED})
ACTIVE = frozenset({State.PLANNING, State.RUNNING})
CLAIMABLE = frozenset({State.PENDING, State.QUEUED})
STOP = frozenset({State.PAUSED, State.CANCELLED})
WORK_OUTCOMES = frozenset({State.BLOCKED, State.FAILED}) | STOP
TRANSITIONS = {
    State.PENDING: {State.PLANNING, State.PAUSED, State.CANCELLED},
    State.QUEUED: {State.RUNNING, State.PAUSED, State.CANCELLED},
    State.PLANNING: {State.PENDING, State.QUEUED} | WORK_OUTCOMES,
    State.RUNNING: {State.QUEUED, State.AWAITING, State.COMPLETED} | WORK_OUTCOMES,
    State.AWAITING: {State.QUEUED, State.CANCELLED, State.PAUSED},
    State.PAUSED: {State.PENDING, State.QUEUED, State.AWAITING, State.CANCELLED},
    State.BLOCKED: {State.PENDING, State.QUEUED, State.CANCELLED},
}


class Budget(Schema):
    max_planning_attempts: int = Field(2, ge=1, le=4)
    max_steps: int = Field(12, ge=2, le=MAX_STEPS)
    max_model_requests: int = Field(10, ge=1, le=24)
    max_tool_calls: int = Field(12, ge=1, le=32)
    max_step_attempts: int = Field(3, ge=1, le=5)
    step_timeout: float = Field(20, gt=0, le=120)
    active_seconds: float = Field(120, gt=0, le=900)
    retry_base_seconds: float = Field(0.5, ge=0.05, le=10)
    retry_cap_seconds: float = Field(8, ge=0.05, le=60)
    retry_jitter: float = Field(0.25, ge=0, le=1)


class Binding(Schema):
    target: FieldName
    step: StepID
    field: FieldName | None


class Step(Schema):
    id: StepID
    kind: Literal["tool", "inference", "transform", "assemble"]
    tool: str | None
    dependencies: list[StepID] = Field(max_length=MAX_STEPS)
    arguments_json: str = Field(max_length=16_384)
    bindings: list[Binding] = Field(max_length=16)
    expected_output: str = Field(min_length=1, max_length=400)

    def arguments(self) -> dict:
        return decode_object(self.arguments_json, 16_384)


class Plan(Schema):
    objective: str = Field(min_length=1, max_length=12_000)
    steps: list[Step] = Field(min_length=2, max_length=MAX_STEPS)
    completion_criteria: str = Field(min_length=1, max_length=500)


class Instruction(Schema):
    instruction: str = Field(min_length=1, max_length=2000)


class WorkflowError(Exception):
    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


def encode(value: Any, limit: int = MAX_RESULT_BYTES) -> str:
    try:
        encoded = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        if len(encoded.encode("utf-8")) <= limit:
            return encoded
    except (ValueError, TypeError, RecursionError):
        pass
    raise WorkflowError("output_limit")


def decode_object(raw: str, limit: int) -> dict:
    def pairs(items):
        result = dict(items)
        if len(result) != len(items):
            raise ValueError("Duplicate object keys")
        return result

    try:
        if len(raw.encode("utf-8")) <= limit:
            value = json.loads(raw, object_pairs_hook=pairs)
            if isinstance(value, dict):
                encode(value, limit)
                return value
    except (ValueError, RecursionError, WorkflowError):
        pass
    raise WorkflowError("invalid_plan")


def _check_tool(step: Step, args: dict, placeholders: dict, registry: Registry, context):
    tool = registry.tools.get(step.tool or "")
    if tool is None:
        raise WorkflowError("unknown_tool")
    if not registry.workflow_permitted(tool, context):
        raise WorkflowError("permission_denied")
    try:
        tool.input_schema.model_validate({**args, **placeholders})
    except ValidationError:
        raise WorkflowError("invalid_arguments") from None
    return {name: field.annotation for name, field in tool.output_schema.model_fields.items()}


def validate_plan(
    raw: Any,
    objective: str,
    registry: Registry,
    context: ToolContext,
    budget: Budget,
    *,
    planning_cost: int = 0,
) -> Plan:
    encode(raw, MAX_PLAN_BYTES)
    try:
        plan = Plan.model_validate(raw)
    except ValidationError:
        raise WorkflowError("invalid_plan") from None
    if plan.objective != objective:
        raise WorkflowError("invalid_plan")
    if len(plan.steps) > budget.max_steps:
        raise WorkflowError("step_limit")
    remaining = {step.id: step for step in plan.steps}
    if len(remaining) != len(plan.steps):
        raise WorkflowError("invalid_plan")
    if sum(step.kind == "assemble" for step in plan.steps) != 1:
        raise WorkflowError("invalid_plan")
    if set().union(*(set(step.dependencies) for step in plan.steps)) - remaining.keys():
        raise WorkflowError("missing_dependency")
    order: list[Step] = []
    shapes: dict[str, dict] = {}
    ancestors: dict[str, set[str]] = {}
    tools = models = 0
    while remaining:
        step = next((s for s in remaining.values() if set(s.dependencies) <= shapes.keys()), None)
        if step is None:
            raise WorkflowError("cyclic_dependency")
        del remaining[step.id]
        dependencies = set(step.dependencies)
        if len(dependencies) != len(step.dependencies):
            raise WorkflowError("invalid_plan")
        ancestors[step.id] = dependencies.union(*(ancestors[d] for d in dependencies))
        args = step.arguments()
        fields = {}
        for binding in step.bindings:
            if (
                binding.target in args
                or binding.target in fields
                or binding.step not in dependencies
            ):
                raise WorkflowError("invalid_reference")
            source = shapes[binding.step]
            if binding.field is not None and binding.field not in source:
                raise WorkflowError("invalid_reference")
            fields[binding.target] = source[binding.field] if binding.field is not None else dict
        if step.kind == "tool":
            tools += 1
            # Check references against target input types before a source result exists.
            examples = {str: "reference", float: 1.0, int: 1}
            if any(annotation not in examples for annotation in fields.values()):
                raise WorkflowError("invalid_reference")
            placeholders = {name: examples[annotation] for name, annotation in fields.items()}
            if step.tool == "get_note" and "id" in fields:
                placeholders["id"] = "00000000-0000-4000-8000-000000000001"
            shapes[step.id] = _check_tool(step, args, placeholders, registry, context)
        elif step.tool is not None:
            raise WorkflowError("invalid_plan")
        elif step.kind == "inference":
            models += 1
            try:
                Instruction.model_validate(args)
            except ValidationError:
                raise WorkflowError("invalid_arguments") from None
            shapes[step.id] = {"text": str}
        else:
            if args or not fields:
                raise WorkflowError("invalid_arguments")
            shapes[step.id] = fields
        order.append(step)
    if order[-1].kind != "assemble" or len(ancestors[order[-1].id]) != len(order) - 1:
        raise WorkflowError("invalid_plan")
    if tools > budget.max_tool_calls or models + planning_cost > budget.max_model_requests:
        raise WorkflowError("plan_budget")
    return plan.model_copy(update={"steps": order})


def resolved_inputs(step: Step, outputs: dict[str, dict]) -> dict:
    values = {}
    for binding in step.bindings:
        output = outputs[binding.step]
        values[binding.target] = output if binding.field is None else output[binding.field]
    if step.kind == "inference":
        return {**step.arguments(), "sources": values}
    return {**step.arguments(), **values}
