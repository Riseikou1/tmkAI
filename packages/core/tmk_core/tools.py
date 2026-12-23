import asyncio
import math
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal, Protocol
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from tmk_core.inference import ToolCall, ToolDefinition, ToolResult


class Schema(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class NoteReader(Protocol):
    async def __call__(self, owner_id: UUID) -> list[dict[str, str]]: ...


@dataclass(frozen=True)
class ToolContext:
    owner_id: UUID
    permissions: frozenset[str]
    read_notes: NoteReader


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    input_schema: type[Schema]
    output_schema: type[Schema]
    permission: str
    side_effect: Literal["read_only", "mutating"]
    timeout: float
    handler: Callable[[Any, ToolContext], Awaitable[Any]]

    def definition(self) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description=self.description,
            input_schema=self.input_schema.model_json_schema(),
        )


class Registry:
    def __init__(self):
        self.tools: dict[str, Tool] = {}

    def register(self, tool: Tool):
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", tool.name):
            raise ValueError("Invalid tool identifier")
        if tool.name in self.tools or not math.isfinite(tool.timeout) or tool.timeout <= 0:
            raise ValueError("Duplicate tool name or invalid timeout")
        self.tools[tool.name] = tool

    def permitted(self, tool: Tool, context: ToolContext) -> bool:
        return tool.side_effect == "read_only" and tool.permission in context.permissions

    def definitions(self, context: ToolContext) -> list[ToolDefinition]:
        return [tool.definition() for tool in self.tools.values() if self.permitted(tool, context)]

    async def execute(self, call: ToolCall, context: ToolContext, time_budget: float) -> ToolResult:
        def failure(code: str) -> ToolResult:
            return ToolResult(call_id=call.id, name=call.name, ok=False, data={"error": code})

        tool = self.tools.get(call.name)
        if not tool:
            return failure("unknown_tool")
        if not self.permitted(tool, context):
            return failure("permission_denied")
        if len(call.arguments) > 16384:
            return failure("invalid_arguments")
        try:
            arguments = tool.input_schema.model_validate_json(call.arguments)
        except ValidationError:
            return failure("invalid_arguments")
        try:
            async with asyncio.timeout(min(time_budget, tool.timeout)):
                result = await tool.handler(arguments, context)
                checked = tool.output_schema.model_validate(result)
        except TimeoutError:
            return failure("tool_timeout")
        except Exception:
            return failure("tool_failure")
        return ToolResult(
            call_id=call.id, name=call.name, ok=True, data=checked.model_dump(mode="json")
        )


class Empty(Schema):
    pass


class TimeOutput(Schema):
    iso: str


class ArithmeticInput(Schema):
    operation: Literal["add", "subtract", "multiply", "divide"]
    left: float = Field(ge=-1e100, le=1e100)
    right: float = Field(ge=-1e100, le=1e100)


class ArithmeticOutput(Schema):
    value: float


class Note(Schema):
    title: str
    body: str


class NotesOutput(Schema):
    notes: list[Note]


async def current_time(_: Empty, context: ToolContext):
    return {"iso": datetime.now(UTC).isoformat()}


async def calculate(args: ArithmeticInput, context: ToolContext):
    match args.operation:
        case "add":
            value = args.left + args.right
        case "subtract":
            value = args.left - args.right
        case "multiply":
            value = args.left * args.right
        case "divide":
            value = args.left / args.right
    return {"value": value}


async def list_notes(_: Empty, context: ToolContext):
    return {"notes": await context.read_notes(context.owner_id)}


def default_registry() -> Registry:
    registry = Registry()
    for tool in (
        Tool(
            "current_time",
            "Get the current UTC date and time.",
            Empty,
            TimeOutput,
            "time.read",
            "read_only",
            2,
            current_time,
        ),
        Tool(
            "calculate",
            "Perform addition, subtraction, multiplication or division.",
            ArithmeticInput,
            ArithmeticOutput,
            "math.read",
            "read_only",
            2,
            calculate,
        ),
        Tool(
            "list_notes",
            "Read existing local notes for the current user.",
            Empty,
            NotesOutput,
            "notes.read",
            "read_only",
            5,
            list_notes,
        ),
    ):
        registry.register(tool)
    return registry
