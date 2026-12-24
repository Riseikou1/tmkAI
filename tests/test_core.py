import asyncio
import json
from dataclasses import dataclass, field
from uuid import uuid4

import pytest
from tmk_core.inference import (
    Capabilities,
    Message,
    ProviderError,
    Response,
    ToolCall,
    ToolResult,
    Usage,
)
from tmk_core.providers import MockProvider
from tmk_core.runtime import Agent, Limits, RunError
from tmk_core.security import Redactor
from tmk_core.tools import Empty, Registry, Tool, ToolContext, default_registry


async def notes(owner):
    return [{"title": "Test", "body": "Read-only note"}]


def context(permissions=frozenset({"time.read", "math.read", "notes.read"})):
    return ToolContext(uuid4(), permissions, notes)


@dataclass
class Audit:
    calls: list[ToolCall] = field(default_factory=list)
    results: list[ToolResult] = field(default_factory=list)
    usages: list = field(default_factory=list)

    async def model_started(self, step):
        pass

    async def model_finished(self, step, usage, latency_ms, error_code):
        self.usages.append((step, usage, latency_ms, error_code))

    async def tool_started(self, sequence, call):
        self.calls.append(call)

    async def tool_finished(self, sequence, result):
        self.results.append(result)


def test_provider_neutral_messages():
    call = ToolCall(id="a", name="calculate", arguments='{"left":2}')
    msg = Message(role="assistant", calls=[call], adapter_state={"internal": "secret"})
    assert Message.model_validate_json(msg.model_dump_json()).calls == [call]
    assert "adapter_state" not in msg.model_dump()
    assert Usage(input_tokens=3, output_tokens=2).output_tokens == 2


@pytest.mark.parametrize(
    ("prompt", "tool", "expected"),
    [
        ("Calculate 24 * 7", "calculate", "168"),
        ("What time is it?", "current_time", "UTC"),
        ("Show my notes", "list_notes", "Read-only note"),
    ],
)
async def test_mock_execution(prompt, tool, expected):
    audit = Audit()
    agent = Agent(MockProvider(), default_registry(), Limits(), Redactor([]))
    result = await agent.run([Message(role="user", content=prompt)], context(), audit)
    assert expected in result
    assert audit.calls[0].name == tool
    assert audit.results[0].ok
    assert len(audit.usages) == 2
    assert audit.usages[0][1] is None


@pytest.mark.parametrize(
    ("name", "args", "permissions", "code"),
    [
        ("shell", "{}", {"math.read"}, "unknown_tool"),
        ("calculate", "{}", {"math.read"}, "invalid_arguments"),
        (
            "calculate",
            '{"operation":"add","left":"1","right":2}',
            {"math.read"},
            "invalid_arguments",
        ),
        (
            "calculate",
            '{"operation":"add","left":1,"right":2,"evil":1}',
            {"math.read"},
            "invalid_arguments",
        ),
        ("calculate", '{"operation":"add","left":1,"right":2}', set(), "permission_denied"),
        ("calculate", '{"operation":"divide","left":1,"right":0}', {"math.read"}, "tool_failure"),
    ],
)
async def test_tool_rejections(name, args, permissions, code):
    result = await default_registry().execute(
        ToolCall(id="x", name=name, arguments=args),
        context(frozenset(permissions)),
        1,
    )
    assert not result.ok
    assert result.data == {"error": code}


async def test_registry_denies_mutation_even_when_permission_present():
    async def handler(args, ctx):
        pytest.fail("Mutating tool invoked")

    registry = Registry()
    tool = Tool("mutate", "Mutation", Empty, Empty, "write", "mutating", 1, handler)
    registry.register(tool)
    with pytest.raises(ValueError):
        registry.register(tool)
    ctx = context(frozenset({"write"}))
    assert registry.definitions(ctx) == []
    result = await registry.execute(ToolCall(id="a", name="mutate", arguments="{}"), ctx, 1)
    assert result.data["error"] == "permission_denied"


async def test_output_validation_and_timeout():
    async def invalid(args, ctx):
        return {"unexpected": True}

    async def slow(args, ctx):
        await asyncio.sleep(1)
        return {}

    registry = Registry()
    for name, handler in [("invalid", invalid), ("slow", slow)]:
        registry.register(Tool(name, name, Empty, Empty, "math.read", "read_only", 0.01, handler))
    for name, expected in [("invalid", "tool_failure"), ("slow", "tool_timeout")]:
        result = await registry.execute(ToolCall(id="x", name=name, arguments="{}"), context(), 1)
        assert result.data["error"] == expected


class LoopProvider(MockProvider):
    async def complete(self, messages, tools, **kwargs):
        return Response(
            message=Message(
                role="assistant", calls=[ToolCall(id="x", name="current_time", arguments="{}")]
            )
        )


@pytest.mark.parametrize(
    ("limits", "error", "count"),
    [
        (Limits(steps=2, tool_calls=5), "step_limit", 2),
        (Limits(steps=5, tool_calls=1), "tool_limit", 1),
    ],
)
async def test_execution_limits(limits, error, count):
    audit = Audit()
    agent = Agent(LoopProvider(), default_registry(), limits, Redactor([]))
    with pytest.raises(RunError) as exc:
        await agent.run([Message(role="user", content="loop")], context(), audit)
    assert exc.value.code == error
    assert len(audit.calls) == count


class FailingProvider(MockProvider):
    async def complete(self, messages, tools, **kwargs):
        raise ProviderError("provider_failure", "Safe error")


class SlowProvider(MockProvider):
    async def complete(self, messages, tools, **kwargs):
        await asyncio.sleep(2)


@pytest.mark.parametrize(
    ("provider", "limits", "code"),
    [
        (FailingProvider(), Limits(), "provider_failure"),
        (SlowProvider(), Limits(provider_timeout=0.01), "provider_timeout"),
        (SlowProvider(), Limits(deadline=0.01), "deadline"),
    ],
)
async def test_provider_failures(provider, limits, code):
    with pytest.raises(RunError) as exc:
        await Agent(provider, default_registry(), limits, Redactor([])).run(
            [Message(role="user", content="hi")], context(), Audit()
        )
    assert exc.value.code == code


async def test_cancellation_propagates():
    task = asyncio.create_task(
        Agent(SlowProvider(), default_registry(), Limits(), Redactor([])).run(
            [Message(role="user", content="hi")], context(), Audit()
        )
    )
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


def test_redactor():
    secret = "sk-test-credential123456"
    redactor = Redactor(["private-db-pass", secret])
    value = redactor.data({"key": [f"password private-db-pass {secret}", "sk-abcdefghijklmnop"]})
    assert secret not in json.dumps(value)
    assert "private-db-pass" not in json.dumps(value)
    assert "sk-abcdefghijklmnop" not in json.dumps(value)


async def test_mock_structured_capability():
    provider = MockProvider()
    assert provider.capabilities == Capabilities(tools=True)
    with pytest.raises(ProviderError, match="does not support"):
        await provider.complete([Message(role="user", content="test")], [], output_schema={})


async def test_agent_rechecks_permissions_after_model_requests_hidden_tool():
    audit = Audit()
    agent = Agent(LoopProvider(), default_registry(), Limits(steps=1), Redactor([]))
    with pytest.raises(RunError, match="maximum number of model steps"):
        await agent.run([Message(role="user", content="time")], context(frozenset()), audit)
    assert audit.results[0].data == {"error": "permission_denied"}


async def test_mock_does_not_partially_evaluate_complex_expressions():
    audit = Audit()
    agent = Agent(MockProvider(), default_registry(), Limits(), Redactor([]))
    answer = await agent.run([Message(role="user", content="Calculate 2+3*4")], context(), audit)
    assert "Mock inference is active" in answer
    assert not audit.calls
