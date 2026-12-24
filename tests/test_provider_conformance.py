"""One behavior suite across providers. SDK calls use actual serialization over mock HTTP."""

import asyncio
import json
from contextlib import asynccontextmanager
from uuid import uuid4

import httpx
import pytest
from openai import AsyncOpenAI
from test_core import Audit
from test_openai import response as openai_response
from test_openai import text_item
from tmk_core.anthropic import AnthropicProvider
from tmk_core.gemini import GeminiProvider
from tmk_core.inference import Capabilities, Message, ProviderError, ToolDefinition, ToolResult
from tmk_core.ollama import OLLAMA_ENDPOINT, OLLAMA_MODEL, OllamaProvider, local_endpoint
from tmk_core.providers import MockProvider, OpenAIProvider
from tmk_core.runtime import Agent, Limits
from tmk_core.security import Redactor
from tmk_core.tools import ToolContext, default_registry

CLOUD = ("openai", "anthropic", "gemini")
NETWORK = (*CLOUD, "ollama")
SECRET = "private-fixture-key-82914"
HISTORY = [
    Message(role="system", content="System instruction"),
    Message(role="user", content="Earlier question"),
    Message(role="assistant", content="Earlier answer"),
    Message(role="user", content="Calculate 2 + 3"),
]
TOOL = default_registry().tools["calculate"].definition()
SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "integer"}},
    "required": ["answer"],
    "additionalProperties": False,
}
VALID = {"operation": "add", "left": 2, "right": 3}
USAGE = (20, 10)


def encoded(name, *, text="", calls=(), incomplete=False):
    if name == "openai":
        return openai_response(
            ([text_item(text)] if text else [])
            + [
                {
                    "type": "function_call",
                    "id": f"fc_{i}",
                    "call_id": f"call_{i}",
                    "name": tool,
                    "arguments": json.dumps(args),
                    "status": "completed",
                }
                for i, (tool, args) in enumerate(calls)
            ],
            "incomplete" if incomplete else "completed",
        )
    if name == "anthropic":
        return {
            "content": ([{"type": "text", "text": text}] if text else [])
            + [
                {"type": "tool_use", "id": f"call_{i}", "name": tool, "input": args}
                for i, (tool, args) in enumerate(calls)
            ],
            "stop_reason": "max_tokens" if incomplete else "tool_use" if calls else "end_turn",
            "usage": {"input_tokens": 12, "output_tokens": 10, "cache_read_input_tokens": 8},
        }
    if name == "gemini":
        return {
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": ([{"text": text}] if text else [])
                        + [
                            {
                                "functionCall": {
                                    "name": tool,
                                    "args": args,
                                    **({"id": f"call_{i}"} if i == 0 else {}),
                                },
                                **({"thoughtSignature": "YWJj"} if i == 0 else {}),
                            }
                            for i, (tool, args) in enumerate(calls)
                        ],
                    },
                    "finishReason": "MAX_TOKENS" if incomplete else "STOP",
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 20,
                "candidatesTokenCount": 7,
                "thoughtsTokenCount": 3,
            },
        }
    return {
        "message": {
            "role": "assistant",
            "content": text,
            "tool_calls": [{"function": {"name": tool, "arguments": args}} for tool, args in calls],
        },
        "done": True,
        "done_reason": "length" if incomplete else "stop",
        "prompt_eval_count": 20,
        "eval_count": 10,
    }


@asynccontextmanager
async def adapter(name, handler=None, *, known=True):
    if name == "mock":
        yield MockProvider()
        return
    url = {
        "openai": "https://api.openai.com",
        "anthropic": "https://api.anthropic.com",
        "gemini": "https://generativelanguage.googleapis.com",
        "ollama": OLLAMA_ENDPOINT,
    }[name]
    client = httpx.AsyncClient(base_url=url, transport=httpx.MockTransport(handler))
    model = (
        {
            "openai": "gpt-4.1-mini",
            "anthropic": "claude-sonnet-4-6",
            "gemini": "gemini-3.5-flash-lite",
            "ollama": OLLAMA_MODEL,
        }[name]
        if known
        else "unknown"
    )
    if name == "openai":
        configured = OpenAIProvider(
            model, SECRET, 2, AsyncOpenAI(api_key=SECRET, http_client=client, max_retries=0)
        )
    elif name == "anthropic":
        configured = AnthropicProvider(model, SECRET, 2, client)
    elif name == "gemini":
        configured = GeminiProvider(model, SECRET, 2, client)
    else:
        configured = OllamaProvider(model, url, 2, client)
        if known:
            configured = configured.with_capabilities(
                Capabilities(tools=True, structured_outputs=True)
            )
    try:
        yield configured
    finally:
        await configured.close()
        await client.aclose()


@pytest.fixture(params=(*NETWORK, "mock"))
def name(request):
    return request.param


async def test_text_and_history(name):
    def handler(request):
        expected = {
            "openai": "/v1/responses",
            "anthropic": "/v1/messages",
            "gemini": "/v1beta/models/gemini-3.5-flash-lite:generateContent",
            "ollama": "/api/chat",
        }
        assert request.url.path == expected[name]
        wire = json.loads(request.content)
        assert "System instruction" in str(wire)
        assert "Earlier question" in str(wire)
        assert "Earlier answer" in str(wire)
        assert str(wire).index("Earlier question") < str(wire).index("Earlier answer")
        if name == "gemini":
            assert wire["contents"][1]["role"] == "model"
        return httpx.Response(200, json=encoded(name, text="Reply"))

    async with adapter(name, handler) as provider:
        result = await provider.complete(HISTORY, [])
        assert result.message.role == "assistant"
        if name == "mock":
            assert "Mock inference" in result.message.content
            assert result.usage is None
        else:
            assert result.message.content == "Reply"
            assert (result.usage.input_tokens, result.usage.output_tokens) == USAGE


@pytest.mark.parametrize("count", (1, 2))
async def test_tool_call_and_result_continuation(name, count):
    if name == "mock" and count == 2:
        pytest.skip("Mock generates a single deterministic tool call")
    calls = [("calculate", VALID)] * count
    requests = []

    def handler(request):
        wire = json.loads(request.content)
        requests.append(wire)
        if len(requests) == 1:
            return httpx.Response(200, json=encoded(name, calls=calls))
        if name == "openai":
            items = wire["input"][-count:]
            assert [item["call_id"] for item in items] == [f"call_{i}" for i in range(count)]
            assert all(item["type"] == "function_call_output" for item in items)
        if name == "anthropic":
            items = wire["messages"][-1]["content"]
            assert [item["tool_use_id"] for item in items] == [f"call_{i}" for i in range(count)]
            assert all(item["type"] == "tool_result" and not item["is_error"] for item in items)
        if name == "gemini":
            items = wire["contents"][-1]["parts"]
            assert wire["contents"][-2]["parts"][0]["thoughtSignature"] == "YWJj"
            assert items[0]["functionResponse"]["id"] == "call_0"
            if count == 2:
                assert "id" not in items[1]["functionResponse"]
            assert [item["functionResponse"]["response"]["output"]["value"] for item in items] == [
                5
            ] * count
        if name == "ollama":
            items = wire["messages"][-count:]
            assert wire["stream"] is False
            assert [item["tool_name"] for item in items] == ["calculate"] * count
            assert [json.loads(item["content"])["data"]["value"] for item in items] == [5] * count
        return httpx.Response(200, json=encoded(name, text="5"))

    async with adapter(name, handler) as provider:
        first = await provider.complete(HISTORY, [TOOL])
        assert len(first.message.calls) == count
        assert len({call.id for call in first.message.calls}) == count
        results = [
            Message(
                role="tool",
                result=ToolResult(call_id=call.id, name=call.name, ok=True, data={"value": 5}),
            )
            for call in first.message.calls
        ]
        second = await provider.complete([*HISTORY, first.message, *results], [TOOL])
        assert "5" in second.message.content


@pytest.mark.parametrize("value", ['{"answer":5}', '{"answer":"5"}', '{"answer":NaN}'])
async def test_structured_output_validation(name, value):
    def handler(request):
        wire = json.loads(request.content)
        if name == "openai":
            assert wire["text"]["format"]["schema"] == SCHEMA
        if name == "anthropic":
            assert wire["output_config"]["format"]["schema"] == SCHEMA
        if name == "gemini":
            assert wire["generationConfig"]["responseJsonSchema"] == SCHEMA
        if name == "ollama":
            assert wire["format"] == SCHEMA
        return httpx.Response(200, json=encoded(name, text=value))

    async with adapter(name, handler) as provider:
        if name != "mock" and value == '{"answer":5}':
            result = await provider.complete(HISTORY, [], output_schema=SCHEMA)
            assert result.structured == {"answer": 5}
        else:
            with pytest.raises(ProviderError) as exc:
                await provider.complete(HISTORY, [], output_schema=SCHEMA)
            assert exc.value.code == ("unsupported" if name == "mock" else "invalid_output")


@pytest.mark.parametrize("provider_name", NETWORK)
async def test_unknown_model_gates_capabilities(provider_name):
    def handler(request):
        pytest.fail("Unsupported requests must be rejected before transport")

    async with adapter(provider_name, handler, known=False) as provider:
        for tools, schema in (([TOOL], None), ([], SCHEMA)):
            with pytest.raises(ProviderError) as exc:
                await provider.complete(HISTORY, tools, output_schema=schema)
            assert exc.value.code == "unsupported"


@pytest.mark.parametrize("provider_name", NETWORK)
@pytest.mark.parametrize(
    "tool,args,code",
    [
        ("shell", {"secret": SECRET}, "unknown_tool"),
        ("calculate", {"bad": SECRET}, "invalid_arguments"),
    ],
)
async def test_provider_calls_use_shared_invalid_tool_policy(provider_name, tool, args, code):
    attempts = 0

    def handler(request):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(200, json=encoded(provider_name, calls=[(tool, args)]))
        assert SECRET not in request.content.decode()
        assert code in request.content.decode()
        return httpx.Response(200, json=encoded(provider_name, text="Handled failure"))

    async def no_notes(owner):
        raise AssertionError("Note reader should not run")

    async with adapter(provider_name, handler) as provider:
        audit = Audit()
        agent = Agent(provider, default_registry(), Limits(), Redactor([SECRET]))
        ctx = ToolContext(uuid4(), frozenset({"math.read"}), no_notes)
        assert await agent.run(HISTORY[1:], ctx, audit) == "Handled failure"
        assert audit.results[0].data == {"error": code}
        assert SECRET not in audit.calls[0].arguments


@pytest.mark.parametrize("provider_name", NETWORK)
@pytest.mark.parametrize(
    "status,code",
    [
        (401, "provider_auth"),
        (429, "provider_rate_limit"),
        (500, "provider_failure"),
    ],
)
async def test_status_errors_redact_credentials(provider_name, status, code):
    def handler(request):
        return httpx.Response(status, json={"error": {"message": SECRET, "code": status}})

    async with adapter(provider_name, handler) as provider:
        with pytest.raises(ProviderError) as exc:
            await provider.complete(HISTORY, [])
        assert exc.value.code == code
        assert exc.value.__cause__ is None
        assert SECRET not in str(exc.value)


async def test_gemini_invalid_key_reason():
    def handler(request):
        return httpx.Response(
            400,
            json={
                "error": {
                    "code": 400,
                    "status": "INVALID_ARGUMENT",
                    "message": SECRET,
                    "details": [{"reason": "API_KEY_INVALID"}],
                }
            },
        )

    async with adapter("gemini", handler) as provider:
        with pytest.raises(ProviderError) as exc:
            await provider.complete(HISTORY, [])
        assert exc.value.code == "provider_auth"


@pytest.mark.parametrize("provider_name", NETWORK)
@pytest.mark.parametrize(
    "error,code",
    [
        (httpx.ConnectError, "provider_unavailable"),
        (httpx.ReadTimeout, "provider_timeout"),
    ],
)
async def test_transport_errors(provider_name, error, code):
    def handler(request):
        raise error(SECRET, request=request)

    async with adapter(provider_name, handler) as provider:
        with pytest.raises(ProviderError) as exc:
            await provider.complete(HISTORY, [])
        assert exc.value.code == code
        assert SECRET not in str(exc.value)


@pytest.mark.parametrize("provider_name", NETWORK)
async def test_transport_cancellation(provider_name):
    started, cancelled = asyncio.Event(), asyncio.Event()

    async def handler(request):
        started.set()
        try:
            await asyncio.Future()
        finally:
            cancelled.set()

    async with adapter(provider_name, handler) as provider:
        task = asyncio.create_task(provider.complete(HISTORY, []))
        async with asyncio.timeout(2):
            await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert cancelled.is_set()


@pytest.mark.parametrize("provider_name", NETWORK)
async def test_incomplete_and_malformed(provider_name):
    replies = iter(
        [encoded(provider_name, incomplete=True), encoded(provider_name), {"bad": SECRET}]
    )

    def handler(request):
        return httpx.Response(200, json=next(replies))

    async with adapter(provider_name, handler) as provider:
        for code in ("incomplete_response", "invalid_response", "invalid_response"):
            with pytest.raises(ProviderError) as exc:
                await provider.complete(HISTORY, [])
            assert exc.value.code == code
            assert SECRET not in str(exc.value)
            if code == "incomplete_response":
                assert (exc.value.usage.input_tokens, exc.value.usage.output_tokens) == USAGE


async def test_discovery_model_capabilities_and_missing_models():
    def handler(request):
        if request.url.path == "/api/tags":
            return httpx.Response(
                200,
                json={
                    "models": [
                        {"name": OLLAMA_MODEL},
                        {"name": "qwen:cloud"},
                        {"name": "qwen:local", "remote_model": "qwen"},
                    ]
                },
            )
        assert json.loads(request.content) == {"model": OLLAMA_MODEL}
        return httpx.Response(
            200,
            json={
                "capabilities": ["completion", "tools", "vision"],
                "model_info": {
                    "general.architecture": "qwen35",
                    "qwen35.context_length": 262144,
                },
            },
        )

    async with adapter("ollama", handler) as provider:
        assert await provider.discover() == [OLLAMA_MODEL]
        capabilities = await provider.check()
        assert capabilities.tools and capabilities.structured_outputs and capabilities.vision
        assert capabilities.context_window == 262144
        with pytest.raises(ProviderError) as exc:
            await provider.check([])
        assert exc.value.code == "model_unavailable"


@pytest.mark.parametrize(
    "address",
    [
        "https://ollama.com",
        "http://169.254.169.254",
        "ftp://localhost",
        "http://localhost@elsewhere",
        "http://localhost/api",
        "http://localhost/?key=secret",
        "http://100.100.100.200",
        "http://localhost/#private",
    ],
)
def test_reject_nonlocal_or_credentialed_ollama_endpoint(address):
    with pytest.raises(ProviderError):
        local_endpoint(address)


def test_local_ollama_endpoints():
    for address in (
        OLLAMA_ENDPOINT,
        "http://host.docker.internal:11434",
        "http://192.168.1.9:11434",
        "http://[::1]:11434",
    ):
        assert local_endpoint(address) == address


async def test_mock_does_not_invent_tool_when_unavailable():
    async with adapter("mock") as provider:
        result = await provider.complete(
            HISTORY, [ToolDefinition(name="other", description="Other", input_schema={})]
        )
        assert not result.message.calls
