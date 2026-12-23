import json
import os

import httpx
import pytest
from openai import AsyncOpenAI
from tmk_core.inference import Message, ProviderError, ToolResult
from tmk_core.providers import OpenAIProvider
from tmk_core.tools import default_registry


def response(output, status="completed"):
    return {
        "id": "resp_123",
        "object": "response",
        "created_at": 123,
        "model": "gpt-4.1-mini",
        "status": status,
        "output": output,
        "usage": {
            "input_tokens": 20,
            "output_tokens": 10,
            "total_tokens": 30,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens_details": {"reasoning_tokens": 0},
        },
    }


def text_item(text):
    return {
        "type": "message",
        "id": "msg_1",
        "status": "completed",
        "role": "assistant",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    }


async def test_responses_api_tool_roundtrip():
    requests = []

    def handler(request):
        body = json.loads(request.content)
        requests.append(body)
        assert request.url.path == "/v1/responses"
        if len(requests) == 1:
            return httpx.Response(
                200,
                json=response(
                    [
                        {
                            "type": "function_call",
                            "id": "fc_1",
                            "call_id": "call_1",
                            "name": "calculate",
                            "arguments": '{"operation":"add","left":2,"right":3}',
                            "status": "completed",
                        }
                    ]
                ),
            )
        return httpx.Response(200, json=response([text_item("5")]))

    client = AsyncOpenAI(
        api_key="fake", http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )
    provider = OpenAIProvider("gpt-4.1-mini", "fake", 2, client)
    history = [Message(role="user", content="2+3")]
    tool = default_registry().tools["calculate"].definition()
    first = await provider.complete(history, [tool])
    assert first.message.calls[0].id == "call_1"
    assert first.usage.input_tokens == 20
    result = ToolResult(call_id="call_1", name="calculate", ok=True, data={"value": 5})
    second = await provider.complete(
        history + [first.message, Message(role="tool", result=result)], [tool]
    )
    assert second.message.content == "5"
    assert requests[0]["store"] is False
    assert requests[0]["tools"][0]["type"] == "function"
    assert requests[1]["input"][-2]["call_id"] == "call_1"
    assert requests[1]["input"][-1]["type"] == "function_call_output"
    assert requests[1]["input"][-1]["call_id"] == "call_1"
    await provider.close()


async def test_structured_output():
    def handler(request):
        body = json.loads(request.content)
        assert body["text"]["format"]["type"] == "json_schema"
        return httpx.Response(200, json=response([text_item('{"answer":5}')]))

    client = AsyncOpenAI(
        api_key="fake", http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )
    provider = OpenAIProvider("gpt-4.1-mini", "fake", 2, client)
    schema = {
        "type": "object",
        "properties": {"answer": {"type": "integer"}},
        "required": ["answer"],
        "additionalProperties": False,
    }
    result = await provider.complete(
        [Message(role="user", content="2+3")], [], output_schema=schema
    )
    assert result.structured == {"answer": 5}
    await provider.close()


@pytest.mark.parametrize(
    ("status", "code"),
    [(401, "provider_auth"), (429, "provider_rate_limit"), (500, "provider_failure")],
)
async def test_adapter_error_redaction(status, code):
    def handler(request):
        return httpx.Response(status, json={"error": {"message": "sk-raw-secret123456789"}})

    client = AsyncOpenAI(
        api_key="fake",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    provider = OpenAIProvider("gpt-4.1-mini", "fake", 2, client)
    with pytest.raises(ProviderError) as exc:
        await provider.complete([Message(role="user", content="test")], [])
    assert exc.value.code == code
    assert "secret" not in str(exc.value)
    await provider.close()


async def test_unknown_capabilities():
    provider = OpenAIProvider("unknown-model", "fake", 2)
    assert not provider.capabilities.tools
    assert not provider.capabilities.structured_outputs
    with pytest.raises(ProviderError):
        await provider.complete([Message(role="user", content="test")], [], output_schema={})
    await provider.close()


@pytest.mark.live
@pytest.mark.skipif(
    os.getenv("RUN_OPENAI_SMOKE") != "1"
    or not os.getenv("OPENAI_API_KEY")
    or not os.getenv("OPENAI_SMOKE_MODEL"),
    reason="Explicit live API opt-in required",
)
async def test_live_openai():
    provider = OpenAIProvider(os.environ["OPENAI_SMOKE_MODEL"], os.environ["OPENAI_API_KEY"], 20)
    try:
        result = await provider.complete(
            [Message(role="user", content="Reply with the word ready.")], []
        )
        assert result.message.content
    finally:
        await provider.close()


async def test_sdk_timeout_normalized():
    def handler(request):
        raise httpx.ReadTimeout("private error", request=request)

    client = AsyncOpenAI(
        api_key="fake",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    provider = OpenAIProvider("gpt-4.1-mini", "fake", 2, client)
    with pytest.raises(ProviderError) as exc:
        await provider.complete([Message(role="user", content="test")], [])
    assert exc.value.code == "provider_timeout"
    await provider.close()


async def test_incomplete_response_reports_known_usage():
    def handler(request):
        return httpx.Response(200, json=response([], status="incomplete"))

    client = AsyncOpenAI(
        api_key="fake", http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )
    provider = OpenAIProvider("gpt-5.4-mini", "fake", 2, client)
    with pytest.raises(ProviderError) as exc:
        await provider.complete([Message(role="user", content="test")], [])
    assert exc.value.code == "incomplete_response"
    assert exc.value.usage.output_tokens == 10
    await provider.close()


async def test_model_refusal_is_explicit():
    def handler(request):
        item = {
            "type": "message",
            "id": "msg_refusal",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "refusal", "refusal": "I cannot help."}],
        }
        return httpx.Response(200, json=response([item]))

    client = AsyncOpenAI(
        api_key="fake", http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )
    provider = OpenAIProvider("gpt-5.4-mini", "fake", 2, client)
    result = await provider.complete([Message(role="user", content="test")], [])
    assert result.refusal == "I cannot help."
    assert result.structured is None
    assert not result.message.calls
    await provider.close()
