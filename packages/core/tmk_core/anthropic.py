"""Anthropic Messages API and Models API adapter."""

import json
from typing import Any

import httpx

from tmk_core.adapter_support import (
    REFUSAL,
    check_request,
    complete_response,
    incomplete,
    malformed,
    request_json,
    token_count,
    usage_counts,
)
from tmk_core.inference import Capabilities, Message, ProviderError, ToolCall, ToolDefinition

ANTHROPIC_CAPABILITIES = {
    model: Capabilities(
        tools=True, structured_outputs=True, vision=True, streaming=True, context_window=context
    )
    for model, context in {
        "claude-haiku-5-5": 1_000_000,
        "claude-sonnet-4-6": 1_000_000,
        "claude-haiku-4-5": 200_000,
        "claude-haiku-4-5-20251001": 200_000,
    }.items()
}


class AnthropicProvider:
    name = "anthropic"

    def __init__(self, model: str, api_key: str, timeout: float, client=None):
        self.model = model
        self.capabilities = ANTHROPIC_CAPABILITIES.get(model, Capabilities())
        self.client = client or httpx.AsyncClient(
            base_url="https://api.anthropic.com",
            headers={"x-api-key": api_key, "anthropic-version": "2023-06-01"},
            timeout=timeout,
        )

    async def check(self):
        data = await request_json(self.client, "GET", f"/v1/models/{self.model}", "Anthropic")
        if not isinstance(data.get("id"), str):
            raise malformed()
        return self.capabilities

    async def close(self):
        await self.client.aclose()

    @staticmethod
    def _messages(messages):
        turns = []
        system = []
        for message in messages:
            if message.role == "system":
                system.append(message.content)
                continue
            role = message.role
            if message.role == "tool":
                if message.result is None:
                    raise ProviderError("invalid_message", "Missing tool result.")
                result = message.result
                role = "user"
                blocks = [
                    {
                        "type": "tool_result",
                        "tool_use_id": result.call_id,
                        "content": result.model_dump_json(),
                        "is_error": not result.ok,
                    }
                ]
            elif message.adapter_state is not None:
                blocks = message.adapter_state
            else:
                blocks = [{"type": "text", "text": message.content}] if message.content else []
                blocks.extend(
                    {
                        "type": "tool_use",
                        "id": call.id,
                        "name": call.name,
                        "input": json.loads(call.arguments),
                    }
                    for call in message.calls
                )
            if blocks:
                if turns and turns[-1]["role"] == role:
                    turns[-1]["content"].extend(blocks)
                else:
                    turns.append({"role": role, "content": list(blocks)})
        return turns, "\n".join(system)

    async def complete(
        self,
        messages: list[Message],
        tools: list[ToolDefinition],
        *,
        output_schema: dict[str, Any] | None = None,
    ):
        check_request(self.capabilities, tools, output_schema, combine=True)
        try:
            turns, system = self._messages(messages)
        except (ValueError, TypeError):
            raise ProviderError("invalid_message", "Invalid conversation history.") from None
        body = {"model": self.model, "messages": turns, "max_tokens": 2048}
        if system:
            body["system"] = system
        if tools:
            body["tools"] = [
                {"name": t.name, "description": t.description, "input_schema": t.input_schema}
                for t in tools
            ]
        if output_schema is not None:
            body["output_config"] = {"format": {"type": "json_schema", "schema": output_schema}}

        data = await request_json(self.client, "POST", "/v1/messages", "Anthropic", json=body)
        try:
            return self._response(data, output_schema)
        except (AttributeError, KeyError, TypeError, ValueError):
            raise malformed() from None

    @staticmethod
    def _response(data, output_schema):
        counts = data.get("usage") or {}
        received = token_count(counts.get("input_tokens"))
        if received is not None:
            received += sum(
                token_count(counts.get(key)) or 0
                for key in ("cache_creation_input_tokens", "cache_read_input_tokens")
            )
        usage = usage_counts(received, counts.get("output_tokens"))
        reason = data.get("stop_reason")
        if reason == "refusal":
            return complete_response(
                Message(role="assistant", content=REFUSAL), usage, None, REFUSAL
            )
        if reason in {"max_tokens", "pause_turn", "model_context_window_exceeded"}:
            raise incomplete(usage)
        if reason not in {"end_turn", "stop_sequence", "tool_use"}:
            raise malformed(usage)
        blocks = data.get("content")
        if not isinstance(blocks, list):
            raise malformed(usage)
        text = []
        calls = []
        for block in blocks:
            if block["type"] == "text":
                text.append(block["text"])
            elif block["type"] == "tool_use":
                calls.append(
                    ToolCall(
                        id=block["id"], name=block["name"], arguments=json.dumps(block["input"])
                    )
                )
            elif block["type"] not in {"thinking", "redacted_thinking"}:
                raise malformed(usage)
        if bool(calls) != (reason == "tool_use"):
            raise malformed(usage)
        message = Message(
            role="assistant", content="".join(text), calls=calls, adapter_state=blocks
        )
        return complete_response(message, usage, output_schema)
