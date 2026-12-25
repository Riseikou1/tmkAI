"""Only adapters translate between provider wire formats and core messages."""

import json
import re
from typing import Any

import openai
from openai import AsyncOpenAI
from pydantic import ValidationError

from tmk_core.adapter_support import (
    check_request,
    complete_response,
    connection_error,
    incomplete,
    malformed,
    status_error,
    usage_counts,
)
from tmk_core.inference import (
    Capabilities,
    Message,
    ProviderError,
    Response,
    ToolCall,
    ToolDefinition,
)

# Explicitly verified model families. Unknown models are not advertised as tool-capable.
OPENAI_CAPABILITIES = {
    model: Capabilities(
        tools=True, structured_outputs=True, vision=True, streaming=True, context_window=context
    )
    for model, context in {
        "gpt-5.4-mini": 400_000,
        "gpt-5.4-mini-2026-03-17": 400_000,
        "gpt-6-luna": 1_050_000,
        "gpt-4.1": 1_047_576,
        "gpt-4.1-mini": 1_047_576,
        "gpt-4.1-nano": 1_047_576,
        "gpt-4o": 128_000,
        "gpt-4o-mini": 128_000,
    }.items()
}


class MockProvider:
    name = "mock"
    model = "mock-v1"
    capabilities = Capabilities(tools=True)

    async def complete(
        self,
        messages: list[Message],
        tools: list[ToolDefinition],
        *,
        output_schema: dict[str, Any] | None = None,
    ) -> Response:
        check_request(self.capabilities, tools, output_schema)
        last = messages[-1]
        if messages[0].role == "system":
            from tmk_core.workflow_fixtures import (
                PLAN_REQUEST,
                STEP_REQUEST,
                mock_inference,
                mock_plan,
            )

            if messages[0].content.startswith(PLAN_REQUEST + "\n"):
                objective = json.loads(last.content)["objective"]
                return Response(
                    message=Message(
                        role="assistant",
                        content=json.dumps(mock_plan(objective)),
                    )
                )
            if messages[0].content.startswith(STEP_REQUEST + "\n"):
                return Response(
                    message=Message(role="assistant", content=mock_inference(last.content))
                )
        if last.role == "tool" and last.result:
            result = last.result
            if not result.ok:
                content = f"Tool {result.name} could not complete: {result.data['error']}."
            elif result.name == "calculate":
                content = f"The result is {result.data['value']}."
            elif result.name == "current_time":
                content = f"The current date and time is {result.data['iso']} (UTC)."
            else:
                notes = result.data["notes"]
                content = "\n\n".join(f"{n['title']}\n{n['body']}" for n in notes)
                content = content or "No matching local notes."
            return Response(message=Message(role="assistant", content=content))
        prompt = last.content.lower()
        available = {tool.name for tool in tools}
        name, args = "", {}
        arithmetic = re.fullmatch(
            r"(?:calculate\s+|what is\s+)?(-?\d+(?:\.\d+)?)\s*([+*/×÷-])"
            r"\s*(-?\d+(?:\.\d+)?)\??",
            prompt.strip(),
            flags=re.ASCII,
        )
        if arithmetic:
            left, symbol, right = arithmetic.groups()
            name = "calculate"
            args = {
                "left": float(left),
                "right": float(right),
                "operation": {
                    "+": "add",
                    "-": "subtract",
                    "*": "multiply",
                    "×": "multiply",
                    "/": "divide",
                    "÷": "divide",
                }[symbol],
            }
        elif re.search(r"\b(time|date|today)\b", prompt):
            name = "current_time"
        elif re.search(r"\bnotes?\b", prompt):
            name = "list_notes"
        if name in available:
            return Response(
                message=Message(
                    role="assistant",
                    calls=[ToolCall(id="mock-call-1", name=name, arguments=json.dumps(args))],
                )
            )
        return Response(
            message=Message(
                role="assistant",
                content="Mock inference is active. Try “What time is it?”, “Calculate 24 * 7”, "
                "or “Show my notes”.",
            )
        )


class OpenAIProvider:
    name = "openai"

    def __init__(self, model: str, api_key: str, timeout: float, client: AsyncOpenAI | None = None):
        self.model = model
        self.capabilities = OPENAI_CAPABILITIES.get(model, Capabilities())
        self.client = client or AsyncOpenAI(
            api_key=api_key, base_url="https://api.openai.com/v1", timeout=timeout, max_retries=0
        )

    async def _request(self, operation, **kwargs):
        try:
            return await operation(**kwargs)
        except openai.APITimeoutError:
            raise ProviderError("provider_timeout", "The model request timed out.") from None
        except openai.APIConnectionError:
            raise connection_error("OpenAI") from None
        except openai.APIStatusError as exc:
            raise status_error(exc.status_code, "OpenAI") from None
        except (openai.APIError, ValueError, ValidationError, TypeError):
            raise malformed() from None

    async def check(self):
        await self._request(self.client.models.retrieve, model=self.model)
        return self.capabilities

    async def complete(
        self,
        messages: list[Message],
        tools: list[ToolDefinition],
        *,
        output_schema: dict[str, Any] | None = None,
    ) -> Response:
        check_request(self.capabilities, tools, output_schema, combine=True)
        items: list[Any] = []
        instructions: list[str] = []
        for message in messages:
            if message.role == "system":
                instructions.append(message.content)
            elif message.role == "tool":
                if message.result is None:
                    raise ProviderError("invalid_message", "Missing tool result.")
                items.append(
                    {
                        "type": "function_call_output",
                        "call_id": message.result.call_id,
                        "output": message.result.model_dump_json(),
                    }
                )
            elif message.adapter_state is not None:
                items.extend(message.adapter_state)
            else:
                if message.content:
                    items.append({"role": message.role, "content": message.content})
                items.extend(
                    {
                        "type": "function_call",
                        "call_id": call.id,
                        "name": call.name,
                        "arguments": call.arguments,
                    }
                    for call in message.calls
                )
        options: dict[str, Any] = {}
        if self.model.startswith("gpt-5.4-mini") or self.model == "gpt-6-luna":
            options["reasoning"] = {"effort": "none"}
        if tools and self.capabilities.tools:
            options["tools"] = [
                {
                    "type": "function",
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.input_schema,
                    "strict": False,
                }
                for t in tools
            ]

        if output_schema is not None:
            options["text"] = {
                "format": {
                    "type": "json_schema",
                    "name": "result",
                    "schema": output_schema,
                    "strict": True,
                }
            }
        result = await self._request(
            self.client.responses.create,
            model=self.model,
            input=items,
            instructions="\n".join(instructions) or None,
            store=False,
            include=["reasoning.encrypted_content"],
            max_output_tokens=2048,
            **options,
        )
        try:
            return self._response(result, output_schema)
        except (AttributeError, TypeError, ValueError):
            raise malformed() from None

    @staticmethod
    def _response(result, output_schema):
        usage = (
            usage_counts(
                getattr(result.usage, "input_tokens", None),
                getattr(result.usage, "output_tokens", None),
            )
            if result.usage
            else None
        )
        if result.status == "failed":
            code = getattr(getattr(result, "error", None), "code", None)
            if code in {"rate_limit_exceeded", "insufficient_quota"}:
                raise ProviderError("provider_rate_limit", "OpenAI rate limit reached.", usage)
            raise ProviderError("provider_failure", "OpenAI could not complete the request.", usage)
        if result.status in {"incomplete", "in_progress", "queued", "cancelled"}:
            raise incomplete(usage)
        if result.status != "completed":
            raise malformed(usage)
        calls = [
            ToolCall(id=item.call_id, name=item.name, arguments=item.arguments)
            for item in result.output
            if item.type == "function_call"
        ]
        refusal = next(
            (
                part.refusal
                for item in result.output
                if item.type == "message"
                for part in item.content
                if part.type == "refusal"
            ),
            None,
        )
        message = Message(
            role="assistant",
            content=refusal or result.output_text,
            calls=[] if refusal else calls,
            adapter_state=[item.model_dump(exclude_none=True) for item in result.output],
        )
        return complete_response(message, usage, output_schema, refusal)

    async def close(self):
        await self.client.close()
