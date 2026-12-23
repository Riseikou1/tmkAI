"""Only adapters translate between provider wire formats and core messages."""

import json
import re
from typing import Any

import openai
from jsonschema import Draft202012Validator, ValidationError
from openai import AsyncOpenAI

from tmk_core.inference import (
    Capabilities,
    Message,
    ProviderError,
    Response,
    ToolCall,
    ToolDefinition,
    Usage,
)

# Explicitly verified model families. Unknown models are not advertised as tool-capable.
OPENAI_CAPABILITIES = {
    model: Capabilities(tools=True, structured_outputs=True)
    for model in (
        "gpt-5.4-mini",
        "gpt-6-luna",
        "gpt-4.1",
        "gpt-4.1-mini",
        "gpt-4.1-nano",
        "gpt-4o",
        "gpt-4o-mini",
    )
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
        if output_schema is not None:
            raise ProviderError("unsupported", "Mock inference does not support structured output.")
        last = messages[-1]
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
        self.client = client or AsyncOpenAI(api_key=api_key, timeout=timeout, max_retries=0)

    async def complete(
        self,
        messages: list[Message],
        tools: list[ToolDefinition],
        *,
        output_schema: dict[str, Any] | None = None,
    ) -> Response:
        if output_schema is not None and not self.capabilities.structured_outputs:
            raise ProviderError("unsupported", "Structured output is unavailable for this model.")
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
        if self.model in {"gpt-5.4-mini", "gpt-6-luna"}:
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
            options["parallel_tool_calls"] = False
        if output_schema is not None:
            options["text"] = {
                "format": {
                    "type": "json_schema",
                    "name": "result",
                    "schema": output_schema,
                    "strict": True,
                }
            }
        try:
            result = await self.client.responses.create(
                model=self.model,
                input=items,
                instructions="\n".join(instructions) or None,
                store=False,
                max_output_tokens=2048,
                **options,
            )
        except openai.APITimeoutError as exc:
            raise ProviderError("provider_timeout", "The model request timed out.") from exc
        except openai.AuthenticationError as exc:
            raise ProviderError("provider_auth", "OpenAI authentication failed.") from exc
        except openai.RateLimitError as exc:
            raise ProviderError("provider_rate_limit", "OpenAI rate limit reached.") from exc
        except openai.APIError as exc:
            raise ProviderError(
                "provider_failure", "OpenAI could not complete the request."
            ) from exc

        usage = (
            Usage(input_tokens=result.usage.input_tokens, output_tokens=result.usage.output_tokens)
            if result.usage
            else None
        )
        if result.status != "completed":
            raise ProviderError("incomplete_response", "The model response was incomplete.", usage)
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
        structured = None
        if output_schema is not None and not calls and not refusal:
            try:
                structured = json.loads(message.content)
                Draft202012Validator(output_schema).validate(structured)
            except (ValueError, ValidationError) as exc:
                raise ProviderError(
                    "invalid_output", "Model output failed schema validation.", usage
                ) from exc
        return Response(message=message, usage=usage, structured=structured, refusal=refusal)

    async def close(self):
        await self.client.close()
