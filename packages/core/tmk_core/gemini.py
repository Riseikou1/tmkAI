"""Stateless Gemini GenerateContent through the Google Gen AI SDK."""

import json
from uuid import uuid4

import httpx
from google import genai
from google.genai import errors, types

from tmk_core.adapter_support import (
    REFUSAL,
    check_request,
    complete_response,
    connection_error,
    incomplete,
    malformed,
    status_error,
    token_count,
    usage_counts,
)
from tmk_core.inference import Capabilities, Message, ProviderError, ToolCall

GEMINI_CAPABILITIES = {
    model: Capabilities(
        tools=True, structured_outputs=True, vision=True, streaming=True, context_window=1_048_576
    )
    for model in ("gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-2.5-flash-lite")
}


class GeminiProvider:
    name = "gemini"

    def __init__(self, model: str, api_key: str, timeout: float, http_client=None):
        self.model = model
        self.capabilities = GEMINI_CAPABILITIES.get(model, Capabilities())
        self.client = genai.Client(
            api_key=api_key,
            vertexai=False,
            http_options=types.HttpOptions(
                base_url="https://generativelanguage.googleapis.com",
                api_version="v1beta",
                timeout=int(timeout * 1000),
                retry_options=types.HttpRetryOptions(attempts=1),
                httpx_async_client=http_client,
            ),
        )
        self.async_client = self.client.aio

    async def close(self):
        await self.async_client.aclose()
        self.client.close()

    async def _request(self, operation, **options):
        try:
            return await operation(**options)
        except errors.APIError as exc:
            body = exc.details.get("error") if isinstance(exc.details, dict) else None
            details = body.get("details", []) if isinstance(body, dict) else []
            if exc.code == 400 and any(
                isinstance(detail, dict) and detail.get("reason") == "API_KEY_INVALID"
                for detail in details or []
            ):
                raise status_error(401, "Gemini") from None
            raise status_error(exc.code, "Gemini") from None
        except httpx.TimeoutException:
            raise ProviderError("provider_timeout", "The model request timed out.") from None
        except httpx.RequestError:
            raise connection_error("Gemini") from None
        except (AttributeError, TypeError, ValueError):
            raise malformed() from None

    async def check(self):
        data = await self._request(self.async_client.models.get, model=self.model)
        if not data.name:
            raise malformed()
        if data.supported_actions is not None and "generateContent" not in data.supported_actions:
            raise ProviderError(
                "unsupported", "The selected Gemini model does not offer text generation."
            )
        return self.capabilities

    @staticmethod
    def _messages(messages):
        system = []
        contents = []
        wire_ids = {}
        for message in messages:
            if message.role == "system":
                system.append(message.content)
                continue
            role = "model" if message.role == "assistant" else "user"
            if message.role == "tool":
                if message.result is None:
                    raise ProviderError("invalid_message", "Missing tool result.")
                result = message.result
                response = {"output" if result.ok else "error": result.data}
                parts = [
                    types.Part(
                        function_response=types.FunctionResponse(
                            id=wire_ids.get(result.call_id), name=result.name, response=response
                        )
                    )
                ]
            elif message.adapter_state is not None:
                parts = [types.Part.model_validate(part) for part in message.adapter_state]
                sdk_calls = (part.function_call for part in parts if part.function_call)
                for call, sdk_call in zip(message.calls, sdk_calls, strict=True):
                    wire_ids[call.id] = sdk_call.id
            else:
                parts = [types.Part(text=message.content)] if message.content else []
                for call in message.calls:
                    wire_ids[call.id] = call.id
                    parts.append(
                        types.Part(
                            function_call=types.FunctionCall(
                                id=call.id, name=call.name, args=json.loads(call.arguments)
                            )
                        )
                    )
            if parts and contents and contents[-1].role == role:
                contents[-1].parts.extend(parts)
            elif parts:
                contents.append(types.Content(role=role, parts=parts))
        return contents, "\n".join(system)

    async def complete(self, messages, tools, *, output_schema=None):
        check_request(self.capabilities, tools, output_schema)
        try:
            contents, system = self._messages(messages)
        except (ValueError, TypeError):
            raise ProviderError("invalid_message", "Invalid conversation history.") from None
        config = types.GenerateContentConfig(
            system_instruction=system or None,
            candidate_count=1,
            max_output_tokens=4096,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )
        if tools:
            config.tools = [
                types.Tool(
                    function_declarations=[
                        types.FunctionDeclaration(
                            name=t.name,
                            description=t.description,
                            parameters_json_schema=t.input_schema,
                        )
                        for t in tools
                    ]
                )
            ]
        if output_schema is not None:
            config.response_mime_type = "application/json"
            config.response_json_schema = output_schema
        result = await self._request(
            self.async_client.models.generate_content,
            model=self.model,
            contents=contents,
            config=config,
        )
        try:
            return self._response(result, output_schema)
        except (AttributeError, TypeError, ValueError):
            raise malformed() from None

    @staticmethod
    def _response(result, output_schema):
        counts = result.usage_metadata
        output = token_count(counts.candidates_token_count) if counts else None
        if output is not None:
            output += token_count(counts.thoughts_token_count) or 0
        usage = usage_counts(counts.prompt_token_count if counts else None, output)
        candidate = result.candidates[0] if result.candidates else None
        refusal_reasons = {
            "SAFETY",
            "RECITATION",
            "BLOCKLIST",
            "PROHIBITED_CONTENT",
            "SPII",
            "IMAGE_SAFETY",
            "MODEL_ARMOR",
        }
        if (
            candidate
            and candidate.finish_reason in refusal_reasons
            or not candidate
            and result.prompt_feedback
            and result.prompt_feedback.block_reason
        ):
            return complete_response(
                Message(role="assistant", content=REFUSAL), usage, None, REFUSAL
            )
        if not candidate:
            raise malformed(usage)
        if candidate.finish_reason in {"MALFORMED_FUNCTION_CALL", "UNEXPECTED_TOOL_CALL"}:
            raise malformed(usage)
        if candidate.finish_reason != "STOP":
            raise incomplete(usage)
        if (
            not candidate.content
            or not candidate.content.parts
            or candidate.content.role not in (None, "model")
        ):
            raise malformed(usage)
        parts = candidate.content.parts
        text = []
        calls = []
        for part in parts:
            if part.function_call:
                call = part.function_call
                calls.append(
                    ToolCall(
                        id=call.id or uuid4().hex,
                        name=call.name,
                        arguments=json.dumps(call.args or {}),
                    )
                )
            elif part.text and not part.thought:
                text.append(part.text)
        message = Message(
            role="assistant",
            content="".join(text),
            calls=calls,
            adapter_state=[part.model_dump(exclude_none=True) for part in parts],
        )
        return complete_response(message, usage, output_schema)
