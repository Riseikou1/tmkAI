"""Sanitized, ordered boundary fixtures. Replay never constructs a live adapter."""

import json
from collections import deque
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator
from tmk_api.evaluation.faults import Faults
from tmk_core.inference import Capabilities, ProviderError, Response, Usage
from tmk_core.security import Redactor
from tmk_core.tools import Schema
from tmk_core.workflow import encode

MAX_FIXTURE_BYTES = 2_000_000
ERRORS = frozenset(
    {
        "provider_timeout",
        "provider_rate_limit",
        "provider_unavailable",
        "provider_auth",
        "provider_failure",
        "invalid_output",
        "invalid_request",
        "invalid_message",
        "unsupported",
        "model_unavailable",
        "invalid_response",
        "incomplete_response",
        "invalid_configuration",
    }
)
PRIVATE_FIELDS = frozenset(
    {
        "authorization",
        "api_key",
        "apikey",
        "access_token",
        "adapter_state",
        "reasoning",
        "reasoning_content",
        "thinking",
        "thought_signature",
        "thoughtsignature",
    }
)


def clean(value, redact):
    if isinstance(value, dict):
        return {
            redact.text(key): redact_json(item, redact)
            if key in {"arguments", "arguments_json", "content"} and isinstance(item, str)
            else clean(item, redact)
            for key, item in value.items()
            if key.lower().replace("-", "_") not in PRIVATE_FIELDS
        }
    if isinstance(value, list):
        return [clean(item, redact) for item in value]
    return redact.data(value)


def redact_json(value: str, redact: Redactor) -> str:
    try:
        parsed = json.loads(value)
    except (ValueError, RecursionError):
        return redact.text(value)
    filtered = clean(parsed, redact)
    return redact.text(value) if filtered == parsed else encode(filtered)


def fingerprint(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


class Exchange(Schema):
    request: str = Field(pattern=r"^[a-f0-9]{64}$")
    response: dict | None = None
    error: str | None = None
    usage: Usage | None = None

    @model_validator(mode="after")
    def check_outcome(self):
        if (self.response is None) == (self.error is None):
            raise ValueError("An exchange requires exactly one outcome.")
        if self.error is not None and self.error not in ERRORS:
            raise ValueError("Unsupported recorded error code.")
        return self


class ToolExchange(Schema):
    tool: str
    request: str = Field(pattern=r"^[a-f0-9]{64}$")
    output: dict


class Fixture(Schema):
    version: Literal[1] = 1
    case_id: str
    case_digest: str
    capabilities: Capabilities
    models: list[Exchange] = Field(max_length=50)
    tools: list[ToolExchange] = Field(max_length=50)
    decisions: list[dict] = Field(max_length=500)

    @classmethod
    def load(cls, path: Path):
        with path.open("rb") as stream:
            raw = stream.read(MAX_FIXTURE_BYTES + 1)
        if len(raw) > MAX_FIXTURE_BYTES:
            raise ValueError("Replay fixture exceeds the size limit.")
        return cls.model_validate_json(raw)


class EvaluationBoundary:
    def __init__(self, case, redact: Redactor, fixture: Fixture | None, *, record: bool):
        self.redact = redact
        self.permissions = frozenset(case.permissions)
        self.faults = Faults(case.faults, testing=True)
        self.record = record
        self.fixture = fixture
        self.models = deque(fixture.models if fixture else ())
        self.tools = deque(fixture.tools if fixture else ())
        self.capabilities = fixture.capabilities if fixture else None
        self.mismatches: list[str] = []

    def registry(self, registry):
        if not (self.record or self.fixture):
            return registry
        for name, tool in registry.tools.items():
            if tool.side_effect == "read_only":
                registry.tools[name] = replace(tool, handler=self.read_handler(tool))
        return registry

    def read_handler(self, tool):
        async def invoke(arguments, context):
            request = fingerprint(clean(arguments.model_dump(mode="json"), self.redact))
            if self.fixture is not None:
                if not self.tools or (self.tools[0].tool, self.tools[0].request) != (
                    tool.name,
                    request,
                ):
                    self.mismatches.append("read-only tool request diverged")
                    raise ValueError("Replay tool request mismatch.")
                return self.tools.popleft().output
            output = await tool.handler(arguments, context)
            checked = tool.output_schema.model_validate(output).model_dump(mode="json")
            self.tools.append(
                ToolExchange(tool=tool.name, request=request, output=clean(checked, self.redact))
            )
            return output

        return invoke


class BoundaryProvider:
    def __init__(self, selection, boundary: EvaluationBoundary, delegate=None):
        self.name, self.model = selection.provider, selection.model
        self.delegate = delegate
        self.boundary = boundary
        self.capabilities = delegate.capabilities if delegate else boundary.capabilities

    async def prepare(self):
        prepare = getattr(self.delegate, "prepare", None)
        if prepare is not None:
            prepared = await prepare()
            # Ollama can return a capability-specific view over its pooled client.
            view = object.__new__(BoundaryProvider)
            view.name, view.model = self.name, self.model
            view.delegate, view.boundary = prepared, self.boundary
            view.capabilities = prepared.capabilities
            return view
        return self

    async def close(self):
        close = getattr(self.delegate, "close", None)
        if close is not None:
            await close()

    async def complete(self, messages, tools, *, output_schema=None):
        boundary = self.boundary
        request = fingerprint(
            clean(
                {
                    "messages": [m.model_dump(mode="json") for m in messages],
                    "tools": [t.model_dump(mode="json") for t in tools],
                    "schema": output_schema,
                },
                boundary.redact,
            )
        )
        if boundary.fixture is not None:
            if not boundary.models or boundary.models[0].request != request:
                boundary.mismatches.append("model request diverged")
                raise ProviderError("provider_failure", "Replay request mismatch.")
            exchange = boundary.models.popleft()
            if exchange.error:
                raise ProviderError(exchange.error, "Recorded provider failure.", exchange.usage)
            return Response.model_validate(exchange.response)
        boundary.capabilities = self.capabilities
        try:
            response = await self.delegate.complete(messages, tools, output_schema=output_schema)
        except ProviderError as exc:
            boundary.models.append(
                Exchange(
                    request=request,
                    error=exc.code if exc.code in ERRORS else "provider_failure",
                    usage=exc.usage,
                )
            )
            raise
        payload = clean(response.model_dump(mode="json"), boundary.redact)
        encode(payload)
        boundary.models.append(Exchange(request=request, response=payload))
        return response
