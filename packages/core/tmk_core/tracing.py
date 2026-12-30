"""Versioned execution metadata shared by chat, workflows and evaluation."""

from datetime import datetime
from decimal import Decimal
from typing import Literal
from uuid import UUID

from pydantic import Field

from tmk_core.inference import Usage
from tmk_core.tools import Schema


class Price(Schema):
    input_usd_per_million: Decimal = Field(ge=0, le=1_000_000, strict=False)
    output_usd_per_million: Decimal = Field(ge=0, le=1_000_000, strict=False)

    def estimate(self, usage: Usage | None) -> Decimal | None:
        if usage is None or usage.input_tokens is None or usage.output_tokens is None:
            return None
        return (
            self.input_usd_per_million * usage.input_tokens
            + self.output_usd_per_million * usage.output_tokens
        ) / 1_000_000


class TraceHeader(Schema):
    version: Literal[1] = 1
    trace_id: UUID
    run_id: UUID
    kind: Literal["chat", "workflow"]
    provider: str
    model: str
    status: str
    error_code: str | None
    started_at: datetime
    finished_at: datetime | None
    duration_ms: int | None


class Span(Schema):
    span_id: str
    parent_id: str
    kind: Literal["planning", "model", "tool", "permission", "step", "event"]
    name: str
    started_at: datetime
    finished_at: datetime | None = None
    status: str | None = None
    error_code: str | None = None
    latency_ms: int | None = None
    retry_delay_ms: int | None = None
    validation_code: str | None = None
    approval_id: UUID | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    estimated_cost_usd: Decimal | None = None
    step_id: str | None = None
    attempt: int | None = None
    inherited: bool = False


class Trace(TraceHeader):
    root_span_id: str
    spans: list[Span]
    model_calls: int
    tool_calls: int
    input_tokens: int | None
    output_tokens: int | None
    estimated_cost_usd: Decimal | None


def known_total(values):
    values = list(values)
    return sum(values) if values and None not in values else None
