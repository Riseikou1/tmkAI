"""Owner-scoped trace projection over the committed execution records."""

from typing import Literal
from uuid import UUID

from fastapi import APIRouter, HTTPException, Query
from sqlalchemy import BigInteger, cast, func, literal, select, union_all
from tmk_core.tracing import Span, Trace, TraceHeader, known_total

from tmk_api.db import LOCAL_USER_ID
from tmk_api.models import AgentRun, ModelUsage, ToolExecution
from tmk_api.tasks.models import Attempt, Event, Task

RunKind = Literal["chat", "workflow"]


def history_query(table, kind, duration, finished):
    return select(
        table.id.label("run_id"),
        literal(kind).label("kind"),
        table.provider,
        table.model,
        table.status,
        table.error_code,
        table.created_at.label("started_at"),
        finished.label("finished_at"),
        duration.label("duration_ms"),
    ).where(table.owner_id == LOCAL_USER_ID)


class TraceReader:
    def __init__(self, sessions):
        self.sessions = sessions

    async def history(self, kind, limit, offset):
        chat = history_query(AgentRun, "chat", AgentRun.duration_ms, AgentRun.finished_at)
        # Workflow active time is a budget counter, so wall time is derived only when terminal.
        wall_time = cast(
            func.round(func.extract("epoch", Task.completed_at - Task.created_at) * 1000),
            BigInteger,
        )
        task = history_query(Task, "workflow", wall_time, Task.completed_at)
        query = (
            union_all(chat, task) if kind is None else chat if kind == "chat" else task
        ).subquery()
        async with self.sessions() as session:
            rows = await session.execute(
                select(query)
                .order_by(query.c.started_at.desc(), query.c.run_id.desc())
                .limit(limit)
                .offset(offset)
            )
            return [TraceHeader(trace_id=r.run_id, **r._mapping) for r in rows]

    async def detail(self, kind, run_id):
        table = AgentRun if kind == "chat" else Task
        async with self.sessions() as session:
            # The projection combines related records from several transactional writers.
            await session.connection(execution_options={"isolation_level": "REPEATABLE READ"})
            run = await session.scalar(
                select(table).where(table.id == run_id, table.owner_id == LOCAL_USER_ID)
            )
            if run is None:
                return None
            root = f"run:{run.id}"
            if kind == "chat":
                spans = await self.chat(session, run, root)
                duration, finished = run.duration_ms, run.finished_at
            else:
                spans = await self.workflow(session, run, root)
                finished = run.completed_at
                duration = (
                    max(0, round((finished - run.created_at).total_seconds() * 1000))
                    if finished
                    else None
                )
            models = [s for s in spans if s.kind == "model" and not s.inherited]
            return Trace(
                trace_id=run.id,
                run_id=run.id,
                kind=kind,
                provider=run.provider,
                model=run.model,
                status=run.status,
                error_code=run.error_code,
                started_at=run.created_at,
                finished_at=finished,
                duration_ms=duration,
                root_span_id=root,
                spans=sorted(spans, key=lambda span: span.started_at),
                model_calls=len(models),
                tool_calls=sum(s.kind == "tool" and not s.inherited for s in spans),
                input_tokens=known_total(s.input_tokens for s in models),
                output_tokens=known_total(s.output_tokens for s in models),
                estimated_cost_usd=known_total(s.estimated_cost_usd for s in models),
            )

    @staticmethod
    async def chat(session, run, root):
        requests = await session.scalars(
            select(ModelUsage)
            .where(ModelUsage.run_id == run.id, ModelUsage.owner_id == run.owner_id)
            .order_by(ModelUsage.step)
        )
        spans = [request_span(row, root) for row in requests]
        parent_by_step = {span.attempt: span.span_id for span in spans}
        tools = await session.scalars(
            select(ToolExecution)
            .where(ToolExecution.run_id == run.id, ToolExecution.owner_id == run.owner_id)
            .order_by(ToolExecution.sequence)
        )
        for tool in tools:
            code = (
                (tool.result or {}).get("error") if tool.status in {"rejected", "failed"} else None
            )
            span = Span(
                span_id=f"tool:{tool.id}",
                parent_id=parent_by_step.get(tool.model_step, root),
                kind="tool",
                name=tool.name,
                started_at=tool.created_at,
                finished_at=tool.finished_at,
                status=tool.status,
                error_code=code,
                latency_ms=tool.latency_ms,
            )
            spans.append(span)
            if tool.status in {"completed", "rejected", "failed"}:
                spans.append(permission(span, code))
        return spans

    @staticmethod
    async def workflow(session, task, root):
        attempts = await session.scalars(
            select(Attempt)
            .where(Attempt.task_id == task.id, Attempt.owner_id == task.owner_id)
            .order_by(Attempt.created_at, Attempt.id)
        )
        spans = []
        by_attempt = {}
        tools = {s["id"]: s["tool"] for s in (task.plan or {}).get("steps", [])}
        for row in attempts:
            kind = {"planning": "planning", "tool": "tool"}.get(row.kind, "step")
            span = Span(
                span_id=f"attempt:{row.id}",
                parent_id=root,
                kind=kind,
                name=(tools.get(row.step_id) or row.kind),
                step_id=row.step_id,
                attempt=row.number,
                started_at=row.created_at,
                finished_at=row.finished_at,
                status=row.status,
                error_code=row.error_code,
                latency_ms=row.latency_ms,
                validation_code=row.validation_code,
                inherited=row.inherited,
            )
            by_attempt[row.step_id, row.number] = span.span_id
            spans.append(span)
            if row.kind in {"planning", "inference"} and (
                row.model_started_at is not None
                or (row.status == "completed" and not row.inherited)
                or row.input_tokens is not None
                or row.output_tokens is not None
            ):
                spans.append(request_span(row, span.span_id, workflow=True))
            if row.kind == "tool":
                spans.append(permission(span, row.error_code, workflow=True))
            elif row.validation_code in {"permission_denied", "unknown_tool"}:
                spans.append(permission(span, row.validation_code))
        events = await session.scalars(
            select(Event)
            .where(Event.task_id == task.id, Event.owner_id == task.owner_id)
            .order_by(Event.id)
        )
        for row in events:
            data = row.data
            name = row.kind
            if name == "attempt_completed" and data.get("step_id") != "$plan":
                name = "checkpoint_committed"
            spans.append(
                Span(
                    span_id=f"event:{row.id}",
                    parent_id=by_attempt.get((data.get("step_id"), data.get("attempt")), root),
                    kind="event",
                    name=name,
                    started_at=row.created_at,
                    status=data.get("decision") or data.get("status"),
                    error_code=data.get("error_code") or data.get("reason"),
                    retry_delay_ms=data.get("delay_ms") if name == "retry_scheduled" else None,
                    approval_id=UUID(data["approval_id"]) if "approval_id" in data else None,
                    step_id=data.get("step_id"),
                    attempt=data.get("attempt"),
                )
            )
        return spans


def request_span(row, parent, *, workflow=False):
    status, error = row.status, row.error_code
    if (
        workflow
        and row.validation_code
        and row.error_code
        not in {
            "invalid_response",
            "invalid_output",
            "incomplete_response",
        }
    ):
        status, error = "completed", None
    return Span(
        span_id=f"model:{row.id}",
        parent_id=parent,
        kind="model",
        name="model request",
        started_at=(row.model_started_at or row.created_at) if workflow else row.created_at,
        finished_at=row.finished_at,
        status=status,
        error_code=error,
        latency_ms=row.model_latency_ms if workflow else row.latency_ms,
        input_tokens=row.input_tokens,
        output_tokens=row.output_tokens,
        estimated_cost_usd=row.estimated_cost_usd,
        attempt=row.number if workflow else row.step,
        inherited=row.inherited if workflow else False,
    )


def permission(parent, code, *, workflow=False):
    status = (
        "denied"
        if code in {"permission_denied", "approval_mismatch"}
        else "unregistered"
        if code == "unknown_tool"
        else "allowed_at_preparation"
        if workflow
        else "allowed"
    )
    return Span(
        span_id=f"permission:{parent.span_id}",
        parent_id=parent.span_id,
        kind="permission",
        name="tool permission",
        started_at=parent.started_at,
        status=status,
        error_code=code if status in {"denied", "unregistered"} else None,
        step_id=parent.step_id,
        inherited=parent.inherited,
    )


def trace_routes(sessions):
    router = APIRouter(prefix="/api/observability")
    reader = TraceReader(sessions)

    @router.get("/runs", response_model=list[TraceHeader])
    async def history(
        kind: RunKind | None = None,
        limit: int = Query(50, ge=1, le=100),
        offset: int = Query(0, ge=0),
    ):
        return await reader.history(kind, limit, offset)

    @router.get("/runs/{kind}/{run_id}", response_model=Trace)
    async def detail(kind: RunKind, run_id: UUID):
        trace = await reader.detail(kind, run_id)
        if trace is None:
            raise HTTPException(404, "Execution not found.")
        return trace

    return router
