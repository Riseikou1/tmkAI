"""Application service and durable run audit, independent of HTTP."""

import asyncio
from datetime import UTC, datetime
from time import perf_counter
from uuid import UUID

from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError
from tmk_core.inference import Message as CoreMessage
from tmk_core.inference import ProviderError, ToolCall, ToolResult, Usage
from tmk_core.runtime import Agent, RunError, elapsed_ms
from tmk_core.tools import ToolContext, default_registry

from tmk_api.db import LOCAL_USER_ID
from tmk_api.inference_settings import InferenceSettings
from tmk_api.models import (
    AgentRun,
    AppSetting,
    Conversation,
    Message,
    ModelUsage,
    Note,
    ToolExecution,
)

LOCAL_PERMISSIONS = frozenset({"time.read", "math.read", "notes.read"})


class MissingConversation(Exception):
    pass


class ConversationBusy(Exception):
    pass


class Service:
    def __init__(self, sessions, inference: InferenceSettings):
        self.sessions = sessions
        self.inference = inference
        self.registry = default_registry()
        self.permissions = LOCAL_PERMISSIONS
        self.owner = LOCAL_USER_ID

    async def initialize(self):
        async with self.sessions.begin() as session:
            # Single API process. A restart interrupts prior unfinished runs.
            now = datetime.now(UTC)
            await session.execute(
                update(ToolExecution)
                .where(ToolExecution.status == "running", ToolExecution.owner_id == self.owner)
                .values(status="interrupted", finished_at=now)
            )
            await session.execute(
                update(AgentRun)
                .where(AgentRun.status == "running", AgentRun.owner_id == self.owner)
                .values(
                    status="interrupted",
                    finished_at=now,
                    error_code="interrupted",
                    error_message="Execution was interrupted by an application restart.",
                )
            )
            setting = await session.scalar(
                select(AppSetting).where(
                    AppSetting.owner_id == self.owner, AppSetting.key == "inference_v2"
                )
            )
            if setting:
                self.inference.restore(setting.value)
            await session.execute(
                update(ModelUsage)
                .where(ModelUsage.owner_id == self.owner, ModelUsage.status == "running")
                .values(status="interrupted", finished_at=now, error_code="interrupted")
            )

    async def create(self):
        async with self.sessions.begin() as session:
            conversation = Conversation(owner_id=self.owner, title="New conversation")
            session.add(conversation)
            await session.flush()
        return conversation

    async def conversations(self):
        async with self.sessions() as session:
            return list(
                await session.scalars(
                    select(Conversation)
                    .where(Conversation.owner_id == self.owner)
                    .order_by(Conversation.updated_at.desc())
                )
            )

    async def detail(self, conversation_id: UUID):
        async with self.sessions() as session:
            conversation = await session.scalar(
                select(Conversation).where(
                    Conversation.id == conversation_id, Conversation.owner_id == self.owner
                )
            )
            if not conversation:
                raise MissingConversation
            messages = list(
                await session.scalars(
                    select(Message)
                    .where(
                        Message.conversation_id == conversation_id, Message.owner_id == self.owner
                    )
                    .order_by(Message.created_at, Message.id)
                )
            )
            runs = list(
                await session.scalars(
                    select(AgentRun)
                    .where(
                        AgentRun.conversation_id == conversation_id, AgentRun.owner_id == self.owner
                    )
                    .order_by(AgentRun.created_at)
                )
            )
            tools = list(
                await session.scalars(
                    select(ToolExecution)
                    .where(
                        ToolExecution.run_id.in_([run.id for run in runs]),
                        ToolExecution.owner_id == self.owner,
                    )
                    .order_by(ToolExecution.sequence)
                )
            )
            requests = list(
                await session.scalars(
                    select(ModelUsage)
                    .where(
                        ModelUsage.run_id.in_([run.id for run in runs]),
                        ModelUsage.owner_id == self.owner,
                    )
                    .order_by(ModelUsage.step)
                )
            )
            return conversation, messages, runs, tools, requests

    async def read_notes(self, owner_id: UUID):
        async with self.sessions() as session:
            notes = await session.scalars(
                select(Note)
                .where(Note.owner_id == owner_id)
                .order_by(Note.created_at, Note.id)
                .limit(20)
            )
            return [{"title": note.title, "body": note.body[:4000]} for note in notes]

    async def send(self, conversation_id: UUID, content: str):
        selection = self.inference.selection()
        definition = self.inference.gateway.definition(selection.provider)
        limits = self.inference.settings.limits(local=definition.mode == "local")
        redact = self.inference.redactor(selection.api_key)
        content = redact.text(content)
        started = perf_counter()
        run_id = None
        try:
            async with self.sessions.begin() as session:
                conversation = await session.scalar(
                    select(Conversation)
                    .where(Conversation.id == conversation_id, Conversation.owner_id == self.owner)
                    .with_for_update()
                )
                if not conversation:
                    raise MissingConversation
                active = await session.scalar(
                    select(AgentRun.id).where(
                        AgentRun.conversation_id == conversation_id,
                        AgentRun.status == "running",
                        AgentRun.owner_id == self.owner,
                    )
                )
                if active:
                    raise ConversationBusy
                previous = list(
                    await session.scalars(
                        select(Message)
                        .where(
                            Message.conversation_id == conversation_id,
                            Message.owner_id == self.owner,
                        )
                        .order_by(Message.created_at.desc(), Message.id.desc())
                        .limit(40)
                    )
                )
                run = AgentRun(
                    owner_id=self.owner,
                    conversation_id=conversation_id,
                    provider=selection.provider,
                    model=selection.model,
                    status="running",
                )
                session.add(run)
                await session.flush()
                run_id = run.id
                session.add(
                    Message(
                        owner_id=self.owner,
                        conversation_id=conversation_id,
                        run_id=run.id,
                        role="user",
                        content=content,
                    )
                )
                if not previous:
                    conversation.title = " ".join(content.split())[:80]
                conversation.updated_at = datetime.now(UTC)
        except IntegrityError as exc:
            if getattr(exc.orig, "sqlstate", None) == "23505":
                raise ConversationBusy from exc
            raise
        except asyncio.CancelledError:
            if run_id is not None:
                await self.finish(
                    run_id,
                    conversation_id,
                    elapsed_ms(started),
                    error_code="interrupted",
                    error_message="Execution was cancelled.",
                )
            raise

        history = [
            CoreMessage(role=m.role, content=redact.text(m.content)) for m in reversed(previous)
        ]
        history.append(CoreMessage(role="user", content=content))
        observer = Audit(
            self.sessions,
            self.owner,
            run.id,
            self.inference.settings.price(selection.provider, selection.model),
        )
        context = ToolContext(self.owner, self.permissions, self.read_notes)
        answer, error_code, error_message = None, None, None
        try:
            # A settings save may have committed while this run was being persisted.
            temporary = selection != self.inference.selection()
            async with self.inference.gateway.lease(selection, temporary=temporary) as provider:
                provider = await self.inference.gateway.prepare(provider, limits.provider_timeout)
                answer = await Agent(provider, self.registry, limits, redact).run(
                    history, context, observer
                )
        except (ProviderError, RunError) as exc:
            error_code, error_message = exc.code, redact.text(str(exc))
        except asyncio.CancelledError:
            error_code, error_message = "interrupted", "Execution was cancelled."
            raise
        except Exception:
            error_code, error_message = "internal_error", "Execution failed unexpectedly."
        finally:
            finish = asyncio.create_task(
                self.finish(
                    run.id,
                    conversation_id,
                    elapsed_ms(started),
                    answer=answer,
                    error_code=error_code,
                    error_message=error_message,
                )
            )
            try:
                await asyncio.shield(finish)
            except asyncio.CancelledError:
                await finish
                raise
        return run.id

    async def finish(
        self,
        run_id,
        conversation_id,
        duration_ms,
        *,
        answer=None,
        error_code=None,
        error_message=None,
    ):
        async with self.sessions.begin() as session:
            now = datetime.now(UTC)
            run = await session.scalar(
                select(AgentRun).where(AgentRun.id == run_id, AgentRun.owner_id == self.owner)
            )
            if run is None:
                return
            run.status = (
                "completed"
                if answer is not None
                else "interrupted"
                if error_code == "interrupted"
                else "failed"
            )
            run.error_code = error_code
            run.error_message = error_message
            run.duration_ms = duration_ms
            run.finished_at = now
            await session.execute(
                update(ToolExecution)
                .where(
                    ToolExecution.owner_id == self.owner,
                    ToolExecution.run_id == run_id,
                    ToolExecution.status == "running",
                )
                .values(status="interrupted", finished_at=now)
            )
            await session.execute(
                update(ModelUsage)
                .where(
                    ModelUsage.owner_id == self.owner,
                    ModelUsage.run_id == run_id,
                    ModelUsage.status == "running",
                )
                .values(
                    status="interrupted", error_code=error_code or "interrupted", finished_at=now
                )
            )
            if answer is not None:
                session.add(
                    Message(
                        owner_id=self.owner,
                        conversation_id=conversation_id,
                        run_id=run_id,
                        role="assistant",
                        content=answer,
                    )
                )
            await session.execute(
                update(Conversation)
                .where(Conversation.id == conversation_id, Conversation.owner_id == self.owner)
                .values(updated_at=now)
            )


class Audit:
    def __init__(self, sessions, owner, run_id, price):
        self.sessions = sessions
        self.owner = owner
        self.run_id = run_id
        self.price = price
        self.model_step = None
        self.tool_start = None

    async def model_started(self, step: int):
        self.model_step = step
        async with self.sessions.begin() as session:
            session.add(
                ModelUsage(owner_id=self.owner, run_id=self.run_id, step=step, status="running")
            )

    async def model_finished(
        self, step: int, usage: Usage | None, latency_ms: int, error_code: str | None
    ):
        async with self.sessions.begin() as session:
            await session.execute(
                update(ModelUsage)
                .where(
                    ModelUsage.owner_id == self.owner,
                    ModelUsage.run_id == self.run_id,
                    ModelUsage.step == step,
                )
                .values(
                    status="interrupted"
                    if error_code == "interrupted"
                    else "completed"
                    if error_code in (None, "refused")
                    else "failed",
                    input_tokens=usage.input_tokens if usage else None,
                    output_tokens=usage.output_tokens if usage else None,
                    latency_ms=latency_ms,
                    estimated_cost_usd=self.price.estimate(usage) if self.price else None,
                    error_code=error_code,
                    finished_at=datetime.now(UTC),
                )
            )

    async def tool_started(self, sequence: int, call: ToolCall):
        async with self.sessions.begin() as session:
            session.add(
                ToolExecution(
                    owner_id=self.owner,
                    run_id=self.run_id,
                    sequence=sequence,
                    model_step=self.model_step,
                    call_id=call.id,
                    name=call.name,
                    arguments=call.arguments,
                    status="running",
                )
            )

        self.tool_start = perf_counter()

    async def tool_finished(self, sequence: int, result: ToolResult):
        latency = elapsed_ms(self.tool_start)
        rejected = result.data.get("error") in (
            "unknown_tool",
            "permission_denied",
            "invalid_arguments",
        )
        async with self.sessions.begin() as session:
            await session.execute(
                update(ToolExecution)
                .where(
                    ToolExecution.owner_id == self.owner,
                    ToolExecution.run_id == self.run_id,
                    ToolExecution.sequence == sequence,
                )
                .values(
                    status="completed" if result.ok else "rejected" if rejected else "failed",
                    result=result.data,
                    latency_ms=latency,
                    finished_at=datetime.now(UTC),
                )
            )
