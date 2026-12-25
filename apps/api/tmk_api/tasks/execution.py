"""Execute one validated workflow unit per claim and commit its checkpoint."""

import asyncio
from dataclasses import dataclass
from functools import partial
from time import perf_counter
from uuid import UUID, uuid4

from pydantic import ValidationError
from sqlalchemy import select
from tmk_core.gateway import Selection
from tmk_core.inference import ProviderError, ToolCall, Usage
from tmk_core.runtime import elapsed_ms
from tmk_core.tools import ApprovedAction, ToolContext
from tmk_core.workflow import Budget, State, Step, WorkflowError, encode, resolved_inputs

from tmk_api.tasks.credentials import TaskCredentials
from tmk_api.tasks.models import Approval, Attempt
from tmk_api.tasks.notes import lookup_notes, write_note
from tmk_api.tasks.planner import ResponseError, checked_plan, infer, propose
from tmk_api.tasks.store import (
    Lease,
    LeaseLost,
    TaskStore,
    attempts_for,
    current_attempt,
    db_now,
    event,
    failed_attempt,
    finish_attempt,
    transition,
)

PROVIDER_ERRORS = {
    "provider_auth",
    "provider_rate_limit",
    "provider_timeout",
    "provider_unavailable",
    "model_unavailable",
    "invalid_configuration",
    "invalid_request",
    "provider_failure",
    "unsupported",
    "invalid_response",
    "incomplete_response",
}


@dataclass(frozen=True)
class Work:
    lease: Lease
    attempt_id: UUID
    objective: str
    step: Step | None
    inputs: dict
    budget: Budget
    timeout: float
    timeout_code: str
    selection: Selection
    approval_id: UUID | None


@dataclass(frozen=True)
class Outcome:
    output: dict | None = None
    usage: Usage | None = None
    error: str | None = None
    latency: int | None = None


class Executor:
    def __init__(self, store: TaskStore, credentials: TaskCredentials, registry, read_notes):
        self.store = store
        self.credentials = credentials
        self.inference = credentials.inference
        self.registry = registry
        self.read_notes = read_notes

    def context(self, owner: UUID, approved: ApprovedAction | None = None):
        return ToolContext(
            owner,
            frozenset({"time.read", "math.read", "notes.read", "notes.create"}),
            self.read_notes,
            partial(lookup_notes, self.store.sessions),
            approved,
        )

    async def execute(self, lease: Lease):
        try:
            work = await self.prepare(lease)
            if work is not None:
                if work.approval_id is not None:
                    await self.local_mutation(work)
                else:
                    await self.checkpoint(work, await self.run(work))
        except LeaseLost:
            # A control request can fence this unit before the heartbeat observes it.
            await self.store.release(lease, "worker_interrupted")

    async def prepare(self, lease: Lease) -> Work | None:
        async with self.store.sessions.begin() as session:
            task, now = await self.store.fence(session, lease)
            policy = Budget.model_validate(task.policy)
            remaining = (
                policy.active_seconds
                - task.active_ms / 1000
                - (now - task.claimed_at).total_seconds()
            )
            if remaining <= 0:
                transition(session, task, State.FAILED, now, error="task_timeout")
                return None
            limits = self.inference.settings.limits(local=task.provider == "ollama")
            timeout = min(policy.step_timeout, remaining, limits.provider_timeout)
            selection = self.credentials.resolve(task, timeout)
            if selection is None:
                transition(session, task, State.BLOCKED, now, error="credential_missing")
                return None
            attempts = await attempts_for(session, task)
            outputs = {
                attempt.step_id: attempt.output
                for attempt in attempts
                if attempt.status == "completed" and attempt.kind != "planning"
            }
            approval = step = None
            try:
                if task.plan is None:
                    kind, step_id, effect = "planning", "$plan", "inference"
                    inputs, dependencies = {"objective": task.objective}, []
                else:
                    plan = checked_plan(
                        task.plan,
                        task.objective,
                        self.registry,
                        self.context(task.owner_id),
                        policy,
                        self.inference.redactor(selection.api_key),
                    )
                    step = next(step for step in plan.steps if step.id not in outputs)
                    kind, step_id = step.kind, step.id
                    dependencies = step.dependencies
                    effect = "inference" if kind == "inference" else "pure"
                    inputs = resolved_inputs(step, outputs)
                    if kind == "tool":
                        tool = self.registry.tools[step.tool]
                        effect = tool.side_effect
                        inputs = tool.input_schema.model_validate(inputs).model_dump()
                        timeout = min(timeout, limits.tool_timeout, tool.timeout)
                if self.inference.redactor(selection.api_key).data(inputs) != inputs:
                    raise WorkflowError("unsafe_action_data")
                encode(inputs, 16_384 if kind == "tool" else 160_000)
            except ValidationError:
                transition(session, task, State.FAILED, now, error="invalid_arguments")
                return None
            except WorkflowError as exc:
                transition(session, task, State.FAILED, now, error=exc.code)
                return None

            history = [attempt for attempt in attempts if not attempt.inherited]
            number = max((a.number for a in history if a.step_id == step_id), default=0) + 1
            budget_error = self.budget_error(history, policy, kind, number)
            if budget_error:
                transition(session, task, State.FAILED, now, error=budget_error)
                return None
            if effect == "local_mutation":
                approval = await self.approval(session, task, step, inputs, now)
                if approval is None:
                    return None
            attempt_id = uuid4()
            session.add(
                Attempt(
                    id=attempt_id,
                    task_id=task.id,
                    owner_id=task.owner_id,
                    plan_version=1,
                    step_id=step_id,
                    kind=kind,
                    effect=effect,
                    number=number,
                    status="running",
                    inputs=inputs,
                    dependencies=dependencies,
                    inherited=False,
                )
            )
            event(session, task, "attempt_started", step_id=step_id, attempt=number, kind_name=kind)
            return Work(
                lease,
                attempt_id,
                task.objective,
                step,
                inputs,
                policy,
                timeout,
                "task_timeout" if timeout == remaining else "step_timeout",
                selection,
                approval.id if approval else None,
            )

    @staticmethod
    def budget_error(history, policy, kind, attempt):
        if kind == "planning" and attempt > policy.max_planning_attempts:
            return "planning_limit"
        if kind != "planning" and attempt > policy.max_step_attempts:
            return "attempt_limit"
        if (
            kind in {"planning", "inference"}
            and sum(item.kind in {"planning", "inference"} for item in history)
            >= policy.max_model_requests
        ):
            return "model_limit"
        if kind == "tool" and sum(item.kind == "tool" for item in history) >= policy.max_tool_calls:
            return "tool_limit"
        return None

    @staticmethod
    async def approval(session, task, step, inputs, now):
        approval = await session.scalar(
            select(Approval).where(
                Approval.task_id == task.id,
                Approval.owner_id == task.owner_id,
                Approval.step_id == step.id,
                Approval.plan_version == task.plan_version,
                Approval.status.in_(("pending", "approved")),
            )
        )
        if approval and (approval.tool != step.tool or approval.arguments != inputs):
            approval.status = "revoked"
            approval.decided_at = approval.decided_at or now
            event(session, task, "approval_revoked", approval_id=str(approval.id))
            await session.flush()
            approval = None
        if approval and approval.status == "approved" and approval.consumed_at is None:
            return approval
        if approval is None:
            approval = Approval(
                id=uuid4(),
                task_id=task.id,
                owner_id=task.owner_id,
                step_id=step.id,
                plan_version=task.plan_version,
                tool=step.tool,
                arguments=inputs,
                expected_effect="Create one local note with the title and body shown.",
                reason="Creating a local note changes your stored data.",
                status="pending",
            )
            session.add(approval)
            event(
                session, task, "approval_requested", approval_id=str(approval.id), step_id=step.id
            )
        transition(session, task, State.AWAITING, now)
        return None

    async def run(self, work: Work) -> Outcome:
        started = perf_counter()
        usage = None
        redactor = self.inference.redactor(work.selection.api_key)
        try:
            async with asyncio.timeout(work.timeout):
                if work.step is None or work.step.kind == "inference":
                    async with self.inference.gateway.lease(work.selection) as client:
                        provider = await self.inference.gateway.prepare(client, work.timeout)
                        if work.step is None:
                            output, usage = await propose(
                                provider,
                                work.objective,
                                self.registry,
                                self.context(work.lease.owner_id),
                            )
                            output = checked_plan(
                                output,
                                work.objective,
                                self.registry,
                                self.context(work.lease.owner_id),
                                work.budget,
                                redactor,
                                planning_cost=1,
                            ).model_dump(mode="json")
                        else:
                            output, usage = await infer(provider, work.inputs, redactor)
                elif work.step.kind == "tool":
                    output = await self.run_tool(work, self.context(work.lease.owner_id))
                else:
                    output = work.inputs
                output = redactor.data(output)
                encode(output)
        except ProviderError as exc:
            code = exc.code if exc.code in PROVIDER_ERRORS else "provider_failure"
            return Outcome(usage=exc.usage, error=code, latency=elapsed_ms(started))
        except WorkflowError as exc:
            usage = exc.usage if isinstance(exc, ResponseError) else usage
            return Outcome(usage=usage, error=exc.code, latency=elapsed_ms(started))
        except TimeoutError:
            return Outcome(usage=usage, error=work.timeout_code, latency=elapsed_ms(started))
        return Outcome(output, usage, latency=elapsed_ms(started))

    async def run_tool(self, work: Work, context: ToolContext) -> dict:
        call = ToolCall(
            id=str(work.attempt_id),
            name=work.step.tool,
            arguments=encode(work.inputs, 16_384),
        )
        result = await self.registry.execute(call, context, work.timeout)
        if not result.ok:
            raise WorkflowError(result.data["error"])
        return result.data

    async def local_mutation(self, work: Work):
        async with self.store.sessions.begin() as session:
            task, now = await self.store.fence(session, work.lease)
            attempt = await self.fenced_attempt(session, task, work)
            approval = await session.scalar(
                select(Approval).where(
                    Approval.id == work.approval_id,
                    Approval.task_id == task.id,
                    Approval.owner_id == task.owner_id,
                )
            )
            if (
                approval is None
                or approval.status != "approved"
                or approval.consumed_at is not None
                or approval.tool != work.step.tool
                or approval.arguments != work.inputs
                or approval.step_id != work.step.id
                or approval.plan_version != task.plan_version
            ):
                failed_attempt(session, task, attempt, now, "approval_mismatch")
                return
            started = perf_counter()
            try:
                if self.credentials.resolve(task, work.timeout) is None:
                    raise WorkflowError("credential_missing")
                redactor = self.inference.redactor(work.selection.api_key)
                if redactor.data(work.inputs) != work.inputs:
                    raise WorkflowError("unsafe_action_data")
                # The outer transaction holds the task fence and commits receipt, note and
                # checkpoint together. The savepoint rolls back any failed tool outcome.
                async with asyncio.timeout(work.timeout):
                    async with session.begin_nested():
                        context = self.context(
                            task.owner_id,
                            ApprovedAction(
                                approval.tool,
                                approval.arguments,
                                partial(write_note, session, approval.id),
                            ),
                        )
                        output = await self.run_tool(work, context)
                        encode(output)
            except (WorkflowError, TimeoutError) as exc:
                error = exc.code if isinstance(exc, WorkflowError) else work.timeout_code
                outcome = Outcome(error=error, latency=elapsed_ms(started))
            else:
                outcome = Outcome(output, latency=elapsed_ms(started))
                approval.consumed_at = await db_now(session)
                event(
                    session,
                    task,
                    "approval_consumed",
                    approval_id=str(approval.id),
                    step_id=work.step.id,
                )
            now = await db_now(session)
            if now >= task.lease_until:
                raise LeaseLost
            self.apply(session, task, attempt, work, outcome, now)

    async def checkpoint(self, work: Work, outcome: Outcome):
        async with self.store.sessions.begin() as session:
            task, now = await self.store.fence(session, work.lease)
            attempt = await self.fenced_attempt(session, task, work)
            self.apply(session, task, attempt, work, outcome, now)

    @staticmethod
    async def fenced_attempt(session, task, work):
        attempt = await current_attempt(session, task)
        if attempt is None or attempt.id != work.attempt_id:
            raise LeaseLost
        return attempt

    @staticmethod
    def apply(session, task, attempt, work, outcome, now):
        if outcome.error:
            error = outcome.error
            if work.timeout_code == "task_timeout" and error in {
                "provider_timeout",
                "tool_timeout",
                "step_timeout",
            }:
                error = "task_timeout"
            failed_attempt(
                session,
                task,
                attempt,
                now,
                error,
                latency=outcome.latency,
                usage=outcome.usage,
            )
            return
        finish_attempt(
            attempt,
            now,
            "completed",
            output=outcome.output if work.step else None,
            latency=outcome.latency,
            usage=outcome.usage,
        )
        event(
            session,
            task,
            "attempt_completed",
            step_id=attempt.step_id,
            attempt=attempt.number,
            latency_ms=outcome.latency,
        )
        if work.step is None:
            task.plan = outcome.output
            task.plan_version = 1
            event(
                session,
                task,
                "plan_validated",
                plan_version=task.plan_version,
                total_steps=len(task.plan["steps"]),
            )
        else:
            task.completed_steps += 1
            if work.step.kind == "assemble":
                task.result = outcome.output
                transition(session, task, State.COMPLETED, now)
                return
        transition(session, task, State.QUEUED, now)
