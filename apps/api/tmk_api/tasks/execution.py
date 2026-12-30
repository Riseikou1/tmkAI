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
from tmk_core.workflow import (
    MAX_PLAN_BYTES,
    Budget,
    State,
    Step,
    WorkflowError,
    encode,
    resolved_inputs,
)

from tmk_api.evaluation.faults import Faults, SimulatedInterruption
from tmk_api.tasks.credentials import TaskCredentials
from tmk_api.tasks.models import Approval, Attempt
from tmk_api.tasks.notes import lookup_notes, write_note
from tmk_api.tasks.planner import (
    CORRECTIONS,
    ResponseError,
    checked_plan,
    infer,
    proposal_digest,
    propose,
)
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
    "invalid_output",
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
    planning_attempt: int
    correction: str | None
    previous_proposals: frozenset[str]


@dataclass(frozen=True)
class Outcome:
    output: dict | None = None
    usage: Usage | None = None
    error: str | None = None
    latency: int | None = None
    validation_code: str | None = None
    digest: str | None = None
    model_latency: int | None = None


class Executor:
    def __init__(
        self,
        store: TaskStore,
        credentials: TaskCredentials,
        registry,
        read_notes,
        *,
        faults: Faults | None = None,
        permissions: frozenset[str] | None = None,
    ):
        self.store = store
        self.credentials = credentials
        self.inference = credentials.inference
        self.registry = registry
        self.read_notes = read_notes
        self.faults = faults
        allowed = frozenset({"time.read", "math.read", "notes.read", "notes.create"})
        self.permissions = allowed if permissions is None else allowed & permissions

    def context(self, owner: UUID, approved: ApprovedAction | None = None):
        return ToolContext(
            owner,
            self.permissions,
            self.read_notes,
            partial(lookup_notes, self.store.sessions),
            approved,
        )

    async def execute(self, lease: Lease):
        try:
            work = await self.prepare(lease)
            if work is not None:
                failure = self.faults and self.faults.take(
                    work.step.id if work.step else "$plan", "worker_interrupted", "lease_expired"
                )
                if failure == "worker_interrupted":
                    raise SimulatedInterruption
                if failure == "lease_expired":
                    async with self.store.sessions.begin() as session:
                        task, now = await self.store.fence(session, lease)
                        task.lease_until = now
                    return
                if work.approval_id is not None:
                    await self.local_mutation(work)
                else:
                    await self.checkpoint(work, await self.run(work))
        except (LeaseLost, SimulatedInterruption):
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
            planning_history = [a for a in history if a.kind == "planning"]
            correction = max(
                (a for a in planning_history if a.validation_code in CORRECTIONS),
                key=lambda a: a.number,
                default=None,
            )
            if correction and kind == "planning":
                inputs["correction"] = correction.validation_code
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
                number,
                correction.validation_code if correction else None,
                frozenset(a.proposal_digest for a in planning_history if a.proposal_digest),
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
        digest = None
        model_started = model_latency = None
        redactor = self.inference.redactor(work.selection.api_key)
        try:
            async with asyncio.timeout(work.timeout):
                if work.step is None or work.step.kind == "inference":
                    async with self.inference.gateway.lease(work.selection) as client:
                        provider = await self.inference.gateway.prepare(client, work.timeout)
                        async with self.store.sessions.begin() as session:
                            task, now = await self.store.fence(session, work.lease)
                            attempt = await self.fenced_attempt(session, task, work)
                            attempt.model_started_at = now
                        model_started = perf_counter()
                        if work.step is None:
                            output, usage = await propose(
                                provider,
                                work.objective,
                                self.registry,
                                self.context(work.lease.owner_id),
                                work.correction,
                            )
                            model_latency = elapsed_ms(model_started)
                            encode(output, MAX_PLAN_BYTES)
                            digest = proposal_digest(output, redactor)
                            if digest in work.previous_proposals:
                                raise WorkflowError("repeated_invalid_plan")
                            output = checked_plan(
                                output,
                                work.objective,
                                self.registry,
                                self.context(work.lease.owner_id),
                                work.budget,
                                redactor,
                                planning_cost=work.planning_attempt,
                            ).model_dump(mode="json")
                        else:
                            output, usage = await infer(provider, work.inputs, redactor)
                            model_latency = elapsed_ms(model_started)
                elif work.step.kind == "tool":
                    output = await self.run_tool(work, self.context(work.lease.owner_id))
                else:
                    output = work.inputs
                output = redactor.data(output)
                encode(output)
        except (ProviderError, WorkflowError, TimeoutError) as exc:
            if model_latency is None and model_started is not None:
                model_latency = elapsed_ms(model_started)
            if work.step is None and isinstance(exc, ResponseError) and exc.candidate is not None:
                candidate = exc.candidate.strip()
                if len(candidate) <= MAX_PLAN_BYTES:
                    digest = proposal_digest(candidate, redactor)
            return self.failure(work, exc, started, usage, digest, model_latency)
        return Outcome(output, usage, latency=elapsed_ms(started), model_latency=model_latency)

    @staticmethod
    def failure(work, exc, started, usage, digest, model_latency):
        if isinstance(exc, ProviderError):
            code = exc.code if exc.code in PROVIDER_ERRORS else "provider_failure"
            return Outcome(
                usage=exc.usage,
                error=code,
                latency=elapsed_ms(started),
                validation_code=code if work.step is None and code in CORRECTIONS else None,
                model_latency=model_latency,
            )
        if isinstance(exc, WorkflowError):
            usage = exc.usage if isinstance(exc, ResponseError) else usage
            return Outcome(
                usage=usage,
                error="repeated_invalid_plan" if digest in work.previous_proposals else exc.code,
                latency=elapsed_ms(started),
                validation_code=exc.code if work.step is None else None,
                digest=digest,
                model_latency=model_latency,
            )
        return Outcome(
            usage=usage,
            error=work.timeout_code,
            latency=elapsed_ms(started),
            model_latency=model_latency,
        )

    async def run_tool(self, work: Work, context: ToolContext) -> dict:
        call = ToolCall(
            id=str(work.attempt_id),
            name=work.step.tool,
            arguments=encode(work.inputs, 16_384),
        )
        code = self.faults and self.faults.take(work.step.id, "tool_failure", "tool_timeout")
        if code:
            raise WorkflowError(code)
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
                        self.interrupt_checkpoint(work)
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

    def interrupt_checkpoint(self, work: Work):
        if self.faults and self.faults.take(
            work.step.id if work.step else "$plan", "checkpoint_interrupted"
        ):
            raise SimulatedInterruption

    async def checkpoint(self, work: Work, outcome: Outcome):
        async with self.store.sessions.begin() as session:
            task, now = await self.store.fence(session, work.lease)
            attempt = await self.fenced_attempt(session, task, work)
            self.interrupt_checkpoint(work)
            self.apply(session, task, attempt, work, outcome, now)

    @staticmethod
    async def fenced_attempt(session, task, work):
        attempt = await current_attempt(session, task)
        if attempt is None or attempt.id != work.attempt_id:
            raise LeaseLost
        return attempt

    def apply(self, session, task, attempt, work, outcome, now):
        price = self.inference.settings.price(task.provider, task.model)
        attempt.estimated_cost_usd = price.estimate(outcome.usage) if price else None
        attempt.model_latency_ms = outcome.model_latency
        attempt.validation_code = outcome.validation_code
        attempt.proposal_digest = outcome.digest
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
