"""Transaction boundaries, state transitions, and PostgreSQL lease fencing."""

from dataclasses import dataclass
from datetime import datetime, timedelta
from random import uniform
from uuid import UUID, uuid4

from sqlalchemy import func, select
from tmk_core.workflow import ACTIVE, CLAIMABLE, TERMINAL, TRANSITIONS, Budget, State

from tmk_api.tasks.models import Approval, Attempt, Event, Task
from tmk_api.tasks.planner import CORRECTIONS

TRANSIENT = frozenset(
    {
        "provider_timeout",
        "provider_rate_limit",
        "provider_unavailable",
        "tool_timeout",
        "step_timeout",
        "lease_expired",
        "worker_interrupted",
        "worker_failure",
    }
)
REAUTHORIZE = frozenset({"credential_missing", "provider_auth"})


class TaskConflict(Exception):
    pass


class TaskMissing(Exception):
    pass


class LeaseLost(Exception):
    pass


@dataclass(frozen=True)
class Lease:
    task_id: UUID
    owner_id: UUID
    worker: UUID
    token: UUID


async def db_now(session) -> datetime:
    return await session.scalar(select(func.clock_timestamp()))


def milliseconds(delta: timedelta) -> int:
    return max(0, round(delta.total_seconds() * 1000))


def event(session, task: Task, kind: str, **data):
    session.add(Event(task_id=task.id, owner_id=task.owner_id, kind=kind, data=data))


def replace_lease(task: Task, lease: Lease | None, now: datetime, seconds: float = 0):
    if task.claimed_at and lease is None:
        task.active_ms += milliseconds(min(now, task.lease_until) - task.claimed_at)
    task.lease_token = lease.token if lease else None
    task.lease_owner = lease.worker if lease else None
    task.lease_until = now + timedelta(seconds=seconds) if lease else None
    task.claimed_at = now if lease else None


def transition(session, task: Task, target: State, now: datetime, *, error=None, delay=0):
    previous = State(task.status)
    if target not in TRANSITIONS.get(previous, ()):
        raise TaskConflict("This operation is unavailable in the current state.")
    if previous in ACTIVE and target not in ACTIVE:
        replace_lease(task, None, now)
        task.requested_state = None
    task.status = target
    task.updated_at = now
    task.error_code = error
    task.available_at = now + timedelta(seconds=delay)
    if target in TERMINAL:
        task.completed_at = now
    event(session, task, "state_changed", previous=previous, status=target, error_code=error)


def waiting_state(task: Task) -> State:
    return State.QUEUED if task.plan is not None else State.PENDING


def finish_attempt(
    attempt: Attempt,
    now: datetime,
    status: str,
    *,
    error=None,
    latency=None,
    output=None,
    usage=None,
):
    attempt.finished_at = now
    attempt.status = status
    attempt.error_code = error
    attempt.latency_ms = latency
    attempt.output = output
    if usage is not None:
        attempt.input_tokens = usage.input_tokens
        attempt.output_tokens = usage.output_tokens


async def locked_task(session, owner: UUID, task_id: UUID) -> Task:
    task = await session.scalar(
        select(Task).where(Task.id == task_id, Task.owner_id == owner).with_for_update()
    )
    if task is None:
        raise TaskMissing
    return task


async def current_attempt(session, task: Task) -> Attempt | None:
    return await session.scalar(
        select(Attempt).where(
            Attempt.task_id == task.id,
            Attempt.owner_id == task.owner_id,
            Attempt.status == "running",
        )
    )


async def attempts_for(session, task: Task) -> list[Attempt]:
    return list(
        await session.scalars(
            select(Attempt)
            .where(Attempt.task_id == task.id, Attempt.owner_id == task.owner_id)
            .order_by(Attempt.created_at, Attempt.id)
        )
    )


async def revoke_approvals(session, task: Task, now: datetime):
    approvals = await session.scalars(
        select(Approval).where(
            Approval.task_id == task.id,
            Approval.owner_id == task.owner_id,
            Approval.status.in_(("pending", "approved")),
            Approval.consumed_at.is_(None),
        )
    )
    for approval in approvals:
        approval.status = "revoked"
        approval.decided_at = approval.decided_at or now
        event(session, task, "approval_revoked", approval_id=str(approval.id))


async def settle_stop(session, task: Task, now: datetime, target: State):
    attempt = await current_attempt(session, task)
    if attempt:
        finish_attempt(attempt, now, "interrupted", error=target)
        event(
            session,
            task,
            "attempt_interrupted",
            step_id=attempt.step_id,
            attempt=attempt.number,
            error_code=target,
        )
    if target == State.CANCELLED:
        await revoke_approvals(session, task, now)
    transition(session, task, target, now)


def retry_delay(policy: Budget, number: int) -> float:
    base = policy.retry_base_seconds * 2 ** (number - 1)
    return min(policy.retry_cap_seconds, base * (1 + uniform(0, policy.retry_jitter)))


def failed_attempt(
    session,
    task: Task,
    attempt: Attempt,
    now: datetime,
    code: str,
    *,
    latency=None,
    usage=None,
    interrupted=False,
):
    finish_attempt(
        attempt,
        now,
        "interrupted" if interrupted else "failed",
        error=code,
        latency=latency,
        usage=usage,
    )
    event(
        session,
        task,
        "attempt_interrupted" if interrupted else "attempt_failed",
        step_id=attempt.step_id,
        attempt=attempt.number,
        error_code=code,
    )
    if code in REAUTHORIZE or code == "ambiguous_effect":
        transition(session, task, State.BLOCKED, now, error=code)
        return
    policy = Budget.model_validate(task.policy)
    limit = policy.max_planning_attempts if attempt.kind == "planning" else policy.max_step_attempts
    correction = attempt.kind == "planning" and code in CORRECTIONS
    retry = code in TRANSIENT or correction
    within_budget = (
        task.active_ms + milliseconds(min(now, task.lease_until) - task.claimed_at)
        < policy.active_seconds * 1000
    )
    if retry and not within_budget:
        transition(session, task, State.FAILED, now, error="task_timeout")
    elif (
        retry
        and attempt.number < limit
        and (attempt.kind != "planning" or attempt.number < policy.max_model_requests)
    ):
        delay = retry_delay(policy, attempt.number)
        event(
            session,
            task,
            "retry_scheduled",
            step_id=attempt.step_id,
            attempt=attempt.number,
            delay_ms=round(delay * 1000),
            error_code=code,
        )
        if correction:
            event(
                session,
                task,
                "plan_correction_scheduled",
                step_id=attempt.step_id,
                attempt=attempt.number,
                error_code=code,
            )
        transition(session, task, waiting_state(task), now, delay=delay)
    else:
        task.retryable = code in TRANSIENT
        transition(session, task, State.FAILED, now, error=code)


class TaskStore:
    def __init__(self, sessions, lease_seconds: float):
        self.sessions = sessions
        self.lease_seconds = lease_seconds

    async def claim(self, worker: UUID) -> Lease | None:
        async with self.sessions.begin() as session:
            # Both the ready queue and expired leases participate in normal polling.
            # A second row lock never spans provider calls.
            expired = await session.scalar(
                select(Task)
                .where(Task.status.in_(ACTIVE), Task.lease_until <= func.statement_timestamp())
                .order_by(Task.lease_until, Task.id)
                .limit(1)
                .with_for_update(skip_locked=True)
            )
            if expired is not None:
                await self.recover(session, expired, await db_now(session), "lease_expired")
                return None
            task = await session.scalar(
                select(Task)
                .where(Task.status.in_(CLAIMABLE), Task.available_at <= func.statement_timestamp())
                .order_by(Task.available_at, Task.created_at, Task.id)
                .limit(1)
                .with_for_update(skip_locked=True)
            )
            if task is None:
                return None
            now = await db_now(session)
            lease = Lease(task.id, task.owner_id, worker, uuid4())
            queue_ms = milliseconds(now - task.available_at)
            if task.started_at is None:
                task.started_at = now
            status = State.PLANNING if task.status == State.PENDING else State.RUNNING
            replace_lease(task, lease, now, self.lease_seconds)
            transition(session, task, status, now)
            event(session, task, "claimed", queue_ms=queue_ms)
            return lease

    async def fence(self, session, lease: Lease, *, allow_control=False):
        task = await locked_task(session, lease.owner_id, lease.task_id)
        now = await db_now(session)
        if (
            task.lease_token != lease.token
            or task.lease_owner != lease.worker
            or task.lease_until <= now
            or (task.requested_state is not None and not allow_control)
        ):
            raise LeaseLost
        return task, now

    async def heartbeat(self, lease: Lease) -> bool:
        try:
            async with self.sessions.begin() as session:
                task, now = await self.fence(session, lease)
                task.lease_until = now + timedelta(seconds=self.lease_seconds)
        except LeaseLost:
            return False
        return True

    async def release(self, lease: Lease, reason: str):
        try:
            async with self.sessions.begin() as session:
                task, now = await self.fence(session, lease, allow_control=True)
                await self.recover(session, task, now, reason)
        except LeaseLost:
            return

    @staticmethod
    async def recover(session, task: Task, now: datetime, reason: str):
        attempt = await current_attempt(session, task)
        if not task.requested_state or reason != "worker_interrupted":
            event(
                session,
                task,
                "worker_recovered",
                reason=reason,
                step_id=attempt.step_id if attempt else None,
            )
        if task.requested_state:
            await settle_stop(session, task, now, State(task.requested_state))
        elif attempt is None:
            transition(session, task, waiting_state(task), now)
        else:
            effect = attempt.effect
            if effect == "local_mutation":
                # Only this capability has a database-local receipt in the attempt transaction.
                if not task.plan or not any(
                    step["id"] == attempt.step_id and step["tool"] == "create_note"
                    for step in task.plan["steps"]
                ):
                    reason = "ambiguous_effect"
            failed_attempt(session, task, attempt, now, reason, interrupted=True)
