"""Owner-scoped durable task application operations."""

from uuid import UUID, uuid4

from sqlalchemy import or_, select
from sqlalchemy.dialects.postgresql import insert
from tmk_core.workflow import ACTIVE, TERMINAL, State

from tmk_api.models import Conversation
from tmk_api.tasks.models import Approval, Attempt, Event, Task
from tmk_api.tasks.planner import checked_plan
from tmk_api.tasks.store import (
    REAUTHORIZE,
    TaskConflict,
    TaskMissing,
    attempts_for,
    db_now,
    event,
    locked_task,
    milliseconds,
    revoke_approvals,
    transition,
    waiting_state,
)


class TaskService:
    def __init__(self, executor, owner: UUID):
        self.executor = executor
        self.sessions = executor.store.sessions
        self.credentials = executor.credentials
        self.owner = owner

    def fresh(self, now, **fields):
        return (
            dict(
                id=uuid4(),
                owner_id=self.owner,
                completed_steps=0,
                active_ms=0,
                retryable=False,
                created_at=now,
                updated_at=now,
                available_at=now,
            )
            | fields
        )

    async def submit(self, objective, title, conversation_id, policy, raw_plan, key):
        redactor = self.credentials.inference.redactor()
        objective = redactor.text(objective.strip())
        title = redactor.text(title.strip()) if title else objective[:76]
        if not objective or not title or (key and key != redactor.text(key)):
            raise TaskConflict("Enter a task objective, title and valid idempotency key.")
        if len(objective) > 12000 or len(title) > 200:
            raise TaskConflict("Task text is too long after redaction.")
        request = {
            "objective": objective,
            "title": title,
            "policy": policy.model_dump(),
            "conversation_id": str(conversation_id) if conversation_id else None,
        }
        plan = None
        if raw_plan is not None:
            plan = checked_plan(
                raw_plan,
                objective,
                self.executor.registry,
                self.executor.context(self.owner),
                policy,
                redactor,
            ).model_dump(mode="json")
        request["plan"] = plan
        async with self.sessions.begin() as session:
            if conversation_id is not None:
                found = await session.scalar(
                    select(Conversation.id).where(
                        Conversation.id == conversation_id, Conversation.owner_id == self.owner
                    )
                )
                if found is None:
                    raise TaskMissing
            now = await db_now(session)
            fields = self.fresh(
                now,
                title=title,
                objective=objective,
                policy=request["policy"],
                plan=plan,
                plan_version=int(plan is not None),
                status=State.QUEUED if plan else State.PENDING,
                conversation_id=conversation_id,
                client_key=key,
                submission=request,
                **self.credentials.snapshot(),
            )
            statement = insert(Task).values(**fields).returning(Task)
            if key:
                statement = statement.on_conflict_do_nothing(
                    index_elements=[Task.owner_id, Task.client_key]
                )
            task = await session.scalar(statement)
            if task is None:
                task = await session.scalar(
                    select(Task).where(
                        Task.owner_id == self.owner,
                        Task.client_key == key,
                    )
                )
                if task.submission != request:
                    raise TaskConflict("This idempotency key belongs to a different submission.")
                return task
            event(session, task, "submitted", status=task.status)
            if plan:
                event(
                    session, task, "plan_validated", plan_version=1, total_steps=len(plan["steps"])
                )
            return task

    async def list(self, state, query, limit, offset):
        statement = select(Task).where(Task.owner_id == self.owner)
        if state:
            statement = statement.where(Task.status == state)
        if query:
            statement = statement.where(
                or_(
                    Task.title.icontains(query, autoescape=True),
                    Task.objective.icontains(query, autoescape=True),
                )
            )
        async with self.sessions() as session:
            return list(
                await session.scalars(
                    statement.order_by(Task.created_at.desc(), Task.id.desc())
                    .limit(limit)
                    .offset(offset)
                )
            )

    async def _get(self, session, task_id):
        task = await session.scalar(
            select(Task).where(
                Task.owner_id == self.owner,
                Task.id == task_id,
            )
        )
        if task is None:
            raise TaskMissing
        return task

    async def detail(self, task_id):
        async with self.sessions() as session:
            await session.connection(execution_options={"isolation_level": "REPEATABLE READ"})
            task = await self._get(session, task_id)
            return task, await attempts_for(session, task)

    async def plan(self, task_id):
        async with self.sessions() as session:
            task = await self._get(session, task_id)
            return task.plan_version, task.plan

    async def events(self, task_id, after, limit):
        async with self.sessions() as session:
            await self._get(session, task_id)
            return list(
                await session.scalars(
                    select(Event)
                    .where(
                        Event.task_id == task_id,
                        Event.owner_id == self.owner,
                        Event.id > after,
                    )
                    .order_by(Event.id)
                    .limit(limit)
                )
            )

    async def approvals(self, status, limit, offset):
        statement = select(Approval).where(Approval.owner_id == self.owner)
        if status:
            statement = statement.where(Approval.status == status)
        async with self.sessions() as session:
            return list(
                await session.scalars(
                    statement.order_by(
                        Approval.created_at.desc(),
                        Approval.id.desc(),
                    )
                    .limit(limit)
                    .offset(offset)
                )
            )

    async def decide(self, task_id, approval_id, decision):
        async with self.sessions.begin() as session:
            task = await locked_task(session, self.owner, task_id)
            approval = await session.scalar(
                select(Approval).where(
                    Approval.id == approval_id,
                    Approval.task_id == task.id,
                    Approval.owner_id == self.owner,
                )
            )
            if approval is None:
                raise TaskMissing
            if approval.status == decision:
                return approval
            if (
                task.status != State.AWAITING
                or approval.status != "pending"
                or approval.plan_version != task.plan_version
            ):
                raise TaskConflict("This approval is no longer pending for the active plan.")
            now = await db_now(session)
            approval.status = decision
            approval.decided_at = now
            event(
                session,
                task,
                "approval_decided",
                approval_id=str(approval.id),
                decision=decision,
                wait_ms=milliseconds(now - approval.created_at),
            )
            if decision == "approved":
                transition(session, task, State.QUEUED, now)
            else:
                # Rejection ends the task before the action. The decision remains visible.
                await revoke_approvals(session, task, now)
                transition(session, task, State.CANCELLED, now, error="approval_rejected")
            return approval

    async def control(self, task_id, action):
        async with self.sessions.begin() as session:
            task = await locked_task(session, self.owner, task_id)
            now = await db_now(session)
            if task.status in TERMINAL:
                raise TaskConflict("This task has already ended.")
            if action == "resume":
                return await self._resume(session, task, now)
            target = State.PAUSED if action == "pause" else State.CANCELLED
            if task.status == target or task.requested_state == target:
                return task
            if task.status in ACTIVE:
                if task.requested_state == State.CANCELLED:
                    raise TaskConflict("Cancellation is already pending.")
                task.requested_state = target
                task.updated_at = now
                event(session, task, "stop_requested", status=target)
            else:
                if target == State.CANCELLED:
                    await revoke_approvals(session, task, now)
                transition(session, task, target, now)
            return task

    async def _resume(self, session, task, now):
        if task.status == State.BLOCKED and task.error_code in REAUTHORIZE:
            if not self.credentials.bind_current(task):
                raise TaskConflict("Restore the required provider credential before resuming.")
            event(session, task, "credential_reauthorized", provider=task.provider)
            transition(session, task, waiting_state(task), now)
        elif task.status == State.PAUSED:
            pending = await session.scalar(
                select(Approval.id)
                .where(
                    Approval.task_id == task.id,
                    Approval.owner_id == self.owner,
                    Approval.status == "pending",
                )
                .limit(1)
            )
            transition(session, task, State.AWAITING if pending else waiting_state(task), now)
        else:
            raise TaskConflict("This task cannot be resumed.")
        return task

    async def retry(self, task_id):
        async with self.sessions.begin() as session:
            previous = await locked_task(session, self.owner, task_id)
            if previous.status != State.FAILED or not previous.retryable:
                raise TaskConflict("This failure is not eligible for retry.")
            existing = await session.scalar(
                select(Task).where(
                    Task.retry_of == previous.id,
                    Task.owner_id == self.owner,
                )
            )
            if existing:
                return existing
            now = await db_now(session)
            task = Task(
                **self.fresh(
                    now,
                    retry_of=previous.id,
                    conversation_id=previous.conversation_id,
                    submission=previous.submission,
                    title=previous.title,
                    objective=previous.objective,
                    provider=previous.provider,
                    model=previous.model,
                    endpoint=previous.endpoint,
                    credential_source=previous.credential_source,
                    credential_binding=previous.credential_binding,
                    policy=previous.policy,
                    plan=previous.plan,
                    plan_version=previous.plan_version,
                    completed_steps=previous.completed_steps,
                    status=waiting_state(previous),
                )
            )
            session.add(task)
            await session.flush()
            for attempt in await attempts_for(session, previous):
                if attempt.status == "completed" and attempt.kind != "planning":
                    session.add(
                        Attempt(
                            task_id=task.id,
                            owner_id=task.owner_id,
                            step_id=attempt.step_id,
                            kind=attempt.kind,
                            effect=attempt.effect,
                            plan_version=attempt.plan_version,
                            number=1,
                            status=attempt.status,
                            inputs=attempt.inputs,
                            dependencies=attempt.dependencies,
                            output=attempt.output,
                            created_at=attempt.created_at,
                            finished_at=attempt.finished_at,
                            latency_ms=attempt.latency_ms,
                            input_tokens=attempt.input_tokens,
                            output_tokens=attempt.output_tokens,
                            inherited=True,
                        )
                    )
            event(
                session,
                task,
                "retried",
                previous_task_id=str(previous.id),
                inherited_steps=task.completed_steps,
            )
            return task
