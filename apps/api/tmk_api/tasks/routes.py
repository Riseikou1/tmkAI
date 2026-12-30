"""HTTP transport for the durable task application service."""

from datetime import datetime
from typing import Annotated, Literal
from uuid import UUID

from fastapi import APIRouter, Header, HTTPException, Query, Response
from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from tmk_core.workflow import Budget, State, WorkflowError

from tmk_api.tasks.service import TaskService
from tmk_api.tasks.store import TaskConflict, TaskMissing


class Submission(BaseModel):
    model_config = ConfigDict(extra="forbid")
    objective: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=12000)
    ]
    title: (
        Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]
        | None
    ) = None
    conversation_id: UUID | None = None
    policy: Budget = Field(default_factory=Budget)
    plan: dict | None = None


class Choice(BaseModel):
    model_config = ConfigDict(extra="forbid")
    decision: Literal["approved", "rejected"]


class View(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class TaskView(View):
    id: UUID
    conversation_id: UUID | None
    retry_of: UUID | None
    title: str
    objective: str
    status: State
    requested_state: State | None
    provider: str
    model: str
    endpoint: str
    credential_source: str
    policy: Budget
    plan_version: int
    completed_steps: int
    total_steps: int | None = None
    active_ms: int
    result: dict | None
    error_code: str | None
    retryable: bool
    created_at: datetime
    updated_at: datetime
    started_at: datetime | None
    completed_at: datetime | None


class AttemptView(View):
    id: UUID
    step_id: str
    kind: str
    plan_version: int
    number: int
    status: str
    inputs: dict
    dependencies: list[str]
    output: dict | None
    created_at: datetime
    finished_at: datetime | None
    latency_ms: int | None
    input_tokens: int | None
    output_tokens: int | None
    error_code: str | None
    validation_code: str | None
    inherited: bool


class Detail(BaseModel):
    task: TaskView
    attempts: list[AttemptView]
    plan: dict | None


class ApprovalView(View):
    id: UUID
    task_id: UUID
    step_id: str
    plan_version: int
    tool: str
    arguments: dict
    expected_effect: str
    reason: str
    status: str
    created_at: datetime
    decided_at: datetime | None
    consumed_at: datetime | None


class EventView(View):
    id: int
    kind: str
    data: dict
    created_at: datetime


def view(task):
    return TaskView.model_validate(task).model_copy(
        update={
            "total_steps": len(task.plan["steps"]) if task.plan else None,
        }
    )


def routes(service: TaskService) -> APIRouter:
    router = APIRouter(prefix="/api", tags=["Durable tasks"])

    @router.post("/tasks", status_code=202, response_model=TaskView)
    async def submit(
        body: Submission,
        response: Response,
        idempotency_key: Annotated[str | None, Header(pattern=r"^[A-Za-z0-9._:-]{1,128}$")] = None,
    ):
        task = await service.submit(
            body.objective,
            body.title,
            body.conversation_id,
            body.policy,
            body.plan,
            idempotency_key,
        )
        response.headers["Location"] = f"/api/tasks/{task.id}"
        return view(task)

    @router.get("/tasks", response_model=list[TaskView])
    async def tasks(
        status: State | None = None,
        q: Annotated[str | None, Query(max_length=200)] = None,
        limit: Annotated[int, Query(ge=1, le=100)] = 50,
        offset: Annotated[int, Query(ge=0)] = 0,
    ):
        return [view(task) for task in await service.list(status, q, limit, offset)]

    @router.get("/tasks/{task_id}", response_model=Detail)
    async def detail(task_id: UUID):
        task, attempts = await service.detail(task_id)
        return Detail(
            task=view(task),
            attempts=[AttemptView.model_validate(a) for a in attempts],
            plan=task.plan,
        )

    @router.get("/tasks/{task_id}/plan")
    async def plan(task_id: UUID):
        version, plan = await service.plan(task_id)
        return {"version": version, "plan": plan}

    @router.get("/tasks/{task_id}/events", response_model=list[EventView])
    async def events(
        task_id: UUID,
        after: Annotated[int, Query(ge=0)] = 0,
        limit: Annotated[int, Query(ge=1, le=200)] = 100,
    ):
        return await service.events(task_id, after, limit)

    @router.post("/tasks/{task_id}/retry", status_code=202, response_model=TaskView)
    async def retry(task_id: UUID, response: Response):
        task = await service.retry(task_id)
        response.headers["Location"] = f"/api/tasks/{task.id}"
        return view(task)

    @router.post("/tasks/{task_id}/{action}", response_model=TaskView)
    async def control(task_id: UUID, action: Literal["pause", "resume", "cancel"]):
        return view(await service.control(task_id, action))

    @router.get("/approvals", response_model=list[ApprovalView])
    async def approvals(
        status: Literal["pending", "approved", "rejected", "revoked"] | None = None,
        limit: Annotated[int, Query(ge=1, le=100)] = 50,
        offset: Annotated[int, Query(ge=0)] = 0,
    ):
        return await service.approvals(status, limit, offset)

    @router.post("/tasks/{task_id}/approvals/{approval_id}", response_model=ApprovalView)
    async def decide(task_id: UUID, approval_id: UUID, body: Choice):
        return await service.decide(task_id, approval_id, body.decision)

    return router


def error_status(exc):
    if isinstance(exc, TaskMissing):
        return HTTPException(404, "Task, conversation or approval not found.")
    if isinstance(exc, TaskConflict):
        return HTTPException(409, str(exc))
    if isinstance(exc, WorkflowError):
        return HTTPException(422, {"error_code": exc.code})
    raise exc
