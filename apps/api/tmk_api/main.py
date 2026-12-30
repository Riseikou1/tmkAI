import asyncio
from contextlib import asynccontextmanager, suppress
from dataclasses import replace
from datetime import datetime
from uuid import UUID

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator
from starlette.middleware.trustedhost import TrustedHostMiddleware
from tmk_core.gateway import DEFAULT_PROVIDERS, Gateway
from tmk_core.inference import ProviderError
from tmk_core.tools import workflow_registry
from tmk_core.workflow import WorkflowError

from tmk_api.config import Settings
from tmk_api.db import LOCAL_USER_ID, database, ready
from tmk_api.evaluation.routes import evaluation_routes
from tmk_api.inference_settings import InferenceSettings, PreferenceInput
from tmk_api.observability import trace_routes
from tmk_api.service import ConversationBusy, MissingConversation, Service
from tmk_api.tasks.credentials import TaskCredentials
from tmk_api.tasks.execution import Executor
from tmk_api.tasks.routes import error_status, routes
from tmk_api.tasks.service import TaskService
from tmk_api.tasks.store import TaskConflict, TaskMissing, TaskStore
from tmk_api.tasks.worker import Worker


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid")
    content: str = Field(min_length=1, max_length=12000)

    @field_validator("content")
    @classmethod
    def nonempty(cls, value):
        if not value.strip():
            raise ValueError("Message cannot be blank")
        return value.strip()


class View(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    created_at: datetime


class ConversationView(View):
    title: str
    updated_at: datetime


class MessageView(View):
    role: str
    content: str
    run_id: UUID


class ToolView(View):
    name: str
    sequence: int
    status: str
    arguments: str
    result: dict | None
    finished_at: datetime | None


class ModelRequestView(View):
    step: int
    status: str | None
    latency_ms: int | None
    input_tokens: int | None
    output_tokens: int | None
    error_code: str | None
    finished_at: datetime | None


class RunView(View):
    status: str
    provider: str
    model: str
    error_code: str | None
    error_message: str | None
    finished_at: datetime | None
    duration_ms: int | None
    inference_latency_ms: int | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    model_calls: int | None = None
    tool_calls: int = 0
    tools: list[ToolView] = Field(default_factory=list)
    requests: list[ModelRequestView] = Field(default_factory=list)


def total(values):
    return sum(values) if values and all(value is not None for value in values) else None


def run_view(run, tools, requests):
    tool_views = [ToolView.model_validate(tool) for tool in tools if tool.run_id == run.id]
    attempts = [ModelRequestView.model_validate(item) for item in requests if item.run_id == run.id]
    model_calls = (
        len(attempts)
        if run.duration_ms is not None or run.status in {"running", "completed"}
        else None
    )
    return RunView.model_validate(run).model_copy(
        update={
            "tools": tool_views,
            "requests": attempts,
            "model_calls": model_calls,
            "tool_calls": len(tool_views),
            "input_tokens": total([item.input_tokens for item in attempts]),
            "output_tokens": total([item.output_tokens for item in attempts]),
            "inference_latency_ms": total([item.latency_ms for item in attempts]),
        }
    )


class Detail(BaseModel):
    conversation: ConversationView
    messages: list[MessageView]
    runs: list[RunView]


def create_app(
    settings: Settings | None = None,
    provider=None,
    *,
    gateway: Gateway | None = None,
    evaluation=None,
):
    settings = settings or Settings()
    if gateway is None:
        definitions = DEFAULT_PROVIDERS
        if provider is not None:
            definitions = {
                **definitions,
                "mock": replace(definitions["mock"], factory=lambda selection: provider),
            }
        gateway = Gateway(definitions)
    inference = InferenceSettings(settings, gateway)
    engine, sessions = database(settings)
    service = Service(sessions, inference)
    task_store = TaskStore(sessions, settings.task_lease_seconds)
    registry = workflow_registry()
    if evaluation is not None:
        service.registry = evaluation.registry(service.registry)
        registry = evaluation.registry(registry)
        service.permissions = service.permissions & evaluation.permissions
    executor = Executor(
        task_store,
        TaskCredentials(inference),
        registry,
        service.read_notes,
        faults=evaluation.faults if evaluation is not None else None,
        permissions=evaluation.permissions if evaluation is not None else None,
    )
    worker = Worker(task_store, executor, settings.task_workers, settings.task_poll_seconds)
    task_service = TaskService(executor, LOCAL_USER_ID)
    origins = [origin.strip() for origin in settings.frontend_origins.split(",") if origin.strip()]

    @asynccontextmanager
    async def lifespan(app):
        try:
            try:
                if not await ready(engine):
                    raise RuntimeError("Database migration required")
                await service.initialize()
            except Exception:
                raise RuntimeError(
                    "Database initialization failed. Check migrations and configuration."
                ) from None
            async with worker.lifespan():
                yield
        finally:
            await engine.dispose()
            await gateway.close()

    app = FastAPI(title="tmkAI API", version="0.1.0", lifespan=lifespan)
    app.add_middleware(
        TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"]
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "Idempotency-Key"],
        expose_headers=["Location"],
    )

    @app.middleware("http")
    async def local_requests(request: Request, call_next):
        origin = request.headers.get("origin")
        if origin and origin not in origins:
            return JSONResponse({"detail": "Origin is not allowed."}, status_code=403)
        if request.method == "POST" and request.url.path.startswith("/api/"):
            if request.headers.get("content-type", "").split(";")[0] != "application/json":
                return JSONResponse({"detail": "JSON required."}, status_code=415)
        try:
            response = await call_next(request)
        except Exception:
            response = JSONResponse({"detail": "An application error occurred."}, status_code=500)
        response.headers["Cache-Control"] = "no-store"
        return response

    app.include_router(routes(task_service))
    app.include_router(trace_routes(sessions))
    app.include_router(evaluation_routes(sessions))

    @app.exception_handler(TaskMissing)
    @app.exception_handler(TaskConflict)
    @app.exception_handler(WorkflowError)
    async def task_error(request, exc):
        error = error_status(exc)
        return JSONResponse({"detail": error.detail}, status_code=error.status_code)

    @app.exception_handler(MissingConversation)
    async def missing(request, exc):
        return JSONResponse({"detail": "Conversation not found."}, status_code=404)

    @app.exception_handler(ConversationBusy)
    async def busy(request, exc):
        return JSONResponse(
            {"detail": "A run is already active in this conversation."}, status_code=409
        )

    @app.exception_handler(RequestValidationError)
    async def invalid(request, exc):
        return JSONResponse({"detail": "Invalid request."}, status_code=422)

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/ready")
    async def readiness():
        try:
            if await ready(engine):
                return {"status": "ready"}
        except Exception:
            pass
        raise HTTPException(503, "Database or migrations unavailable.")

    @app.exception_handler(ProviderError)
    async def invalid_configuration(request, exc):
        return JSONResponse({"detail": str(exc), "error_code": exc.code}, status_code=422)

    @app.get("/api/settings")
    async def inference_settings():
        return inference.view()

    @app.post("/api/settings")
    async def save_settings(body: PreferenceInput):
        return await inference.save(sessions, body)

    @app.post("/api/settings/check")
    async def check_settings(body: PreferenceInput):
        return await inference.check(body)

    @app.post("/api/settings/discover")
    async def discover_models(body: PreferenceInput):
        return await inference.check(body, discover=True)

    @app.get("/api/conversations", response_model=list[ConversationView])
    async def conversations():
        return await service.conversations()

    @app.post("/api/conversations", response_model=ConversationView, status_code=201)
    async def create():
        return await service.create()

    @app.get("/api/conversations/{conversation_id}", response_model=Detail)
    async def detail(conversation_id: UUID):
        conversation, messages, runs, tools, requests = await service.detail(conversation_id)
        views = [run_view(run, tools, requests) for run in runs]
        return Detail(
            conversation=ConversationView.model_validate(conversation),
            messages=[MessageView.model_validate(m) for m in messages],
            runs=views,
        )

    @app.post("/api/conversations/{conversation_id}/messages")
    async def send(conversation_id: UUID, body: Input, request: Request):
        async def wait_for_disconnect():
            while (await request.receive())["type"] != "http.disconnect":
                pass

        execution = asyncio.create_task(service.send(conversation_id, body.content))
        disconnect = asyncio.create_task(wait_for_disconnect())
        try:
            done, _ = await asyncio.wait(
                (execution, disconnect), return_when=asyncio.FIRST_COMPLETED
            )
            if execution in done:
                return {"run_id": execution.result()}
            return JSONResponse({"detail": "Request disconnected."}, status_code=499)
        finally:
            for task in (disconnect, execution):
                if not task.done():
                    task.cancel()
                    with suppress(asyncio.CancelledError):
                        await task

    return app


# Use an application factory so imports do not load environment credentials.
