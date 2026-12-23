from contextlib import asynccontextmanager
from datetime import datetime
from uuid import UUID

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator
from starlette.middleware.trustedhost import TrustedHostMiddleware
from tmk_core.providers import MockProvider, OpenAIProvider
from tmk_core.runtime import Agent
from tmk_core.tools import default_registry

from tmk_api.config import Settings
from tmk_api.db import database, ready
from tmk_api.service import ConversationBusy, MissingConversation, Service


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


class RunView(View):
    status: str
    provider: str
    model: str
    error_code: str | None
    error_message: str | None
    finished_at: datetime | None
    tools: list[ToolView] = Field(default_factory=list)


class Detail(BaseModel):
    conversation: ConversationView
    messages: list[MessageView]
    runs: list[RunView]


def create_app(settings: Settings | None = None, provider=None):
    settings = settings or Settings()
    provider = provider or (
        MockProvider()
        if settings.provider == "mock"
        else OpenAIProvider(
            settings.model, settings.openai_api_key.get_secret_value(), settings.provider_timeout
        )
    )
    engine, sessions = database(settings)
    service = Service(
        sessions, Agent(provider, default_registry(), settings.limits, settings.redactor)
    )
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
            yield
        finally:
            await engine.dispose()
            if isinstance(provider, OpenAIProvider):
                await provider.close()

    app = FastAPI(title="tmkAI API", version="0.1.0", lifespan=lifespan)
    app.add_middleware(
        TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"]
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    @app.middleware("http")
    async def local_requests(request: Request, call_next):
        origin = request.headers.get("origin")
        if origin and origin not in origins:
            return JSONResponse({"detail": "Origin is not allowed."}, status_code=403)
        try:
            response = await call_next(request)
        except Exception:
            response = JSONResponse({"detail": "An application error occurred."}, status_code=500)
        response.headers["Cache-Control"] = "no-store"
        return response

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

    @app.get("/api/settings")
    async def inference_settings():
        return {
            "provider": provider.name,
            "model": provider.model,
            "capabilities": provider.capabilities.model_dump(),
            "limits": {
                "steps": settings.max_steps,
                "tool_calls": settings.max_tool_calls,
                "deadline": settings.execution_deadline,
            },
        }

    @app.get("/api/conversations", response_model=list[ConversationView])
    async def conversations():
        return await service.conversations()

    @app.post("/api/conversations", response_model=ConversationView, status_code=201)
    async def create(request: Request):
        if request.headers.get("content-type", "").split(";")[0] != "application/json":
            raise HTTPException(415, "JSON required.")
        return await service.create()

    @app.get("/api/conversations/{conversation_id}", response_model=Detail)
    async def detail(conversation_id: UUID):
        conversation, messages, runs, tools = await service.detail(conversation_id)
        views = [
            RunView.model_validate(run).model_copy(
                update={
                    "tools": [
                        ToolView.model_validate(tool) for tool in tools if tool.run_id == run.id
                    ]
                }
            )
            for run in runs
        ]
        return Detail(
            conversation=ConversationView.model_validate(conversation),
            messages=[MessageView.model_validate(m) for m in messages],
            runs=views,
        )

    @app.post("/api/conversations/{conversation_id}/messages")
    async def send(conversation_id: UUID, body: Input, request: Request):
        if request.headers.get("content-type", "").split(";")[0] != "application/json":
            raise HTTPException(415, "JSON required.")
        run_id = await service.send(conversation_id, body.content)
        return {"run_id": run_id}

    return app


# Use an application factory so imports do not load environment credentials.
