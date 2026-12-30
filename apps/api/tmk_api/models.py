from datetime import datetime
from decimal import Decimal
from uuid import UUID, uuid4

from sqlalchemy import (
    JSON,
    CheckConstraint,
    DateTime,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class Record:
    id: Mapped[UUID] = mapped_column(primary_key=True, default=uuid4)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class User(Record, Base):
    __tablename__ = "users"
    display_name: Mapped[str] = mapped_column(String(100))


class Conversation(Record, Base):
    __tablename__ = "conversations"
    owner_id: Mapped[UUID] = mapped_column(ForeignKey("users.id"), index=True)
    title: Mapped[str] = mapped_column(String(100))
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    __table_args__ = (UniqueConstraint("id", "owner_id"),)


class AgentRun(Record, Base):
    __tablename__ = "agent_runs"
    owner_id: Mapped[UUID] = mapped_column(ForeignKey("users.id"), index=True)
    conversation_id: Mapped[UUID]
    provider: Mapped[str] = mapped_column(String(30))
    model: Mapped[str] = mapped_column(String(150))
    status: Mapped[str] = mapped_column(String(20))
    duration_ms: Mapped[int | None]
    error_code: Mapped[str | None] = mapped_column(String(50))
    error_message: Mapped[str | None] = mapped_column(Text)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    __table_args__ = (
        ForeignKeyConstraint(
            ["conversation_id", "owner_id"],
            ["conversations.id", "conversations.owner_id"],
            ondelete="CASCADE",
        ),
        UniqueConstraint("id", "owner_id"),
        UniqueConstraint("id", "conversation_id", "owner_id"),
        CheckConstraint("status IN ('running','completed','failed','interrupted')"),
        CheckConstraint("duration_ms >= 0", name="ck_agent_runs_duration_ms"),
        Index(
            "ix_one_active_run",
            "conversation_id",
            unique=True,
            postgresql_where=text("status = 'running'"),
        ),
    )


class Message(Record, Base):
    __tablename__ = "messages"
    owner_id: Mapped[UUID] = mapped_column(ForeignKey("users.id"), index=True)
    conversation_id: Mapped[UUID]
    run_id: Mapped[UUID]
    role: Mapped[str] = mapped_column(String(15))
    content: Mapped[str] = mapped_column(Text)
    __table_args__ = (
        ForeignKeyConstraint(
            ["conversation_id", "owner_id"],
            ["conversations.id", "conversations.owner_id"],
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["run_id", "conversation_id", "owner_id"],
            ["agent_runs.id", "agent_runs.conversation_id", "agent_runs.owner_id"],
            ondelete="CASCADE",
        ),
        CheckConstraint("role IN ('user','assistant')"),
        UniqueConstraint("run_id", "role"),
        Index("ix_messages_conversation_created", "conversation_id", "created_at"),
    )


class ToolExecution(Record, Base):
    __tablename__ = "tool_executions"
    owner_id: Mapped[UUID] = mapped_column(ForeignKey("users.id"), index=True)
    run_id: Mapped[UUID]
    sequence: Mapped[int] = mapped_column(Integer)
    model_step: Mapped[int | None]
    latency_ms: Mapped[int | None]
    call_id: Mapped[str] = mapped_column(Text)
    name: Mapped[str] = mapped_column(Text)
    arguments: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(20))
    result: Mapped[dict | None] = mapped_column(JSON)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    __table_args__ = (
        ForeignKeyConstraint(
            ["run_id", "owner_id"], ["agent_runs.id", "agent_runs.owner_id"], ondelete="CASCADE"
        ),
        UniqueConstraint("run_id", "sequence"),
        CheckConstraint("sequence > 0"),
        CheckConstraint("status IN ('running','completed','rejected','failed','interrupted')"),
    )


class ModelUsage(Record, Base):
    __tablename__ = "model_usage"
    owner_id: Mapped[UUID] = mapped_column(ForeignKey("users.id"), index=True)
    run_id: Mapped[UUID]
    step: Mapped[int]
    estimated_cost_usd: Mapped[Decimal | None]
    input_tokens: Mapped[int | None]
    output_tokens: Mapped[int | None]
    latency_ms: Mapped[int | None]
    status: Mapped[str | None] = mapped_column(String(20))
    error_code: Mapped[str | None] = mapped_column(String(50))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    __table_args__ = (
        ForeignKeyConstraint(
            ["run_id", "owner_id"], ["agent_runs.id", "agent_runs.owner_id"], ondelete="CASCADE"
        ),
        UniqueConstraint("run_id", "step"),
        CheckConstraint("step > 0"),
        CheckConstraint("input_tokens >= 0 AND output_tokens >= 0"),
        CheckConstraint("latency_ms >= 0", name="ck_model_usage_latency_ms"),
        CheckConstraint(
            "status IN ('running','completed','failed','interrupted')",
            name="ck_model_usage_status",
        ),
    )


class AppSetting(Record, Base):
    __tablename__ = "app_settings"
    owner_id: Mapped[UUID] = mapped_column(ForeignKey("users.id"), index=True)
    key: Mapped[str] = mapped_column(String(100))
    value: Mapped[dict] = mapped_column(JSON)
    __table_args__ = (UniqueConstraint("owner_id", "key"),)


class Note(Record, Base):
    __tablename__ = "notes"
    owner_id: Mapped[UUID] = mapped_column(ForeignKey("users.id"), index=True)
    title: Mapped[str] = mapped_column(String(200))
    body: Mapped[str] = mapped_column(Text)


class EvaluationReport(Record, Base):
    __tablename__ = "evaluation_reports"
    owner_id: Mapped[UUID] = mapped_column(ForeignKey("users.id"), index=True)
    report: Mapped[dict] = mapped_column(JSON)
