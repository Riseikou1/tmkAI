"""PostgreSQL records for durable tasks and their append-only execution history."""

from datetime import datetime
from decimal import Decimal
from uuid import UUID

from sqlalchemy import (
    JSON,
    BigInteger,
    CheckConstraint,
    DateTime,
    ForeignKey,
    ForeignKeyConstraint,
    Identity,
    Index,
    String,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column
from tmk_core.workflow import State

from tmk_api.models import Base, Record


class Task(Record, Base):
    __tablename__ = "tasks"
    owner_id: Mapped[UUID] = mapped_column(ForeignKey("users.id"))
    conversation_id: Mapped[UUID | None]
    retry_of: Mapped[UUID | None]
    client_key: Mapped[str | None] = mapped_column(String(128))
    submission: Mapped[dict] = mapped_column(JSON)
    title: Mapped[str] = mapped_column(String(200))
    objective: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(24))
    provider: Mapped[str] = mapped_column(String(30))
    model: Mapped[str] = mapped_column(String(150))
    endpoint: Mapped[str] = mapped_column(String(250))
    credential_source: Mapped[str] = mapped_column(String(16))
    credential_binding: Mapped[UUID | None]
    policy: Mapped[dict] = mapped_column(JSON)
    plan: Mapped[dict | None] = mapped_column(JSON(none_as_null=True))
    plan_version: Mapped[int]
    completed_steps: Mapped[int]
    active_ms: Mapped[int] = mapped_column(BigInteger)
    result: Mapped[dict | None] = mapped_column(JSON(none_as_null=True))
    error_code: Mapped[str | None] = mapped_column(String(50))
    retryable: Mapped[bool]
    available_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    lease_owner: Mapped[UUID | None]
    lease_token: Mapped[UUID | None]
    lease_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    claimed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    requested_state: Mapped[str | None] = mapped_column(String(24))
    __table_args__ = (
        ForeignKeyConstraint(
            ["conversation_id", "owner_id"], ["conversations.id", "conversations.owner_id"]
        ),
        ForeignKeyConstraint(["retry_of", "owner_id"], ["tasks.id", "tasks.owner_id"]),
        UniqueConstraint("id", "owner_id"),
        UniqueConstraint("owner_id", "client_key"),
        UniqueConstraint("retry_of"),
        CheckConstraint(
            "status IN (" + ",".join(f"'{state}'" for state in State) + ")",
            name="ck_tasks_status",
        ),
        CheckConstraint(
            "(status IN ('completed','failed','cancelled')) = (completed_at IS NOT NULL)",
            name="ck_tasks_terminal",
        ),
        CheckConstraint(
            "(status IN ('planning','running')) = (lease_token IS NOT NULL) AND "
            "(lease_until IS NULL) = (lease_token IS NULL) AND "
            "(lease_owner IS NULL) = (lease_token IS NULL) AND "
            "(claimed_at IS NULL) = (lease_token IS NULL)",
            name="ck_tasks_lease",
        ),
        CheckConstraint(
            "requested_state IS NULL OR "
            "(status IN ('planning','running') AND requested_state IN ('paused','cancelled'))",
            name="ck_tasks_control",
        ),
        CheckConstraint(
            "plan_version IN (0,1) AND (plan IS NULL) = (plan_version = 0) "
            "AND completed_steps >= 0 AND active_ms >= 0",
            name="ck_tasks_progress",
        ),
        CheckConstraint(
            "credential_source IN ('none','environment','session') AND "
            "(credential_source = 'session' OR credential_binding IS NULL)",
            name="ck_tasks_credential_source",
        ),
        Index("ix_tasks_owner_created", "owner_id", "created_at"),
        Index(
            "ix_tasks_claim",
            "available_at",
            "created_at",
            postgresql_where=text("status IN ('pending','queued')"),
        ),
        Index(
            "ix_tasks_expired_lease",
            "lease_until",
            postgresql_where=text("status IN ('planning','running')"),
        ),
    )


class Attempt(Record, Base):
    __tablename__ = "task_attempts"
    task_id: Mapped[UUID]
    owner_id: Mapped[UUID]
    step_id: Mapped[str] = mapped_column(String(40))
    kind: Mapped[str] = mapped_column(String(16))
    effect: Mapped[str] = mapped_column(String(20))
    plan_version: Mapped[int]
    number: Mapped[int]
    status: Mapped[str] = mapped_column(String(16))
    inputs: Mapped[dict] = mapped_column(JSON)
    dependencies: Mapped[list] = mapped_column(JSON)
    output: Mapped[dict | None] = mapped_column(JSON(none_as_null=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    latency_ms: Mapped[int | None]
    input_tokens: Mapped[int | None]
    output_tokens: Mapped[int | None]
    error_code: Mapped[str | None] = mapped_column(String(50))
    model_started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    model_latency_ms: Mapped[int | None]
    estimated_cost_usd: Mapped[Decimal | None]
    validation_code: Mapped[str | None] = mapped_column(String(50))
    proposal_digest: Mapped[str | None] = mapped_column(String(64))
    inherited: Mapped[bool]
    __table_args__ = (
        ForeignKeyConstraint(
            ["task_id", "owner_id"], ["tasks.id", "tasks.owner_id"], ondelete="CASCADE"
        ),
        UniqueConstraint("task_id", "plan_version", "step_id", "number"),
        CheckConstraint(
            "number > 0 AND plan_version = 1 AND latency_ms >= 0",
            name="ck_task_attempt_number",
        ),
        CheckConstraint(
            "kind IN ('planning','tool','inference','transform','assemble') "
            "AND effect IN ('pure','inference','read_only','local_mutation')",
            name="ck_task_attempt_kind",
        ),
        CheckConstraint(
            "status IN ('running','completed','failed','interrupted') "
            "AND (status = 'running') = (finished_at IS NULL)",
            name="ck_task_attempt_status",
        ),
        Index(
            "ix_task_attempt_success",
            "task_id",
            "plan_version",
            "step_id",
            unique=True,
            postgresql_where=text("status = 'completed'"),
        ),
        Index(
            "ix_task_attempt_active",
            "task_id",
            unique=True,
            postgresql_where=text("status = 'running'"),
        ),
    )


class Approval(Record, Base):
    __tablename__ = "task_approvals"
    task_id: Mapped[UUID]
    owner_id: Mapped[UUID]
    step_id: Mapped[str] = mapped_column(String(40))
    plan_version: Mapped[int]
    tool: Mapped[str] = mapped_column(String(64))
    arguments: Mapped[dict] = mapped_column(JSON)
    expected_effect: Mapped[str] = mapped_column(Text)
    reason: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(16))
    decided_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    consumed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    __table_args__ = (
        ForeignKeyConstraint(
            ["task_id", "owner_id"], ["tasks.id", "tasks.owner_id"], ondelete="CASCADE"
        ),
        CheckConstraint(
            "status IN ('pending','approved','rejected','revoked') "
            "AND (status = 'pending') = (decided_at IS NULL) "
            "AND (consumed_at IS NULL OR status = 'approved') AND plan_version = 1",
            name="ck_task_approval_status",
        ),
        Index(
            "ix_task_approval_current",
            "task_id",
            "plan_version",
            "step_id",
            unique=True,
            postgresql_where=text("status IN ('pending','approved')"),
        ),
        Index("ix_task_approval_owner_status", "owner_id", "status", "created_at"),
    )


class Event(Base):
    __tablename__ = "task_events"
    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    task_id: Mapped[UUID]
    owner_id: Mapped[UUID]
    kind: Mapped[str] = mapped_column(String(40))
    data: Mapped[dict] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    __table_args__ = (
        ForeignKeyConstraint(
            ["task_id", "owner_id"], ["tasks.id", "tasks.owner_id"], ondelete="CASCADE"
        ),
        Index("ix_task_events_history", "task_id", "id"),
    )
