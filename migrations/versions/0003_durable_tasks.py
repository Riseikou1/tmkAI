"""durable_tasks

Revision ID: 0003
Revises: 0002
"""

import sqlalchemy as sa
from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "tasks",
        sa.Column("owner_id", sa.Uuid(), nullable=False),
        sa.Column("conversation_id", sa.Uuid(), nullable=True),
        sa.Column("retry_of", sa.Uuid(), nullable=True),
        sa.Column("client_key", sa.String(length=128), nullable=True),
        sa.Column("submission", sa.JSON(), nullable=False),
        sa.Column("title", sa.String(length=200), nullable=False),
        sa.Column("objective", sa.Text(), nullable=False),
        sa.Column("status", sa.String(length=24), nullable=False),
        sa.Column("provider", sa.String(length=30), nullable=False),
        sa.Column("model", sa.String(length=150), nullable=False),
        sa.Column("endpoint", sa.String(length=250), nullable=False),
        sa.Column("credential_source", sa.String(length=16), nullable=False),
        sa.Column("credential_binding", sa.Uuid(), nullable=True),
        sa.Column("policy", sa.JSON(), nullable=False),
        sa.Column("plan", sa.JSON(none_as_null=True), nullable=True),
        sa.Column("plan_version", sa.Integer(), nullable=False),
        sa.Column("completed_steps", sa.Integer(), nullable=False),
        sa.Column("active_ms", sa.BigInteger(), nullable=False),
        sa.Column("result", sa.JSON(none_as_null=True), nullable=True),
        sa.Column("error_code", sa.String(length=50), nullable=True),
        sa.Column("retryable", sa.Boolean(), nullable=False),
        sa.Column("available_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("lease_owner", sa.Uuid(), nullable=True),
        sa.Column("lease_token", sa.Uuid(), nullable=True),
        sa.Column("lease_until", sa.DateTime(timezone=True), nullable=True),
        sa.Column("claimed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("requested_state", sa.String(length=24), nullable=True),
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "(status IN ('completed','failed','cancelled')) = (completed_at IS NOT NULL)",
            name="ck_tasks_terminal",
        ),
        sa.CheckConstraint(
            "(status IN ('planning','running')) = (lease_token IS NOT NULL) AND (lease_until IS "
            "NULL) = (lease_token IS NULL) AND (lease_owner IS NULL) = (lease_token IS NULL) AND "
            "(claimed_at IS NULL) = (lease_token IS NULL)",
            name="ck_tasks_lease",
        ),
        sa.CheckConstraint(
            "credential_source IN ('none','environment','session') AND (credential_source = "
            "'session' OR credential_binding IS NULL)",
            name="ck_tasks_credential_source",
        ),
        sa.CheckConstraint(
            "requested_state IS NULL OR (status IN ('planning','running') AND requested_state IN "
            "('paused','cancelled'))",
            name="ck_tasks_control",
        ),
        sa.CheckConstraint(
            "status IN "
            "('pending','planning','queued','running','awaiting_approval','paused','blocked','completed','failed','cancelled')",
            name="ck_tasks_status",
        ),
        sa.CheckConstraint(
            "plan_version IN (0,1) AND (plan IS NULL) = (plan_version = 0) AND completed_steps "
            ">= 0 AND active_ms >= 0",
            name="ck_tasks_progress",
        ),
        sa.ForeignKeyConstraint(
            ["conversation_id", "owner_id"],
            ["conversations.id", "conversations.owner_id"],
        ),
        sa.ForeignKeyConstraint(
            ["owner_id"],
            ["users.id"],
        ),
        sa.ForeignKeyConstraint(
            ["retry_of", "owner_id"],
            ["tasks.id", "tasks.owner_id"],
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("id", "owner_id"),
        sa.UniqueConstraint("owner_id", "client_key"),
        sa.UniqueConstraint("retry_of"),
    )
    op.create_index(
        "ix_tasks_claim",
        "tasks",
        ["available_at", "created_at"],
        unique=False,
        postgresql_where=sa.text("status IN ('pending','queued')"),
    )
    op.create_index(
        "ix_tasks_expired_lease",
        "tasks",
        ["lease_until"],
        unique=False,
        postgresql_where=sa.text("status IN ('planning','running')"),
    )
    op.create_index("ix_tasks_owner_created", "tasks", ["owner_id", "created_at"], unique=False)
    op.create_table(
        "task_approvals",
        sa.Column("task_id", sa.Uuid(), nullable=False),
        sa.Column("owner_id", sa.Uuid(), nullable=False),
        sa.Column("step_id", sa.String(length=40), nullable=False),
        sa.Column("plan_version", sa.Integer(), nullable=False),
        sa.Column("tool", sa.String(length=64), nullable=False),
        sa.Column("arguments", sa.JSON(), nullable=False),
        sa.Column("expected_effect", sa.Text(), nullable=False),
        sa.Column("reason", sa.Text(), nullable=False),
        sa.Column("status", sa.String(length=16), nullable=False),
        sa.Column("decided_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("consumed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "status IN ('pending','approved','rejected','revoked') AND (status = 'pending') = "
            "(decided_at IS NULL) AND (consumed_at IS NULL OR status = 'approved') AND "
            "plan_version = 1",
            name="ck_task_approval_status",
        ),
        sa.ForeignKeyConstraint(
            ["task_id", "owner_id"], ["tasks.id", "tasks.owner_id"], ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_task_approval_current",
        "task_approvals",
        ["task_id", "plan_version", "step_id"],
        unique=True,
        postgresql_where=sa.text("status IN ('pending','approved')"),
    )
    op.create_index(
        "ix_task_approval_owner_status",
        "task_approvals",
        ["owner_id", "status", "created_at"],
        unique=False,
    )
    op.create_table(
        "task_attempts",
        sa.Column("task_id", sa.Uuid(), nullable=False),
        sa.Column("owner_id", sa.Uuid(), nullable=False),
        sa.Column("step_id", sa.String(length=40), nullable=False),
        sa.Column("kind", sa.String(length=16), nullable=False),
        sa.Column("effect", sa.String(length=20), nullable=False),
        sa.Column("plan_version", sa.Integer(), nullable=False),
        sa.Column("number", sa.Integer(), nullable=False),
        sa.Column("status", sa.String(length=16), nullable=False),
        sa.Column("inputs", sa.JSON(), nullable=False),
        sa.Column("dependencies", sa.JSON(), nullable=False),
        sa.Column("output", sa.JSON(none_as_null=True), nullable=True),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("latency_ms", sa.Integer(), nullable=True),
        sa.Column("input_tokens", sa.Integer(), nullable=True),
        sa.Column("output_tokens", sa.Integer(), nullable=True),
        sa.Column("error_code", sa.String(length=50), nullable=True),
        sa.Column("inherited", sa.Boolean(), nullable=False),
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "kind IN ('planning','tool','inference','transform','assemble') AND effect IN "
            "('pure','inference','read_only','local_mutation')",
            name="ck_task_attempt_kind",
        ),
        sa.CheckConstraint(
            "status IN ('running','completed','failed','interrupted') AND (status = 'running') = "
            "(finished_at IS NULL)",
            name="ck_task_attempt_status",
        ),
        sa.CheckConstraint(
            "number > 0 AND plan_version = 1 AND latency_ms >= 0", name="ck_task_attempt_number"
        ),
        sa.ForeignKeyConstraint(
            ["task_id", "owner_id"], ["tasks.id", "tasks.owner_id"], ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("task_id", "plan_version", "step_id", "number"),
    )
    op.create_index(
        "ix_task_attempt_active",
        "task_attempts",
        ["task_id"],
        unique=True,
        postgresql_where=sa.text("status = 'running'"),
    )
    op.create_index(
        "ix_task_attempt_success",
        "task_attempts",
        ["task_id", "plan_version", "step_id"],
        unique=True,
        postgresql_where=sa.text("status = 'completed'"),
    )
    op.create_table(
        "task_events",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=False), nullable=False),
        sa.Column("task_id", sa.Uuid(), nullable=False),
        sa.Column("owner_id", sa.Uuid(), nullable=False),
        sa.Column("kind", sa.String(length=40), nullable=False),
        sa.Column("data", sa.JSON(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(
            ["task_id", "owner_id"], ["tasks.id", "tasks.owner_id"], ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_task_events_history", "task_events", ["task_id", "id"], unique=False)


def downgrade() -> None:
    """Remove the M3 queue and history. Existing notes and conversation data remain."""
    for table in ("task_events", "task_attempts", "task_approvals", "tasks"):
        op.drop_table(table)
