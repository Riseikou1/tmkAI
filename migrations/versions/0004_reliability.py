"""Add execution measurements, planner correction state and evaluation reports."""

import sqlalchemy as sa
from alembic import op

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("tool_executions", sa.Column("model_step", sa.Integer()))
    op.add_column("tool_executions", sa.Column("latency_ms", sa.Integer()))
    op.add_column("model_usage", sa.Column("estimated_cost_usd", sa.Numeric()))
    op.add_column("task_attempts", sa.Column("model_started_at", sa.DateTime(timezone=True)))
    op.add_column("task_attempts", sa.Column("model_latency_ms", sa.Integer()))
    op.add_column("task_attempts", sa.Column("estimated_cost_usd", sa.Numeric()))
    op.add_column("task_attempts", sa.Column("validation_code", sa.String(50)))
    op.add_column("task_attempts", sa.Column("proposal_digest", sa.String(64)))
    op.create_table(
        "evaluation_reports",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column("owner_id", sa.Uuid(), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("report", sa.JSON(), nullable=False),
    )
    op.create_index("ix_evaluation_reports_owner_id", "evaluation_reports", ["owner_id"])


def downgrade():
    op.drop_table("evaluation_reports")
    for table, columns in (
        (
            "task_attempts",
            (
                "proposal_digest",
                "validation_code",
                "estimated_cost_usd",
                "model_latency_ms",
                "model_started_at",
            ),
        ),
        ("model_usage", ("estimated_cost_usd",)),
        ("tool_executions", ("latency_ms", "model_step")),
    ):
        for column in columns:
            op.drop_column(table, column)
