"""Record request and execution telemetry.

Revision ID: 0002
Revises: 0001
"""

import sqlalchemy as sa
from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("agent_runs", sa.Column("duration_ms", sa.Integer(), nullable=True))
    op.add_column("model_usage", sa.Column("latency_ms", sa.Integer(), nullable=True))
    op.add_column("model_usage", sa.Column("status", sa.String(length=20), nullable=True))
    op.add_column("model_usage", sa.Column("error_code", sa.String(length=50), nullable=True))
    op.add_column(
        "model_usage", sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True)
    )
    op.create_check_constraint("ck_agent_runs_duration_ms", "agent_runs", "duration_ms >= 0")
    op.create_check_constraint("ck_model_usage_latency_ms", "model_usage", "latency_ms >= 0")
    op.create_check_constraint(
        "ck_model_usage_status",
        "model_usage",
        "status IN ('running','completed','failed','interrupted')",
    )


def downgrade():
    # Preferences remain readable if M2 is reapplied. M1 uses a separate setting key.
    op.drop_constraint("ck_model_usage_status", "model_usage", type_="check")
    op.drop_constraint("ck_model_usage_latency_ms", "model_usage", type_="check")
    op.drop_constraint("ck_agent_runs_duration_ms", "agent_runs", type_="check")
    op.drop_column("model_usage", "finished_at")
    op.drop_column("model_usage", "error_code")
    op.drop_column("model_usage", "status")
    op.drop_column("model_usage", "latency_ms")
    op.drop_column("agent_runs", "duration_ms")
