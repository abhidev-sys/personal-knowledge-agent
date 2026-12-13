"""agent: action proposals and audit trail

Revision ID: 0005
Revises: 0004
"""
import sqlalchemy as sa
from alembic import op

revision = "0005"
down_revision = "0004"
branch_labels = None
depends_on = None

ACTION_TYPES = ["add_note", "save_bookmark", "update_memory"]
PROPOSAL_STATUSES = ["pending", "executed", "cancelled", "expired", "failed"]


def upgrade() -> None:
    op.create_table(
        "agent_proposals",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("owner_id", sa.Uuid(), nullable=False),
        sa.Column("action_type", sa.String(32), nullable=False),
        sa.Column("payload", sa.JSON(), nullable=False),
        sa.Column("summary", sa.String(500), nullable=False),
        sa.Column("status", sa.String(32), nullable=False, server_default="pending"),
        sa.Column("result", sa.JSON(), nullable=True),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("decided_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.PrimaryKeyConstraint("id", name="pk_agent_proposals"),
        sa.ForeignKeyConstraint(["owner_id"], ["users.id"], name="fk_agent_proposals_owner_id_users", ondelete="CASCADE"),
        sa.CheckConstraint(
            "action_type IN ('add_note', 'save_bookmark', 'update_memory')",
            name=op.f("ck_agent_proposals_action_type"),
        ),
        sa.CheckConstraint(
            "status IN ('pending', 'executed', 'cancelled', 'expired', 'failed')",
            name=op.f("ck_agent_proposals_status"),
        ),
    )
    op.create_index("ix_agent_proposals_owner_status", "agent_proposals", ["owner_id", "status"])

    op.create_table(
        "agent_audit",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("owner_id", sa.Uuid(), nullable=False),
        sa.Column("event", sa.String(32), nullable=False),
        sa.Column("intent", sa.String(32), nullable=True),
        sa.Column("tool", sa.String(64), nullable=True),
        sa.Column("proposal_id", sa.Uuid(), nullable=True),
        sa.Column("question_sha256", sa.String(64), nullable=True),
        sa.Column("flags", sa.JSON(), nullable=True),
        sa.Column("detail", sa.JSON(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.PrimaryKeyConstraint("id", name="pk_agent_audit"),
        sa.ForeignKeyConstraint(["owner_id"], ["users.id"], name="fk_agent_audit_owner_id_users", ondelete="CASCADE"),
    )
    op.create_index("ix_agent_audit_owner_created", "agent_audit", ["owner_id", "created_at"])


def downgrade() -> None:
    op.drop_index("ix_agent_audit_owner_created", table_name="agent_audit")
    op.drop_table("agent_audit")
    op.drop_index("ix_agent_proposals_owner_status", table_name="agent_proposals")
    op.drop_table("agent_proposals")