"""manual sleeve choice per holding

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-08 13:30:00
"""
from alembic import op
import sqlalchemy as sa


revision = '0002'
down_revision = '0001'
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table('holding_sleeves',
    sa.Column('user_id', sa.String(length=64), nullable=False),
    sa.Column('isin', sa.String(length=12), nullable=False),
    sa.Column('sleeve', sa.String(length=16), nullable=False),
    sa.Column('updated_at', sa.DateTime(timezone=True), nullable=False),
    sa.PrimaryKeyConstraint('user_id', 'isin')
    )


def downgrade() -> None:
    op.drop_table('holding_sleeves')
