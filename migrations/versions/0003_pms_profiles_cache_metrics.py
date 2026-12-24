"""pms profiles, watchlist, research cache, company metrics, macro indicators

Revision ID: 0003
Revises: 0002
Create Date: 2026-12-10 18:45:00
"""
from alembic import op
import sqlalchemy as sa


revision = '0003'
down_revision = '0002'
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        'portfolio_profiles',
        sa.Column('user_id', sa.String(length=64), nullable=False),
        sa.Column('risk_band', sa.String(length=16), nullable=False),
        sa.Column('external_values_json', sa.Text(), nullable=False),
        sa.Column('min_analysis_inr', sa.Float(), nullable=False),
        sa.Column('target_max_active_holdings', sa.Integer(), nullable=False),
        sa.Column('updated_at', sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint('user_id'),
    )
    op.create_table(
        'watchlist_items',
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('user_id', sa.String(length=64), nullable=False),
        sa.Column('isin', sa.String(length=16), nullable=False),
        sa.Column('name', sa.String(length=200), nullable=False),
        sa.Column('canonical_sector', sa.String(length=64), nullable=False),
        sa.Column('target_sleeve', sa.String(length=32), nullable=False),
        sa.Column('note', sa.Text(), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('user_id', 'isin', name='uq_watchlist_user_isin'),
    )
    op.create_index('ix_watchlist_items_user_id', 'watchlist_items', ['user_id'], unique=False)
    op.create_table(
        'research_cache',
        sa.Column('cache_key', sa.String(length=128), nullable=False),
        sa.Column('kind', sa.String(length=16), nullable=False),
        sa.Column('provenance', sa.String(length=16), nullable=False),
        sa.Column('payload_json', sa.Text(), nullable=False),
        sa.Column('fetched_at', sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint('cache_key'),
    )
    op.create_index('ix_research_cache_kind', 'research_cache', ['kind'], unique=False)
    op.create_table(
        'company_metrics',
        sa.Column('isin', sa.String(length=16), nullable=False),
        sa.Column('name', sa.String(length=200), nullable=False),
        sa.Column('source', sa.String(length=32), nullable=False),
        sa.Column('as_of_date', sa.String(length=32), nullable=False),
        sa.Column('metrics_json', sa.Text(), nullable=False),
        sa.Column('updated_at', sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint('isin'),
    )
    op.create_table(
        'macro_indicators',
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('series_id', sa.String(length=64), nullable=False),
        sa.Column('market', sa.String(length=16), nullable=False),
        sa.Column('obs_date', sa.String(length=32), nullable=False),
        sa.Column('published_at', sa.String(length=32), nullable=False),
        sa.Column('value', sa.Float(), nullable=False),
        sa.Column('unit', sa.String(length=32), nullable=False),
        sa.Column('source', sa.String(length=64), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('series_id', 'market', 'obs_date', name='uq_macro_series_market_date'),
    )
    op.create_index('ix_macro_indicators_series_id', 'macro_indicators', ['series_id'], unique=False)


def downgrade() -> None:
    op.drop_index('ix_macro_indicators_series_id', table_name='macro_indicators')
    op.drop_table('macro_indicators')
    op.drop_table('company_metrics')
    op.drop_index('ix_research_cache_kind', table_name='research_cache')
    op.drop_table('research_cache')
    op.drop_index('ix_watchlist_items_user_id', table_name='watchlist_items')
    op.drop_table('watchlist_items')
    op.drop_table('portfolio_profiles')
