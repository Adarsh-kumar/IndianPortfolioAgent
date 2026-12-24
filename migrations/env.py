from alembic import context

from indian_portfolio_agent.db.models import Base
from indian_portfolio_agent.db.session import database_url, make_engine

target_metadata = Base.metadata


def run_migrations_online() -> None:
    engine = make_engine(database_url())
    with engine.connect() as connection:
        context.configure(
            connection=connection, target_metadata=target_metadata,
            render_as_batch=connection.dialect.name == "sqlite",  # SQLite needs batch ALTERs
        )
        with context.begin_transaction():
            context.run_migrations()


run_migrations_online()
