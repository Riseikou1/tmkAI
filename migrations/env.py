from alembic import context
from sqlalchemy import create_engine
from tmk_api.config import Settings
from tmk_api.models import Base
from tmk_api.tasks import models as task_models  # noqa: F401

url = context.config.attributes.get("database_url") or Settings().database_url.get_secret_value()


def offline():
    context.configure(url=url, target_metadata=Base.metadata, literal_binds=True)
    with context.begin_transaction():
        context.run_migrations()


def online():
    engine = create_engine(url, hide_parameters=True)
    with engine.connect() as connection:
        context.configure(connection=connection, target_metadata=Base.metadata)
        with context.begin_transaction():
            context.run_migrations()
    engine.dispose()


if context.is_offline_mode():
    offline()
else:
    online()
