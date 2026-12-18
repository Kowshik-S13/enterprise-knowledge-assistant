"""Checkpointer (short-term memory) and Store (long-term memory) backends.

* `memory`   — in-process; tests and throwaway demos.
* `sqlite`   — single-node deployments and local development (default).
* `postgres` — production: durable, shared by many API replicas (`pip install .[postgres]`).
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.store.base import BaseStore

from atlas.config import Settings
from atlas.observability import get_logger

log = get_logger(__name__)


@asynccontextmanager
async def open_persistence(
    settings: Settings,
) -> AsyncIterator[tuple[BaseCheckpointSaver, BaseStore]]:
    async with AsyncExitStack() as stack:
        if settings.persistence == "memory":
            from langgraph.checkpoint.memory import InMemorySaver
            from langgraph.store.memory import InMemoryStore

            checkpointer: BaseCheckpointSaver = InMemorySaver()
            store: BaseStore = InMemoryStore()

        elif settings.persistence == "sqlite":
            from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
            from langgraph.store.sqlite.aio import AsyncSqliteStore

            settings.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
            path = str(settings.sqlite_path)
            sqlite_saver = await stack.enter_async_context(AsyncSqliteSaver.from_conn_string(path))
            await sqlite_saver.setup()
            sqlite_store = await stack.enter_async_context(AsyncSqliteStore.from_conn_string(path))
            await sqlite_store.setup()
            checkpointer, store = sqlite_saver, sqlite_store

        elif settings.persistence == "postgres":
            if settings.postgres_url is None:
                raise ValueError("ATLAS_PERSISTENCE=postgres requires ATLAS_POSTGRES_URL")
            try:
                from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
                from langgraph.store.postgres.aio import AsyncPostgresStore
            except ImportError as exc:  # pragma: no cover
                raise ImportError("Install the postgres extra: pip install '.[postgres]'") from exc

            url = settings.postgres_url.get_secret_value()
            pg_saver = await stack.enter_async_context(AsyncPostgresSaver.from_conn_string(url))
            await pg_saver.setup()
            pg_store = await stack.enter_async_context(AsyncPostgresStore.from_conn_string(url))
            await pg_store.setup()
            checkpointer, store = pg_saver, pg_store
        else:  # pragma: no cover - guarded by the Settings Literal
            raise ValueError(f"unknown persistence backend {settings.persistence!r}")

        log.info("persistence_ready", backend=settings.persistence)
        yield checkpointer, store
