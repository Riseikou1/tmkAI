"""Bounded managed worker. Each slot owns one leased workflow unit at a time."""

import asyncio
import logging
from contextlib import asynccontextmanager
from uuid import uuid4

from tmk_api.tasks.execution import Executor
from tmk_api.tasks.store import Lease, TaskStore

logger = logging.getLogger(__name__)


class Worker:
    def __init__(self, store: TaskStore, executor: Executor, slots: int, poll: float):
        self.store = store
        self.executor = executor
        self.slots = slots
        self.poll = poll
        self.owner = uuid4()
        self.stopping = asyncio.Event()

    @asynccontextmanager
    async def lifespan(self):
        async with asyncio.TaskGroup() as group:
            loops = [group.create_task(self.loop()) for _ in range(self.slots)]
            try:
                yield
            finally:
                self.stopping.set()
                _, pending = await asyncio.wait(loops, timeout=3)
                for job in pending:
                    job.cancel()

    async def loop(self):
        while not self.stopping.is_set():
            lease = None
            try:
                lease = await self.store.claim(self.owner)
                if lease is not None:
                    await self.work(lease)
                    continue
            except asyncio.CancelledError:
                if lease is not None:
                    await self.release(lease, "worker_interrupted")
                raise
            except Exception:
                # Never pass transport errors or bound values to logs.
                logger.warning("Durable task worker operation failed.")
                if lease is not None:
                    await self.release(lease, "worker_failure")
            try:
                await asyncio.wait_for(self.stopping.wait(), timeout=self.poll)
            except TimeoutError:
                pass

    async def release(self, lease: Lease, reason: str):
        try:
            async with asyncio.timeout(2):
                await self.store.release(lease, reason)
        except Exception:
            logger.warning("Durable task worker could not release its lease.")

    async def work(self, lease: Lease):
        async def renew():
            while True:
                await asyncio.sleep(self.store.lease_seconds / 3)
                if not await self.store.heartbeat(lease):
                    return

        execution = asyncio.create_task(self.executor.execute(lease))
        heartbeat = asyncio.create_task(renew())
        try:
            done, _ = await asyncio.wait(
                (execution, heartbeat), return_when=asyncio.FIRST_COMPLETED
            )
            if execution in done:
                await execution
            elif heartbeat in done:
                await heartbeat
        finally:
            for job in (execution, heartbeat):
                if not job.done():
                    job.cancel()
            await asyncio.gather(execution, heartbeat, return_exceptions=True)
        if heartbeat in done and execution not in done:
            await self.release(lease, "worker_interrupted")
