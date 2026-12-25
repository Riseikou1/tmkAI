# ADR 0007 — PostgreSQL task queue and delivery

**Status:** Accepted for M3.

The existing API lifespan starts two asynchronous worker slots by default. Each slot claims one planning attempt or one sequential workflow step. The task row doubles as the queue record. Ready states carry an availability timestamp and active states carry a worker ID, per-claim token, claim time, and expiry. This keeps the state transition and job update in one transaction.

Workers select ready or expired rows with `FOR UPDATE SKIP LOCKED`. A claim commits before execution. Heartbeats extend the lease using the database clock. Before writing a checkpoint or applying a local action, a worker locks the task row again and checks ownership, token, expiry, and pending controls. Work may only start after an attempt has been recorded. Provider requests and read-only tools execute outside the claim/checkpoint transaction. The only execution under the task lock is the bounded database-local note insertion, which must commit with its receipt.

A committed completion retires the lease and queues the next step. An expired lease makes a started attempt interrupted and eligible for bounded replay if its effects are safe to retry. The worker also handles orderly shutdown by draining for up to three seconds before cancelling and releasing remaining leases. A lost connection while releasing is handled by expiry. Local mutation outcomes are resolved using a transaction receipt. The claim token fences stale database writers, while a provider may still process a request already sent by an interrupted worker. Transient inference and interrupted work can be submitted again and may be charged more than once. The delivery guarantee is bounded replay of eligible work, with one committed completion per task step and one note per approved action.

The current deployment still runs one API process. The lease store and executor accept explicit worker identities and independent database sessions. A separate worker process can use the same queue for tasks with resolvable credentials. Routing of process-local BYOK tasks and the existing conversation startup reconciliation require additional coordination before running multiple API processes.

[PostgreSQL SELECT and queue locking](https://www.postgresql.org/docs/16/sql-select.html) · [FastAPI lifespan](https://fastapi.tiangolo.com/advanced/events/) · [SQLAlchemy asyncio](https://docs.sqlalchemy.org/en/20/orm/extensions/asyncio.html)
