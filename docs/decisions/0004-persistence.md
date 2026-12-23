# ADR 0004 — PostgreSQL and execution audit

**Status:** Accepted (M0)

Use PostgreSQL with versioned Alembic migrations. Store user ownership in operational records and enforce consistency with composite foreign keys. Persist tool attempts before execution, outcomes afterward, and final assistant responses with terminal run state. Use a partial unique index to prevent concurrent runs in one conversation.

Persisted state supports inspection, conversation continuity and interruption recovery. M1 treats unfinished runs as interrupted on restart. Durable leases, resumable execution and retry semantics belong to M3.
