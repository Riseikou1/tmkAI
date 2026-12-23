# ADR 0001 — Modular monolith

**Status:** Accepted (M0)

Use a Python application service, reusable provider and agent core, PostgreSQL and a separate Next.js client. The API is the composition root. Persistence and HTTP concerns remain outside the core. One database holds conversations and their execution audit.

This keeps deployment and debugging simple while preserving seams for additional providers, workflows and integrations. It requires clear boundaries and a single API process during M1. A distributed task runtime may become appropriate when durable jobs and concurrency needs are understood.
