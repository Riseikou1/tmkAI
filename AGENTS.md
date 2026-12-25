# tmkAI engineering guidance

## Scope

Follow [the roadmap](docs/ROADMAP.md) and milestone acceptance criteria. M1 establishes the local foundation. Subsequent milestones require explicit scope approval.

## Structure

- Keep FastAPI transport and persistence in `apps/api/tmk_api`. Business operations live in the application service.
- Keep inference contracts, provider adapters, tool permissions and execution policies in `packages/core/tmk_core`. Core modules must remain independent of FastAPI and SQLAlchemy.
- Keep provider wire formats inside adapters. Preserve capability checks and cancellation.
- Maintain migration history in `migrations/versions`. Review generated migrations, verify upgrades, and document changes.
- Use `apps/web` for the Next.js workstation. Represent only implemented operations and actual execution state.

## Safety and correctness

All model inputs and outputs, notes, retrieved content and tool results are untrusted. Application-level permission checks govern every tool invocation. Validate arguments and outputs with strict schemas, use bounded execution, and persist audit records before returning results. The chat allowlist permits read-only operations. Durable tasks can create one database-local note per exact, persisted approval. Keep unrestricted code execution, shell access, and arbitrary network tools outside the registry.

Keep credentials in server-side environment variables. Never commit credentials, expose them in frontend settings, or record raw provider errors. Scope database queries and relationships to the owner. Keep one API process until conversation execution and session credentials support independent processes. Durable task workers must use PostgreSQL claims, lease fencing, and committed checkpoints.

## Development

Use Python 3.12, `uv sync --locked`, Node 22 and `npm ci`. Update dependency lockfiles when dependencies change. Prefer small, explicit modules and typed contracts. Use official documentation to verify integration behavior.

Run `uv run ruff check .`, `uv run ruff format --check .`, and `uv run pytest` using a dedicated `TEST_DATABASE_URL` for integration tests. In `apps/web`, run `npm run lint`, `npm run typecheck`, and `npm run build`. Add targeted regression tests for behavior changes. Update relevant docs and milestone status with verified results.
