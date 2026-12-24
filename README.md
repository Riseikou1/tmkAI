# tmkAI

A self-hostable personal intelligence system built around persistent context, model-independent inference, delegated tools and verifiable execution. The goal is a proactive operating layer across a person's digital life.

**Current release: Milestone 1 foundation.** This local, single-user application supports persistent conversations, bounded read-only tool execution, mock inference and OpenAI BYOK. It requires neither a GPU nor an API key in its default configuration.

> Local development only. The application has no authentication and uses a fixed local profile. Keep services bound to localhost. Do not expose this setup to the public internet.

## Quick start with Docker Compose

Use Docker Engine or Docker Desktop with Compose v2 and Buildx. Verify both plugins with `docker compose version` and `docker buildx version`. On Ubuntu with the distribution's `docker.io` package, the plugin packages are `docker-compose-v2` and `docker-buildx`.

```bash
test -f .env || cp .env.example .env
docker compose up --build
```

Open [http://localhost:3000](http://localhost:3000). The API runs at [http://127.0.0.1:8000](http://127.0.0.1:8000), with [health](http://127.0.0.1:8000/health), [readiness](http://127.0.0.1:8000/ready) and [API documentation](http://127.0.0.1:8000/docs). PostgreSQL is published only on the loopback interface. The API applies Alembic migrations before starting. The database volume retains conversations across container restarts.

If a local PostgreSQL server already uses port 5432, run `TMKAI_DB_PORT=5433 docker compose up --build` or set `TMKAI_DB_PORT=5433` in `.env`. Use the selected port when connecting from the host. The API connects to PostgreSQL on port 5432 inside the Compose network.

To use a clean shutdown, run `docker compose down`. The named database volume is retained.

## Native development

Prerequisites: Python 3.12, [uv](https://docs.astral.sh/uv/getting-started/installation/) 0.12.20 or compatible, Make, Node.js 22, npm, and PostgreSQL 16.

Start a PostgreSQL server using your preferred local installation. Create a database named `tmkai` and a development role named `tmkai` (or set a different `DATABASE_URL` in `.env`). For an existing local PostgreSQL administrator account:

```sql
CREATE ROLE tmkai LOGIN PASSWORD 'tmkai';
CREATE DATABASE tmkai OWNER tmkai;
```

From the repository root:

```bash
cp .env.example .env
uv sync --locked
uv run alembic upgrade head
make api
```

After the initial setup, run `make api` from the repository root each time you want to start the API.

In a second terminal:

```bash
cd apps/web
npm ci
npm run dev
```

The frontend dev server polls for file changes once per second to avoid Watchpack `ENOSPC` errors when Linux runs out of inotify watches. To use native watchers when the system has capacity, run `WATCHPACK_POLLING=false npm run dev`.

Open [http://localhost:3000](http://localhost:3000). If ports are already in use, adjust the local server ports, `FRONTEND_ORIGINS`, and the frontend's build-time `NEXT_PUBLIC_API_URL` consistently. The API credentials belong only in the server environment. The browser needs only the public API URL.

## Try the vertical slice

Create a conversation, then send **Calculate 24 * 7**. The mock provider requests the arithmetic tool, the registry validates and executes it, and the assistant returns the result. Expand the tool activity to inspect the actual arguments and result. Try **What time is it?** and **Show my notes**. The migration seeds a clearly labeled example note for the local profile.

The deterministic mock recognizes specific demonstration prompts. Its token usage is unknown and is stored as null. The conversation and execution audit are stored in PostgreSQL.

## Configure inference

The default environment uses `PROVIDER=mock` and `MODEL=mock-v1`. To opt in to OpenAI BYOK, edit the server's `.env`:

```dotenv
PROVIDER=openai
MODEL=gpt-5.4-mini
OPENAI_API_KEY=<your OpenAI API key>
```

Restart the API (recreate the API container when using Compose). Settings are read-only in the frontend. The provider adapter has a conservative capability catalog for documented models, including GPT-5.4 mini and GPT-6 Luna when using your own key. Older entries may be deprecated. Unrecognized model IDs use text inference with tool calling and structured output disabled until their capabilities are documented and added.

OpenAI inference transmits the relevant conversation and returned tool data to OpenAI. API usage is charged to your account. Mock mode requires no external inference service. See the [architecture](docs/ARCHITECTURE.md) for execution limits, credential handling and privacy boundaries.

## Test and lint

```bash
uv sync --locked
uv run ruff check .
uv run ruff format --check .
uv run pytest -m 'not integration and not live'

cd apps/web
npm ci
npm run lint
npm run typecheck
npm run build
```

To run the full backend suite, create a dedicated PostgreSQL test database owned by the test role. For example, using the Compose database service:

```bash
docker compose exec db createdb -U postgres -O tmkai tmkai_test
TEST_DATABASE_URL=postgresql+psycopg://tmkai:tmkai@127.0.0.1:5432/tmkai_test uv run pytest
```

Integration tests create and remove their own uniquely named schema. They exercise migration upgrade/downgrade/re-upgrade, verify schema drift, and check persisted conversations and audit records. They are skipped when `TEST_DATABASE_URL` is absent. A configured test database is required in CI. No external model requests are made by default.

The optional paid OpenAI smoke test is run only with explicit opt-in. Export the key through your local environment and run:

```bash
RUN_OPENAI_SMOKE=1 OPENAI_SMOKE_MODEL=gpt-5.4-mini uv run pytest -m live
```

Use a valid model ID and active credentials. The test performs a real API request.

## Repository

| Path | Responsibility |
| --- | --- |
| `apps/api/tmk_api/` | FastAPI transport, SQLAlchemy models, database and application service |
| `packages/core/tmk_core/` | Reusable provider contract, adapters, tools, runtime and redaction |
| `apps/web/` | Next.js, TypeScript and Tailwind workstation |
| `migrations/` | Versioned PostgreSQL migrations |
| `tests/` | Core, adapter and PostgreSQL integration tests |
| `infra/`, `compose.yaml` | Local services and container builds |
| `docs/` | Architecture, roadmap, milestones and decisions |
| `.github/workflows/` | Automated backend and frontend checks |

Python dependencies and transitive versions are locked in `uv.lock`. The web app uses exact direct dependency versions and `package-lock.json`.

## Documentation

- [Architecture](docs/ARCHITECTURE.md)
- [Roadmap](docs/ROADMAP.md)
- [Milestone 1 implementation and verification](docs/milestones/M01.md)
- [Architecture decisions](docs/decisions/)
- [Contributor and agent guidance](AGENTS.md)

The longer-term platform includes external application integrations, durable autonomous responsibilities, personal memory, multiple inference providers and optional tmkAI Cloud. Their planned milestones are described in the roadmap.
