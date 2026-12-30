# tmkAI

A self-hostable platform for reliable, provider-independent agent execution. A personal assistant serves as the reference application for durable workflows, recovery, observability and objective verification.

**Current release · Milestone 4.** The local workstation supports persistent conversations, five inference providers, a PostgreSQL-backed task worker, approval-gated note creation, and persisted execution traces. The offline benchmark and replay tools run on a CPU with deterministic mock inference.

> Local development only. The application has no authentication and uses a fixed local profile. Keep services bound to localhost. Do not expose this setup to the public internet.

## Quick start with Docker Compose

Use Docker Engine or Docker Desktop with Compose v2 and Buildx. Verify both plugins with `docker compose version` and `docker buildx version`. On Ubuntu with the distribution's `docker.io` package, the plugin packages are `docker-compose-v2` and `docker-buildx`.

```bash
test -f .env || cp .env.example .env
docker compose up --build
```

Open [http://localhost:3000](http://localhost:3000). The API runs at [http://127.0.0.1:8000](http://127.0.0.1:8000), with [health](http://127.0.0.1:8000/health), [readiness](http://127.0.0.1:8000/ready) and [API documentation](http://127.0.0.1:8000/docs). PostgreSQL is published only on the loopback interface. The API applies Alembic migrations before starting. The database volume retains conversations, tasks, notes, and approvals across container restarts.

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

Open [http://localhost:3000](http://localhost:3000). If ports are already in use, adjust the local server ports, `FRONTEND_ORIGINS`, and the frontend's build-time `NEXT_PUBLIC_API_URL` consistently. The browser needs the local API URL. Inference keys can be configured in the server environment or entered for the current server session in the workstation.

## Try the vertical slice

Create a conversation, then send **Calculate 24 * 7**. The mock provider requests the arithmetic tool, the registry validates and executes it, and the assistant returns the result. Expand tool activity to inspect arguments and results. Expand the provider and model label below a response to see run status, latency, request counts, and token usage where available. Try **What time is it?** and **Show my notes**. The migration seeds a clearly labeled example note for the local profile.

The deterministic mock recognizes specific demonstration prompts. Its token usage is unknown and is stored as null. The conversation and execution audit are stored in PostgreSQL.

## Run a durable task

In **Tasks**, choose **New task** and **Try the notes workflow** in mock mode, or submit this objective from the chat composer using **Run as task**:

> Read my notes, summarize the important information, and save the summary as a new note.

The worker reads local notes and records a summary. In **Approval inbox**, inspect the exact proposed title and body. Reload or close the browser at this point and reopen the inbox. Approve the action to create one note, then return to the task to see its saved note ID, completed steps and execution history. Rejecting the action ends the task before the note is written.

Use **Tasks** to find work by status or objective, and pause, resume or cancel eligible tasks. A transient failure eligible for manual retry opens a linked task that reuses completed checkpoints. Task submissions pin the existing provider, model and endpoint. If a task using a session key becomes blocked after restart, restore that key in **Inference settings** and then explicitly **Resume** the task. Cloud tasks send their objective and relevant workflow inputs to the selected provider and may incur usage charges, including eligible replay after an interruption.

`POST /api/tasks` returns HTTP 202 with a task ID and a `Location` header. Supply an `Idempotency-Key` to safely repeat the same submission. The endpoint also accepts explicitly supplied plans for deterministic workflows. See the [API documentation](http://127.0.0.1:8000/docs), [architecture](docs/ARCHITECTURE.md) and [M3 verification](docs/milestones/M03.md).

## Inspect traces and run evaluations

Open **Observability** to inspect chat and workflow executions, including model and tool attempts, permissions, approvals, committed checkpoints, and recovery events. Evaluation reports appear after a developer publishes them with the evaluation CLI.

Use a dedicated PostgreSQL test database and run the following commands from the repository root.

```bash
export PYTHONPATH=apps/api:packages/core
export EVALUATION_DATABASE_URL=postgresql+psycopg://tmkai:tmkai@127.0.0.1:5432/tmkai_test
uv run python -m tmk_api.evaluation run --json /tmp/baseline.json
uv run python -m tmk_api.evaluation run --case missing-dependency --record-dir /tmp/tmkai-fixtures
uv run python -m tmk_api.evaluation replay /tmp/tmkai-fixtures/missing-dependency.json
uv run python -m tmk_api.evaluation compare /tmp/baseline.json /tmp/candidate.json
```

Use `--publish` with a run or replay to save the report to the migrated application database selected by `DATABASE_URL`. Each case runs in a temporary schema of the evaluation database. The application database receives only the report when publishing is requested.

The CLI supports explicit real-provider evaluation of a smaller synthetic cohort. The `--allow-live` flag enables those inference requests. Use `--live-cohort` to run the same cases with mock inference for comparison.

```bash
uv run python -m tmk_api.evaluation run --live-cohort --json /tmp/mock-cohort.json
uv run python -m tmk_api.evaluation run --provider openai --allow-live --json /tmp/live.json
```

Other live provider IDs are `anthropic`, `gemini`, and `ollama`. Credentials come from the usual server environment variables. Ollama uses the configured installed model and endpoint. Cloud runs may incur charges. See [Milestone 4](docs/milestones/M04.md) for pricing configuration, comparison thresholds, and the measured baseline.

## Configure inference

Open **Inference settings**, choose a provider and model, and use **Test connection** to check that the selected model is available. For Ollama, **Discover installed models** lists local tags. **Save settings** activates the selection for new requests and keeps the non-secret preferences across server restarts. An active run keeps the configuration it started with.

| Provider | Default model | Credential or endpoint |
| --- | --- | --- |
| Deterministic mock | `mock-v1` | None |
| OpenAI | `gpt-6-luna` | `OPENAI_API_KEY` |
| Anthropic Claude | `claude-haiku-5-5` | `ANTHROPIC_API_KEY` |
| Google Gemini | `gemini-3.5-flash-lite` | `GEMINI_API_KEY` |
| Ollama | `qwen3.5:4b` | `OLLAMA_ENDPOINT`, default `http://127.0.0.1:11434` |

Set `PROVIDER` and optional `MODEL` in the server environment to choose defaults before the first workstation save. OpenAI BYOK starts with GPT-6 Luna. Choose another model such as `gpt-5.4-mini` if your OpenAI account supports it, or use **Use default model** to return to Luna. Each provider remembers its saved model choice. Unlisted cloud models default to text-only capability metadata.

Cloud keys entered in the workstation override their corresponding environment key until you clear the session key or restart the API. Clearing the session key restores the environment key if one is configured. Set environment keys in the server's `.env` or export them when starting the API to keep credentials across restarts. Provider and model connection checks use metadata endpoints. Sending a message in cloud mode transmits conversation context and relevant tool results to the selected provider and may incur usage charges. Switching to mock or Ollama requires an explicit selection. A failed request stays with its selected provider.

### Optional Ollama setup

Point the API at an existing Ollama server. The recommended tag is [`qwen3.5:4b`](https://ollama.com/library/qwen3.5:4b). It must already be installed on the selected Ollama server. tmkAI uses the server's installed model list and reports a missing model when the tag is absent.

For native development the default points to loopback. In Docker, loopback points inside the API container. To connect to a host server, use `http://host.docker.internal:11434` and make Ollama reachable on the Docker host interface. On Linux a loopback-only host Ollama usually needs to bind to the Docker bridge interface for this setup. Keep that listener local to the host and container network. The endpoint accepts loopback, private IP literals, and `host.docker.internal`.

| Inference budget | Default |
| --- | --- |
| `PROVIDER_TIMEOUT` | 20 seconds per cloud or mock request |
| `EXECUTION_DEADLINE` | 60 seconds for the cloud or mock agent loop |
| `OLLAMA_TIMEOUT` | 120 seconds per local request |
| `OLLAMA_EXECUTION_DEADLINE` | 240 seconds for the local agent loop |

See the [architecture](docs/ARCHITECTURE.md) for capability, privacy, and telemetry semantics.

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

Live smoke tests run only with explicit per-provider opt-in. Export the corresponding API key for cloud tests. Each cloud smoke test makes one real inference request and may incur usage charges.

```bash
RUN_OPENAI_SMOKE=1 OPENAI_SMOKE_MODEL=gpt-6-luna uv run pytest -m live -k openai
RUN_ANTHROPIC_SMOKE=1 ANTHROPIC_SMOKE_MODEL=claude-haiku-5-5 uv run pytest -m live -k anthropic
RUN_GEMINI_SMOKE=1 GEMINI_SMOKE_MODEL=gemini-3.5-flash-lite uv run pytest -m live -k gemini
RUN_OLLAMA_SMOKE=1 OLLAMA_SMOKE_MODEL=qwen3.5:4b uv run pytest -m live -k 'ollama and not qwen'
RUN_OLLAMA_QWEN_SMOKE=1 uv run pytest -m live -k ollama_qwen
```

CI audits the locked Python and npm dependencies. For the same Python check locally:

```bash
uv export --locked --quiet --no-emit-project --format requirements-txt -o /tmp/tmkai-requirements.txt
uvx pip-audit==2.10.0 --disable-pip -r /tmp/tmkai-requirements.txt
```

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
- [Milestone 4 implementation and benchmark results](docs/milestones/M04.md)
- [Milestone 3 implementation and verification](docs/milestones/M03.md)
- [Milestone 2 implementation and verification](docs/milestones/M02.md)
- [Milestone 1 implementation and verification](docs/milestones/M01.md)
- [Architecture decisions](docs/decisions/)
- [Contributor and agent guidance](AGENTS.md)

The longer-term platform includes external application integrations, durable autonomous responsibilities, personal memory and optional tmkAI Cloud. Their planned milestones are described in the roadmap.
