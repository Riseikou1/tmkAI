# Architecture

## Intent and boundary

tmkAI is a self-hostable platform for reliable agent execution. The personal assistant provides the reference application for provider-independent inference, durable workflows, recovery and objective verification. The modular monolith uses a bounded agent harness and a shared inference gateway. Chat and durable workflows share the same tool registry implementation. Durable workflows add a local approval gate for note creation.

## Components

```mermaid
flowchart LR
    B[Next.js workstation] -->|HTTP JSON| A[FastAPI transport]
    A --> S[Conversation service]
    A --> TS[Task application service]
    TS --> D
    W[Managed async task worker] --> D
    W --> X[Planner and sequential executor]
    X --> G
    X --> T
    S --> D[(PostgreSQL)]
    S --> R[Bounded agent]
    S --> G[Inference settings and gateway]
    G --> P[Provider registry and client leases]
    R --> P
    P --> M[Mock · OpenAI · Claude · Gemini · Ollama]
    R --> T[Tool registry and permission policy]
    T --> C[Clock and arithmetic]
    T --> N[Owner-scoped note reader]
    N --> D
    R --> E[Run observer]
    E --> D
```

- **Transport** defines HTTP request and response types, handles validation, local-origin access and safe errors. Core execution does not depend on HTTP.
- **Application service** establishes local identity, retrieves conversation history, captures inference settings for each run, manages database transactions, and implements the observer and note reader.
- **Core** declares message, tool, result, capability, usage and error representations. The agent calls providers and tools through explicit interfaces. This package requires no database or web framework.
- **PostgreSQL** stores users, conversations, messages, runs, tool executions, provider usage, non-secret settings and notes. Alembic controls schema changes.
- **Workstation** loads server-backed history and settings, sends messages, polls active runs, and configures inference, and renders persisted tool activity, request timing, usage, and status.

## Inference gateway

The API composes the reusable `Gateway` with registered `ProviderDefinition` entries. Each entry supplies a factory, mode, model metadata, and optional configuration. Adapters implement the same async completion contract for messages, tool requests and results, structured output, refusals, and usage. Registration adds a provider without changing the agent loop or the tool registry. The gateway has no FastAPI or SQLAlchemy dependencies. See [ADR 0006](decisions/0006-runtime-inference-gateway.md).

| Provider | Integration and continuation |
| --- | --- |
| Mock | Deterministic demonstration prompts for the local clock, arithmetic, and notes. Token measurements are unavailable. |
| OpenAI | Async SDK and Responses API. Replay function calls, matching call results, and encrypted reasoning items if present. Use `store=False`. |
| Anthropic | Versioned Messages API over async HTTP. Group parallel tool results in one user turn and correlate them by `tool_use_id`. |
| Gemini | Google Gen AI SDK with stateless GenerateContent. Disable SDK automatic function invocation and replay model parts with thought signatures. Keep function response order and wire IDs where supplied. |
| Ollama | Async local HTTP. Inspect installed tags and model metadata before starting a run. Replay tool results by function name in request order and keep reasoning fields in memory for continuation. |

Each run holds an immutable configuration snapshot and borrows a client. The gateway reuses one current client per provider. Changing a model, credential or endpoint retires the previous client when its last borrower finishes. Draft probes use temporary clients. The API shuts down its pool when the process stops. Ordinary generation never changes providers automatically.

Cloud model capabilities come from a catalog of exact documented IDs. An unknown ID uses conservative text-only defaults. Ollama uses `/api/tags` and `/api/show` to verify installation and read text, tools, vision and model context metadata. Schema-constrained local output is enabled for a small catalog because Ollama's model metadata does not advertise it independently. Local cloud-forwarded tags are excluded. Advertised context limits describe models and can exceed the server's effective context configuration.

Adapters enforce the advertised capabilities before submitting unsupported requests. Structured outputs are validated locally with a JSON Schema validator with remote retrieval disabled. Adapters may reject combined tools and structured output when that combination is unsupported by the integration. The workstation supports text and read-only tool interaction. Its vision and streaming indicators report model capabilities.

Cloud connection tests retrieve model metadata for the configured account. Ollama checks reachability and local model metadata. Connection checks do not send a conversation or run inference. A successful check confirms metadata access at that time. Actual runs measure generation and report provider auth, rate limits, unavailable models, timeout, incomplete response, malformed response, and other normalized conditions. A refusal is shown as assistant text and recorded on the model request.

References include [OpenAI function calling](https://developers.openai.com/api/docs/guides/function-calling), [OpenAI structured output](https://developers.openai.com/api/docs/guides/structured-outputs), [Claude tool results](https://platform.claude.com/docs/en/agents-and-tools/tool-use/handle-tool-calls), [Claude structured output](https://platform.claude.com/docs/en/build-with-claude/structured-outputs), [Google Gen AI libraries](https://ai.google.dev/gemini-api/docs/libraries), [Gemini function calling](https://ai.google.dev/gemini-api/docs/function-calling), [Gemini structured output](https://ai.google.dev/gemini-api/docs/structured-output), [Ollama model details](https://docs.ollama.com/api-reference/show-model-details), and [Ollama chat](https://docs.ollama.com/api/chat).

## Runtime

1. Capture the current inference settings. Lock the owner-scoped conversation row, reject a simultaneous run, and persist the user message and running record in one transaction.
2. Load the most recent 40 prior messages and append the request.
3. Select registered tools whose required permissions are granted by the local policy and whose side-effect classification is read-only.
4. Persist the model request start, call the provider under the per-request timeout, and record the elapsed time, available token counts, and any normalized failure.
5. For each call, record its requested name and arguments, resolve the registry identifier, validate the input schema and enforce permissions.
6. Execute the registered async handler under its time budget. Validate the output against its declared schema, redact credentials, and persist the outcome before returning the result to the provider.
7. Continue until the provider returns a final response or the run reaches a budget or unrecoverable error.
8. Persist final assistant text, run duration, and terminal status together. A disconnected HTTP client cancels its active execution. Cancellation or a later startup marks unfinished attempts interrupted.

Transaction boundaries are short. No database transaction is held open during model calls. A PostgreSQL partial unique index independently enforces one active run per conversation. The service is single-process, so startup interruption handling assumes one API worker. Durable tasks use the separate task worker described below.

### Defaults

| Budget | Default |
| --- | --- |
| Model steps | 6 |
| Tool calls | 8 |
| Overall agent deadline | 60 s |
| Per-tool timeout | 5 s, capped further by the registered tool |
| Cloud or mock provider timeout | 20 s |
| Ollama provider timeout | 120 s |
| Ollama agent deadline | 240 s |
| OpenAI output token cap | 2048 |
| User message limit | 12,000 characters |
| Tool argument limit | 16,384 characters |

The deadline bounds the agent loop, including audit operations. Initial and final database transactions and the bounded Ollama preflight are outside that loop. A deadline or cancellation does not guarantee that a remote provider stopped processing or charging for a request.

## Tools

Each registered tool includes its stable identifier, description, Pydantic input and output types, required permission, side-effect classification, timeout and handler. The registry validates schemas independently of provider-side constraints. The policy checks permission again during execution, including for calls to tools that were omitted from the provider's available list.

| Tool | Permission | Output |
| --- | --- | --- |
| `current_time` | `time.read` | Current UTC ISO-8601 timestamp |
| `calculate` | `math.read` | Finite numeric result from add, subtract, multiply or divide |
| `list_notes` | `notes.read` | Up to 20 local notes, body limited to 4,000 characters each |

Arithmetic uses floating-point numbers with bounded operands and output validation. It does not evaluate expressions or generated code. The note reader uses parameterized owner-scoped queries. Compose initializes a database-owning application role without superuser, role creation or database creation privileges. Output schema validation verifies the tool result's representation; external facts and final assistant claims will require further independent evaluation.

## Data and ownership

The migration creates a local profile and a labeled sample note. Conversations, messages, runs, note records, tool execution, usage and application settings have user ownership. Composite foreign keys enforce ownership consistency between conversations, runs, messages, tool and usage records. Unique constraints prevent duplicate per-run records and per-user setting names. PostgreSQL assigns timestamp defaults; terminal run and tool statuses include finish times.

The persisted inference preference uses an owner-scoped settings key for the active provider, model choices, and Ollama endpoint. The M1 environment-derived setting is retained for downgrade compatibility. Earlier messages and tool audits remain readable. Conversation history is persisted and recent history is loaded into inference. The note reader is a deliberately narrow example of retrieving existing data.

## Execution telemetry

`agent_runs` stores the selected provider and model, terminal status, normalized error code, and elapsed execution milliseconds. `model_usage` stores one started attempt per run step, with completion status, elapsed request time, finish time, normalized error, and independently nullable token counts. Request timing measures the local wall time spent awaiting the adapter. Total execution time includes the database setup, local preflight if applicable, model calls, and tools through entry into the final persistence transaction. Both use a monotonic clock. Tool totals count recorded attempts, including rejections. The API returns individual requests and aggregates only metrics that are known for every attempt. Older records and restart-interrupted attempts can have missing measurements. The workstation displays unavailable values as a dash.

## Durable tasks

The HTTP service commits a task and returns its ID immediately. It provides owner-scoped list, detail, plan, events, pause, resume, cancel, retry and approval operations. The optional creation idempotency key is unique per owner. The same key and validated payload return the existing task. A different payload with the same key returns HTTP 409. Tasks can retain a source conversation link. The objective is the explicit submitted text.

The lifecycle has pending, planning, queued, running, awaiting approval, paused, blocked, completed, failed and cancelled states. The core state machine configures legal transitions. The API records a stop request on an active task. The worker acknowledges it and records the interrupted attempt after cancellation of in-flight work or detection of an expired lease. An action already committed before a stop request remains in the output history. Terminal tasks remain immutable. Eligible manual retries create linked successor tasks.

`tasks` stores status, the immutable inference selection, limits, plan version, progress and queue lease. `task_attempts` stores inputs, the dependency IDs confirmed at attempt start, outcomes, timing and usage. `task_approvals` records actions and decisions. `task_events` records the ordered history. Owner-scoped composite references and unique indexes enforce consistency. Worker claims use row locks and skip existing locks. Checkpoints are fenced by a per-claim token and lease expiry.

The planner can use structured inference outputs when the adapter advertises support. Every plan is validated locally against the workflow contract and shared registry. The worker runs one dependency-ready step per lease, with committed outputs as input. Model steps have no direct tool calls. Assembly selects recorded outputs. The limit table below applies to durable tasks independently of the chat agent loop.

| Durable task budget | Default |
| --- | --- |
| Planning attempts | 2 |
| Plan steps | 12 |
| Model attempts, including planning | 10 |
| Tool attempts | 12 |
| Attempts per workflow step | 3 |
| Step timeout | 20 s, subject to active budget and configured provider or tool caps |
| Total active execution | 120 s across claims, excluding queue, backoff and approval waits |
| Output bound | 160,000 UTF-8 JSON bytes per step, with narrower bounds for plans, inference text and notes |
| Backoff | 0.5 s base, 8 s cap, up to 25% added jitter |
| Worker | 2 slots, 15 s leases, 0.25 s idle polling via `TASK_WORKERS`, `TASK_LEASE_SECONDS`, `TASK_POLL_SECONDS` |

The task registry adds `search_notes` and `get_note`, both owner-scoped read operations, and `create_note`. Search matches a literal title or body substring and returns at most 20 results. A local mutation awaits exact, version-bound approval. The note, approval consumption and step checkpoint commit in one transaction. Attempts against unapproved or altered action inputs cannot produce a note.

Task telemetry includes persisted queue wait per claim, planning and step latency, model/tool attempts, token counts where reported, retry scheduling, approval waiting time, worker recovery and error categories. The API exposes timestamps for wall-clock lifecycle duration and the task’s active budget used. For abandoned work, budget accounting charges the time from claim through lease expiry. That interval is distinct from measured step latency. A crash leaves unmeasured request latency and usage unknown. The workstation polls the API and renders persisted state, including actual completed step counts.

See [ADR 0007](decisions/0007-postgresql-task-queue.md), [ADR 0008](decisions/0008-task-checkpoints-and-approvals.md), and [ADR 0009](decisions/0009-task-credential-recovery.md) for delivery limits, approvals and credential resolution.

## Unified traces and evaluation

The version 1 trace contract projects chat audit rows and durable task attempts and events into the same owner-scoped timeline. Run IDs are also stable trace IDs. Model requests, tools and permission decisions have parent links. Task events include plan correction, approval decisions, retries, worker recovery and committed checkpoints. The trace reader uses one PostgreSQL repeatable-read snapshot for each detailed projection. The existing transactions remain the source for execution, effects and audit state.

Cost estimates use an explicit per-provider and per-model USD rate and are written with the attempt. Both token counts must be present. Missing historical measurements carry null values. For durable work, request timing starts after gateway preparation and includes local response parsing. Workflow wall time includes queue and approval waits. The task budget continues to account for active execution separately.

The planner stores the normalized validation category and a digest of a bounded, sanitized proposal. Its next claim can add fixed, actionable feedback to the system instructions. The same registry, validation rules, permissions and budgets govern the revised plan. The attempt remains visible when a lease is lost. Validation, correction and recovery use the existing fenced queue and checkpoint transactions.

The evaluation CLI drives the real API and worker against synthetic state in temporary PostgreSQL schemas. Deterministic checks cover outputs, tool arguments, permission responses, state changes, approval receipts, replay decisions and preserved checkpoints. Replay substitutes ordered model responses and successful read-only tool results at their boundaries. It checks request fingerprints and deterministic decisions while using fresh synthetic approvals for isolated database-local effects. The normal API has no endpoint to load fixtures or enable faults.

Published reports are owner-scoped PostgreSQL records. The comparison service checks case cohort and fixture fingerprints and reports unavailable measurements as null. The workstation reads both persisted execution traces and evaluation reports.

## Security boundary

- Local development services bind loopback on the host. CORS and origin checking limit browser access to configured local origins, and trusted host validation restricts API host names. The API has no authentication. Anyone with local network/process access to those interfaces may act as the fixed local user.
- Registered tools implement least privilege. Chat has read-only permissions. The task policy admits a scoped local note mutation only with a matching persisted human approval.
- Every provider output and tool result is untrusted. Structured validation, finite budgets and allowlisting constrain execution. React renders messages as text.
- Credentials reside in server environment variables or in process memory for the single local profile. Settings responses expose the credential source. Current configured secrets and common key patterns are redacted from messages, tool arguments and outputs, and error details. SQLAlchemy hides bound parameter values. BYOK clients use fixed official endpoints.
- Tool arguments, results and conversation messages are plaintext in the local database. Cloud BYOK sends conversation context and tool results to the selected provider. Ollama traffic is restricted to local endpoint forms and uses no proxy or redirect. Authentication, encryption at rest, retention controls, robust request rate limits and full threat modeling are future work.
- No model-selected shell, browser, arbitrary network or code execution interface is registered.

## Dependency and development decisions

Python 3.12, FastAPI with Pydantic v2, SQLAlchemy 2 with psycopg 3, Alembic and PostgreSQL 16 provide schema and transaction semantics. Next.js 15.5, React 19, TypeScript and Tailwind v4 provide the UI. Dependencies are explicitly pinned and transitive versions are locked. Docker Compose starts PostgreSQL with a health check, then starts the migrated API and browser frontend. Ollama is optional on both paths. Offline CI runs the same provider conformance cases against transport fixtures, with dedicated PostgreSQL integration tests and an independent Compose smoke job. The native path uses the same commands and lockfiles.

Official references: [FastAPI](https://fastapi.tiangolo.com/tutorial/testing/), [Pydantic strict validation](https://docs.pydantic.dev/latest/concepts/strict_mode/), [SQLAlchemy asyncio](https://docs.sqlalchemy.org/en/20/orm/extensions/asyncio.html), [psycopg dialect](https://docs.sqlalchemy.org/en/20/dialects/postgresql.html), [Alembic](https://alembic.sqlalchemy.org/en/latest/tutorial.html), [Next.js](https://nextjs.org/docs/app/getting-started/installation), [Tailwind](https://tailwindcss.com/docs/installation/framework-guides/nextjs), [Compose startup ordering](https://docs.docker.com/compose/how-tos/startup-order/), [uv locking](https://docs.astral.sh/uv/concepts/projects/sync/).
