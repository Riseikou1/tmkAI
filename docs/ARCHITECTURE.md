# Architecture

## Intent and boundary

tmkAI aims to become a self-hostable personal intelligence platform with persistent context, an orchestrator, predictable workflows, agentic planning, integrations, and proactive responsibilities. The first milestone implements a local conversation-to-tool vertical slice using a lightweight custom harness in a modular monolith.

## Components

```mermaid
flowchart LR
    B[Next.js workstation] -->|HTTP JSON| A[FastAPI transport]
    A --> S[Conversation service]
    S --> D[(PostgreSQL)]
    S --> R[Bounded agent]
    R --> P[Provider contract]
    P --> M[Deterministic mock]
    P --> O[OpenAI Responses adapter]
    R --> T[Tool registry and permission policy]
    T --> C[Clock and arithmetic]
    T --> N[Owner-scoped note reader]
    N --> D
    R --> E[Run observer]
    E --> D
```

- **Transport** defines HTTP request and response types, handles validation, local-origin access and safe errors. Core execution does not depend on HTTP.
- **Application service** establishes local identity, retrieves conversation history, records runs, manages database transactions and implements the observer and note reader.
- **Core** declares message, tool, result, capability, usage and error representations. The agent calls providers and tools through explicit interfaces. This package requires no database or web framework.
- **PostgreSQL** stores users, conversations, messages, runs, tool executions, provider usage, non-secret settings and notes. Alembic controls schema changes.
- **Workstation** loads server-backed history and settings, sends messages, polls active runs, and renders persisted tool input, output and status.

## Inference modes

| Mode | Intended provider | M1 status |
| --- | --- | --- |
| Development | Deterministic MockProvider | Implemented, default |
| BYOK | OpenAI, Anthropic Claude, Google Gemini | OpenAI Responses API implemented. Claude and Gemini planned for M2 |
| Local | Qwen3.5 4B through Ollama | Planned for M2 |
| Managed | GPT-6 Luna (`gpt-6-luna`) via tmkAI Cloud | Planned for M9 with subscriptions and billing |

Provider choice and model ID are server configuration. All providers will use the same core message, tool and persistence infrastructure.

The OpenAI adapter uses the official async SDK and the Responses API. It translates function declarations, `function_call` items and matching `function_call_output` items using their call IDs. Within a run it replays response output items, including encrypted reasoning when supplied, with `store=False`. The persisted transcript contains visible user and assistant text plus separate tool audits. Structured outputs are available through the internal API for documented capable models, with strict schema requests and local JSON Schema validation. Refusals and incomplete responses are handled explicitly. The mock reports no structured-output support or token counts.

The adapter requests no reasoning effort for the verified GPT-5.4 mini and GPT-6 Luna entries to keep demonstration requests within the output budget. SDK retries are disabled so the harness controls time and attempts. Provider calls are cancellable async operations. Authentication, rate-limit, timeout, API and incomplete-response errors produce normalized messages. Unknown models have conservative text-only capabilities. Current capability entries include GPT-5.4 mini and GPT-6 Luna, plus earlier GPT-4.1 and GPT-4o variants where still available.

References: [OpenAI function calling](https://developers.openai.com/api/docs/guides/function-calling), [Structured outputs](https://developers.openai.com/api/docs/guides/structured-outputs), [reasoning continuity](https://developers.openai.com/api/docs/guides/reasoning), [OpenAI Python SDK](https://github.com/openai/openai-python), [GPT-5.4 mini](https://developers.openai.com/api/docs/models/gpt-5.4-mini), [GPT-6 Luna](https://developers.openai.com/api/docs/models/gpt-6-luna).

## Runtime

1. Lock the selected owner-scoped conversation row and reject a simultaneous run. Persist the user message and a running record in one transaction.
2. Load the most recent 40 prior messages and append the request.
3. Select registered tools whose required permissions are granted by the local policy and whose side-effect classification is read-only.
4. Request an assistant response under the provider timeout. Persist known token usage or null counts.
5. For each call, record its requested name and arguments, resolve the registry identifier, validate the input schema and enforce permissions.
6. Execute the registered async handler under its time budget. Validate the output against its declared schema, redact credentials, and persist the outcome before returning the result to the provider.
7. Continue until the provider returns a final response or the run reaches a budget or unrecoverable error.
8. Persist final assistant text and terminal run status together. On cancellation, mark the run interrupted. On startup, mark previously running records interrupted.

Transaction boundaries are short. No database transaction is held open during model calls. A PostgreSQL partial unique index independently enforces one active run per conversation. The service is single-process, so startup interruption handling assumes one API worker. Durable leasing, retries, resumable planning, deterministic workflow routing and specialized agents follow in later milestones.

### Defaults

| Budget | Default |
| --- | --- |
| Model steps | 6 |
| Tool calls | 8 |
| Overall agent deadline | 60 s |
| Per-tool timeout | 5 s, capped further by the registered tool |
| Provider timeout | 20 s |
| OpenAI output token cap | 2048 |
| User message limit | 12,000 characters |
| Tool argument limit | 16,384 characters |

The deadline bounds the agent loop, including audit operations. Initial and final database transactions are outside that loop. A deadline or cancellation does not guarantee that a remote provider stopped processing or charging for a request.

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

No vector database, embedding retrieval, or graph memory is required for M1. Conversation history is persisted and recent history is loaded into inference. The note reader is a deliberately narrow example of retrieving existing data.

## Security boundary

- Local development services bind loopback on the host. CORS and origin checking limit browser access to configured local origins, and trusted host validation restricts API host names. The API has no authentication. Anyone with local network/process access to those interfaces may act as the fixed local user.
- Registered tools implement least privilege. A model may suggest an action; the deterministic policy controls execution. Mutating tools are denied even if a permission is present.
- Every provider output and tool result is untrusted. Structured validation, finite budgets and allowlisting constrain execution. React renders messages as text.
- Credentials reside in server environment variables. Pydantic wraps secret configuration, SQLAlchemy hides parameter values, API errors and provider errors are normalized, and configured credentials and common OpenAI key patterns are redacted from stored text and tool audits. Redaction is defense in depth and does not discover arbitrary sensitive information in user content.
- Tool arguments, results and conversation messages are plaintext in the local database. OpenAI BYOK sends conversation context and tool results to the configured external provider. Authentication, encryption at rest, scoped approval, retention controls, robust request rate limits and full threat modeling are future work.
- No model-selected shell, browser, arbitrary network or code execution interface is registered.

## Dependency and development decisions

Python 3.12, FastAPI with Pydantic v2, SQLAlchemy 2 with psycopg 3, Alembic and PostgreSQL 16 provide schema and transaction semantics. Next.js 15.5, React 19, TypeScript and Tailwind v4 provide the UI. Dependencies are explicitly pinned and transitive versions are locked. Docker Compose starts PostgreSQL with a health check, then starts the migrated API and browser frontend. The native path uses the same commands and lockfiles.

Official references: [FastAPI](https://fastapi.tiangolo.com/tutorial/testing/), [Pydantic strict validation](https://docs.pydantic.dev/latest/concepts/strict_mode/), [SQLAlchemy asyncio](https://docs.sqlalchemy.org/en/20/orm/extensions/asyncio.html), [psycopg dialect](https://docs.sqlalchemy.org/en/20/dialects/postgresql.html), [Alembic](https://alembic.sqlalchemy.org/en/latest/tutorial.html), [Next.js](https://nextjs.org/docs/app/getting-started/installation), [Tailwind](https://tailwindcss.com/docs/installation/framework-guides/nextjs), [Compose startup ordering](https://docs.docker.com/compose/how-tos/startup-order/), [uv locking](https://docs.astral.sh/uv/concepts/projects/sync/).
