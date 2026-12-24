# ADR 0006 — Runtime inference gateway

**Status:** Accepted (M2). Extends [ADR 0002](0002-inference-contract.md) and [ADR 0005](0005-local-development.md).

## Provider lifecycle and capabilities

The reusable core owns an async gateway, a registry of provider descriptions and factories, and leases for client reuse and retirement. The application snapshots the selected provider, model, endpoint, and credential when a run starts. A settings change affects subsequent runs. Retired clients remain open while active runs hold leases. Cloud metadata checks and local discovery run on demand, with bounded time and safe error categories. Failed inference stays with its selected provider.

The model catalog records verified text, tool, structured output, vision, streaming, and context metadata where available. Unknown cloud models are treated as text-only. The Ollama adapter inspects the installed model and enables structured output for an explicit set of local models. Provider-specific continuation state lives within one run. Persisted conversation history contains visible turns and separate tool audits.

## Settings, credentials, and local inference

Persist the active provider, each provider's model choice, and the local endpoint under the owner-scoped M2 settings key. Environment values initialize preferences before the first workstation save. Keep workstation BYOK keys in process memory, with the configured environment key as the recovery path after restart or explicit clearing. Keep configuration and inference endpoints within the localhost workstation boundary.

Ollama is an optional existing service reached through its documented REST API. The client limits configured endpoints to loopback, private addresses, or the Docker host name and disables proxies and redirects. The adapter inspects installed tags before inference and refuses cloud tags. Official cloud providers use fixed service endpoints. For cloud services, **Test connection** queries model metadata using the selected credential.

## Telemetry and verification

Extend the existing run and usage records with monotonic latency, per-request status and known token counts. Record model attempts before calling providers and keep the existing tool audit transaction boundaries. Report missing measurements as null. Historical data remains readable across the telemetry migration.

Run a common provider suite through HTTP fixtures and SDK mock transports. This verifies wire behavior, error normalization, capabilities, and shared tool permissions with offline CI. Keep live checks explicitly opt-in so the default test suite requires only the project's development tools and PostgreSQL.
