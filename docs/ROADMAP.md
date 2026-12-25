# Roadmap

| Milestone | Objective | Status |
| --- | --- | --- |
| M0 | Project definition and architecture decisions | Documented |
| M1 | Core foundation, provider abstraction, basic agent execution | Implemented; native verification passed |
| M2 | Universal inference gateway, runtime settings, and execution telemetry | Implemented. See [M02 verification](milestones/M02.md). |
| M3 | Durable task execution and approval workflows | Implemented. See [M03 verification](milestones/M03.md). |
| M4 | Persistent personal memory and context engineering | Planned |
| M5 | External integrations and MCP | Planned |
| M6 | Proactive intelligence and autonomous responsibilities | Planned |
| M7 | Complete intelligence workstation interface | Planned |
| M8 | Evaluation, security hardening and open-source v1.0 release | Planned |
| M9 | Managed cloud deployment and subscriptions | Planned |

## Milestone boundaries

- **M0:** Define the modular monolith, common inference interface, execution policy, persistence and security principles.
- **M1:** Local single-user development setup, deterministic mock and OpenAI BYOK, bounded tool execution, audit records, migrations, conversation workstation and offline tests.
- **M2:** Support mock, OpenAI, Anthropic Claude, Google Gemini, and Ollama in the shared runtime. Add persistent non-secret preferences, in-memory BYOK settings, execution telemetry, and offline provider conformance. Track live verification separately.
- **M3:** Durable jobs, deterministic workflows, resumable execution, idempotency, sequential task planning, scoped note tools, and explicit approvals.
- **M4:** Improve context selection and persistent personal memory with provenance and user controls.
- **M5:** Connect least-privilege external applications and MCP tools with validated schemas and auditable access.
- **M6:** Scheduled triggers, app events, ongoing responsibilities, context-driven opportunity detection, proactive suggestions and permission-aware execution.
- **M7:** Expand the workstation into a unified interface for tasks, memory, integrations, permissions, and useful proactive information.
- **M8:** Evaluate reliability, security and usability. Harden authentication, isolation, permissions, secret handling and abuse resistance before the open-source v1.0 release.
- **M9:** Add managed GPT-6 Luna (`gpt-6-luna`) through tmkAI Cloud, deployment operations, subscriptions, billing and managed limits.

All future milestones depend on explicit evaluation of the preceding foundation.
