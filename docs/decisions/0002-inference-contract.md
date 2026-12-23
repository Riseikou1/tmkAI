# ADR 0002 — Provider-independent inference

**Status:** Accepted (M0)

Represent messages, tool calls, results, capabilities, errors and usage in a shared typed contract. Adapters translate external wire formats. Use deterministic mock inference as the default and the official OpenAI SDK for BYOK.

The same conversation and tool model can serve managed, BYOK and local inference. Capabilities are explicit and unknown model IDs use conservative text-only behavior. This requires maintaining a capability catalog and adapter tests. Structured outputs receive local schema validation where supported.
