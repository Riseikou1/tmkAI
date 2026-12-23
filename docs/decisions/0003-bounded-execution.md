# ADR 0003 — Bounded read-only agent execution

**Status:** Accepted (M0)

Use a small async execution loop, typed registry, deterministic permission check, bounded deadlines and explicit audit callbacks. The first runtime executes registered read-only tools and will later support deterministic workflow routing and more complex planning.

The limited tool surface enables meaningful offline tests and safe failure handling. Verification in M1 covers schema validity, permission policy and recorded tool results. Arbitrary code execution and consequential operations require separate security and authorization design.
