# ADR 0005 — Local single-user development

**Status:** Accepted (M0)

Use one fixed local profile, loopback service bindings, local-origin browser checks, environment credentials and deterministic mock inference. Keep secrets server-side and normalize errors before they reach API clients.

This gives developers an inexpensive, reproducible vertical slice. The local process and database remain trusted infrastructure. Public exposure requires authentication, user isolation, stronger permission controls and security hardening in subsequent milestones.
