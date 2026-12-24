"""Provider metadata, client factory, and process-local client leases."""

import asyncio
from collections.abc import Callable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Literal

from tmk_core.anthropic import ANTHROPIC_CAPABILITIES, AnthropicProvider
from tmk_core.gemini import GEMINI_CAPABILITIES, GeminiProvider
from tmk_core.inference import Capabilities, Provider, ProviderError
from tmk_core.ollama import OLLAMA_ENDPOINT, OLLAMA_MODEL, OllamaProvider
from tmk_core.providers import OPENAI_CAPABILITIES, MockProvider, OpenAIProvider


@dataclass(frozen=True)
class Selection:
    provider: str
    model: str
    timeout: float
    api_key: str = field(default="", repr=False)
    endpoint: str = ""


@dataclass(frozen=True)
class ProviderDefinition:
    label: str
    mode: Literal["mock", "cloud", "local"]
    default_model: str
    models: Mapping[str, Capabilities]
    factory: Callable[[Selection], Provider]
    credential_env: str | None = None
    default_endpoint: str = ""

    def capabilities(self, model: str) -> Capabilities:
        return self.models.get(model, Capabilities())


DEFAULT_PROVIDERS = {
    "mock": ProviderDefinition(
        "Deterministic mock",
        "mock",
        MockProvider.model,
        {MockProvider.model: MockProvider.capabilities},
        lambda selection: MockProvider(),
    ),
    "openai": ProviderDefinition(
        "OpenAI",
        "cloud",
        "gpt-6-luna",
        OPENAI_CAPABILITIES,
        lambda selection: OpenAIProvider(selection.model, selection.api_key, selection.timeout),
        "OPENAI_API_KEY",
    ),
    "anthropic": ProviderDefinition(
        "Anthropic Claude",
        "cloud",
        "claude-haiku-5-5",
        ANTHROPIC_CAPABILITIES,
        lambda selection: AnthropicProvider(selection.model, selection.api_key, selection.timeout),
        "ANTHROPIC_API_KEY",
    ),
    "gemini": ProviderDefinition(
        "Google Gemini",
        "cloud",
        "gemini-3.5-flash-lite",
        GEMINI_CAPABILITIES,
        lambda selection: GeminiProvider(selection.model, selection.api_key, selection.timeout),
        "GEMINI_API_KEY",
    ),
    "ollama": ProviderDefinition(
        "Ollama",
        "local",
        OLLAMA_MODEL,
        {OLLAMA_MODEL: Capabilities()},
        lambda selection: OllamaProvider(selection.model, selection.endpoint, selection.timeout),
        default_endpoint=OLLAMA_ENDPOINT,
    ),
}


@dataclass(eq=False)
class ClientLease:
    selection: Selection
    provider: Provider
    users: int = 0
    retired: bool = False


class Gateway:
    """Use within one event loop. Retired clients remain valid until the final borrower leaves."""

    def __init__(self, definitions: Mapping[str, ProviderDefinition] = DEFAULT_PROVIDERS):
        self.definitions = dict(definitions)
        self._clients: dict[str, ClientLease] = {}
        self._closed = False

    def definition(self, name: str) -> ProviderDefinition:
        if name not in self.definitions:
            raise ProviderError("invalid_configuration", "Unknown inference provider.")
        return self.definitions[name]

    def validate(self, selection: Selection):
        definition = self.definition(selection.provider)
        if definition.mode == "mock" and selection.model != definition.default_model:
            raise ProviderError("invalid_configuration", "The mock provider requires mock-v1.")
        if definition.credential_env and not selection.api_key:
            raise ProviderError("provider_auth", f"Configure an API key for {definition.label}.")

    @asynccontextmanager
    async def lease(self, selection: Selection, *, temporary: bool = False):
        if self._closed:
            raise ProviderError("provider_unavailable", "Inference is shutting down.")
        self.validate(selection)
        entry = None if temporary else self._clients.get(selection.provider)
        retired = None
        if entry is None or entry.selection != selection:
            definition = self.definition(selection.provider)
            try:
                provider = definition.factory(selection)
            except ProviderError:
                raise
            except Exception:
                raise ProviderError(
                    "invalid_configuration", f"Could not initialize {definition.label}."
                ) from None
            if entry is not None:
                entry.retired = True
                retired = entry if not entry.users else None
            entry = ClientLease(selection, provider, retired=temporary)
            if not temporary:
                self._clients[selection.provider] = entry
        entry.users += 1
        try:
            if retired is not None:
                await self._close(retired)
            yield entry.provider
        finally:
            entry.users -= 1
            if entry.retired and not entry.users:
                await self._close(entry)

    async def prepare(self, provider: Provider, request_budget: float) -> Provider:
        prepare = getattr(provider, "prepare", None)
        if prepare is None:
            return provider
        try:
            async with asyncio.timeout(min(8, request_budget)):
                return await prepare()
        except TimeoutError:
            raise ProviderError(
                "provider_timeout", "Provider connection check timed out."
            ) from None

    async def probe(self, provider: Provider, *, discover: bool = False):
        list_models = getattr(provider, "discover", None)
        if discover and list_models is None:
            raise ProviderError("unsupported", "This provider does not discover installed models.")
        models = await list_models() if list_models else []
        check = getattr(provider, "check", None)
        if discover or check is None:
            return provider.capabilities, models, None
        try:
            capabilities = await check(models) if list_models else await check()
        except ProviderError as exc:
            return provider.capabilities, models, exc
        return capabilities, models, None

    async def invalidate(self, name: str):
        entry = self._clients.pop(name, None)
        if entry is not None:
            entry.retired = True
            if not entry.users:
                await self._close(entry)

    async def close(self):
        self._closed = True
        for name in list(self._clients):
            await self.invalidate(name)

    @staticmethod
    async def _close(entry: ClientLease):
        close = getattr(entry.provider, "close", None)
        if close is not None:
            # Closing once is guaranteed by borrower counts and retirement. Let cleanup
            # finish even if the awaiting request is cancelled.
            task = asyncio.create_task(close())
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                await task
                raise
            except Exception:
                # SDK close errors may carry transport details and are never user-facing.
                pass
