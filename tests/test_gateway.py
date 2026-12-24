import asyncio
from dataclasses import replace

import pytest
from tmk_core.gateway import DEFAULT_PROVIDERS, Gateway, Selection
from tmk_core.inference import ProviderError
from tmk_core.providers import MockProvider


class TrackedProvider(MockProvider):
    def __init__(self, selection):
        self.model = selection.model
        self.closed = 0

    async def close(self):
        self.closed += 1


async def test_leases_reuse_clients_and_hold_retired_clients_for_active_runs():
    created = []

    def factory(selection):
        provider = TrackedProvider(selection)
        created.append(provider)
        return provider

    gateway = Gateway({"openai": replace(DEFAULT_PROVIDERS["openai"], factory=factory)})
    old = Selection("openai", "old", 20, "old-test-key")
    new = Selection("openai", "new", 20, "new-test-key")
    async with gateway.lease(old) as active:
        async with gateway.lease(old) as same:
            assert active is same
        async with gateway.lease(new) as replacement:
            assert replacement.model == "new"
            assert active.model == "old"
            assert active.closed == 0
        async with gateway.lease(new, temporary=True) as probe:
            assert probe is not replacement
        assert probe.closed == 1
    assert active.closed == 1
    assert replacement.closed == 0
    await gateway.close()
    assert [provider.closed for provider in created] == [1, 1, 1]


async def test_gateway_validation_and_no_fallback():
    gateway = Gateway()
    for selection, code in (
        (Selection("unknown", "model", 1), "invalid_configuration"),
        (Selection("mock", "unknown", 1), "invalid_configuration"),
        (Selection("openai", "gpt-4.1-mini", 1), "provider_auth"),
    ):
        with pytest.raises(ProviderError) as exc:
            async with gateway.lease(selection):
                pytest.fail("Invalid configuration was accepted")
        assert exc.value.code == code
    await gateway.close()


async def test_retired_client_is_closed_on_cancellation():
    definition = replace(DEFAULT_PROVIDERS["mock"], factory=TrackedProvider)
    gateway = Gateway({"mock": definition})
    ready = asyncio.Future()

    async def run():
        async with gateway.lease(Selection("mock", "mock-v1", 1)) as provider:
            ready.set_result(provider)
            await asyncio.Future()

    task = asyncio.create_task(run())
    provider = await ready
    await gateway.invalidate("mock")
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert provider.closed == 1
    await gateway.close()
