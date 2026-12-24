"""Opt-in transport smoke tests. No provider is contacted during a default test run."""

import os

import pytest
from tmk_core.gateway import DEFAULT_PROVIDERS, Gateway, Selection
from tmk_core.inference import Message
from tmk_core.ollama import OLLAMA_ENDPOINT, OLLAMA_MODEL

pytestmark = pytest.mark.live


@pytest.mark.parametrize("name", ["anthropic", "gemini", "ollama"])
async def test_live_provider(name):
    spec = DEFAULT_PROVIDERS[name]
    prefix = name.upper()
    model = os.environ.get(f"{prefix}_SMOKE_MODEL")
    if os.environ.get(f"RUN_{prefix}_SMOKE") != "1" or not model:
        pytest.skip("Set the provider-specific smoke opt-in and model")
    key = os.environ.get(spec.credential_env, "") if spec.credential_env else ""
    if spec.credential_env and not key:
        pytest.skip("Export the provider API key to opt in")
    endpoint = os.environ.get("OLLAMA_ENDPOINT", OLLAMA_ENDPOINT) if name == "ollama" else ""
    gateway = Gateway()
    selection = Selection(name, model, 120 if endpoint else 20, key, endpoint)
    try:
        async with gateway.lease(selection) as provider:
            if name == "ollama":
                installed = await provider.discover()
                if model not in installed:
                    pytest.skip("The explicitly selected local tag is not installed")
                provider = provider.with_capabilities(await provider.check(installed))
            else:
                await provider.check()
            result = await provider.complete(
                [
                    Message(
                        role="user",
                        content="What is the capital of France? Answer in one sentence.",
                    )
                ],
                [],
            )
            assert result.message.content and not result.refusal
    finally:
        await gateway.close()


async def test_live_ollama_qwen_structured_output():
    if os.environ.get("RUN_OLLAMA_QWEN_SMOKE") != "1":
        pytest.skip("Set RUN_OLLAMA_QWEN_SMOKE=1 to test the installed Qwen model")
    gateway = Gateway()
    endpoint = os.environ.get("OLLAMA_ENDPOINT", OLLAMA_ENDPOINT)
    try:
        async with gateway.lease(
            Selection("ollama", OLLAMA_MODEL, 120, endpoint=endpoint)
        ) as local:
            installed = await local.discover()
            if OLLAMA_MODEL not in installed:
                pytest.skip(f"{OLLAMA_MODEL} is not installed")
            provider = local.with_capabilities(await local.check(installed))
            result = await provider.complete(
                [Message(role="user", content="Set the answer property to the integer 5.")],
                [],
                output_schema={
                    "type": "object",
                    "properties": {"answer": {"type": "integer"}},
                    "required": ["answer"],
                },
            )
            assert result.structured == {"answer": 5}
    finally:
        await gateway.close()
