"""Local Ollama chat, installed-model discovery and capability inspection."""

import json
import re
from copy import copy
from ipaddress import ip_address, ip_network
from urllib.parse import urlsplit
from uuid import uuid4

import httpx

from tmk_core.adapter_support import (
    check_request,
    complete_response,
    incomplete,
    malformed,
    request_json,
    usage_counts,
)
from tmk_core.inference import Capabilities, Message, ProviderError, ToolCall

OLLAMA_MODEL = "qwen3.5:4b"
OLLAMA_ENDPOINT = "http://127.0.0.1:11434"
# Ollama's show API does not advertise schema constraints as a separate capability.
SCHEMA_MODELS = frozenset({OLLAMA_MODEL, "llama3.2:latest", "llama3.2:3b", "llama3.2:1b"})
PRIVATE_SUBNETS = tuple(
    ip_network(network) for network in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "fc00::/7")
)


def local_endpoint(value: str) -> str:
    try:
        url = urlsplit(value)
        host, port = url.hostname, url.port
        if (
            url.scheme not in {"http", "https"}
            or port == 0
            or not host
            or url.username is not None
            or url.password is not None
            or url.path not in ("", "/")
            or "?" in value
            or "#" in value
            or any(c.isspace() for c in value)
        ):
            raise ValueError
        if host not in {"localhost", "host.docker.internal"}:
            address = ip_address(host)
            if not (address.is_loopback or any(address in network for network in PRIVATE_SUBNETS)):
                raise ValueError
        authority = f"[{host}]" if ":" in host else host
        return (
            f"{url.scheme}://{authority}:{port}"
            if port is not None
            else f"{url.scheme}://{authority}"
        )
    except ValueError:
        raise ProviderError(
            "invalid_configuration",
            "Use an Ollama URL on loopback, a private IP, or host.docker.internal.",
        ) from None


def local_model(model: str) -> bool:
    tag = model.rsplit("/", 1)[-1]
    return tag != "cloud" and not tag.endswith(("-cloud", ":cloud"))


def canonical_model(model: str) -> str:
    return model if ":" in model.rsplit("/", 1)[-1] else f"{model}:latest"


class OllamaProvider:
    name = "ollama"

    def __init__(self, model: str, endpoint: str, timeout: float, client=None):
        if not local_model(model):
            raise ProviderError("unsupported", "Select an installed local Ollama model.")
        self.model = model
        self.capabilities = Capabilities(text=False)
        self.client = client or httpx.AsyncClient(
            base_url=local_endpoint(endpoint),
            timeout=timeout,
            follow_redirects=False,
            trust_env=False,
        )

    async def close(self):
        await self.client.aclose()

    async def discover(self):
        try:
            data = await request_json(self.client, "GET", "/api/tags", "Ollama")
        except ProviderError as exc:
            if exc.code == "model_unavailable":
                raise ProviderError(
                    "provider_unavailable", "The endpoint does not expose Ollama's model list."
                ) from None
            raise
        if not isinstance(data.get("models"), list):
            raise malformed()
        return sorted(
            {
                model["name"]
                for model in data["models"]
                if isinstance(model, dict)
                and isinstance(model.get("name"), str)
                and local_model(model["name"])
                and not model.get("remote_model")
                and not model.get("remote_host")
                and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,149}", model["name"])
            }
        )

    async def check(self, installed=None):
        available = await self.discover() if installed is None else installed
        if canonical_model(self.model) not in available:
            raise ProviderError(
                "model_unavailable", "The selected model is not installed on Ollama."
            )
        data = await request_json(
            self.client, "POST", "/api/show", "Ollama", json={"model": self.model}
        )
        if data.get("remote_model") or data.get("remote_host"):
            raise ProviderError("unsupported", "Select an installed local Ollama model.")
        features = data.get("capabilities")
        if not isinstance(features, list) or any(
            not isinstance(feature, str) for feature in features
        ):
            raise malformed()
        if "completion" not in features:
            raise ProviderError(
                "unsupported", "The selected Ollama model does not offer text generation."
            )
        info = data.get("model_info") or {}
        arch = info.get("general.architecture") if isinstance(info, dict) else None
        context = info.get(f"{arch}.context_length") if isinstance(arch, str) else None
        return Capabilities(
            tools="tools" in features,
            vision="vision" in features,
            streaming=True,
            structured_outputs=canonical_model(self.model) in SCHEMA_MODELS,
            context_window=context if type(context) is int and context > 0 else None,
        )

    async def prepare(self):
        return self.with_capabilities(await self.check())

    def with_capabilities(self, capabilities):
        bound = copy(self)
        bound.capabilities = capabilities
        return bound

    @staticmethod
    def _messages(messages):
        turns = []
        for message in messages:
            if message.role == "tool":
                if message.result is None:
                    raise ProviderError("invalid_message", "Missing tool result.")
                turns.append(
                    {
                        "role": "tool",
                        "tool_name": message.result.name,
                        "content": message.result.model_dump_json(),
                    }
                )
            elif message.adapter_state is not None:
                turns.append(message.adapter_state)
            else:
                turn = {"role": message.role, "content": message.content}
                if message.calls:
                    turn["tool_calls"] = [
                        {
                            "type": "function",
                            "function": {
                                "name": call.name,
                                "arguments": json.loads(call.arguments),
                            },
                        }
                        for call in message.calls
                    ]
                turns.append(turn)
        return turns

    async def complete(self, messages, tools, *, output_schema=None):
        check_request(self.capabilities, tools, output_schema)
        try:
            turns = self._messages(messages)
        except (TypeError, ValueError):
            raise ProviderError("invalid_message", "Invalid conversation history.") from None
        body = {
            "model": self.model,
            "messages": turns,
            "stream": False,
            "options": {"num_predict": 2048},
        }
        if canonical_model(self.model) == OLLAMA_MODEL:
            body["think"] = False
        if tools:
            body["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.input_schema,
                    },
                }
                for t in tools
            ]
        if output_schema is not None:
            body["format"] = output_schema
        data = await request_json(self.client, "POST", "/api/chat", "Ollama", json=body)
        try:
            return self._response(data, output_schema)
        except (AttributeError, KeyError, TypeError, ValueError):
            raise malformed() from None

    @staticmethod
    def _response(data, output_schema):
        usage = usage_counts(data.get("prompt_eval_count"), data.get("eval_count"))
        if type(data.get("done")) is not bool:
            raise malformed(usage)
        if not data["done"] or data.get("done_reason") not in (None, "stop"):
            raise incomplete(usage)
        turn = data["message"]
        if turn["role"] != "assistant":
            raise malformed(usage)
        calls = [
            ToolCall(
                id=uuid4().hex,
                name=call["function"]["name"],
                arguments=json.dumps(call["function"]["arguments"]),
            )
            for call in turn.get("tool_calls") or []
        ]
        message = Message(
            role="assistant", content=turn["content"], calls=calls, adapter_state=turn
        )
        return complete_response(message, usage, output_schema)
