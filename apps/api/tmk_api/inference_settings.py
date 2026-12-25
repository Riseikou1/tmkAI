"""Local-profile inference preferences and ephemeral credentials."""

import asyncio
import re
from dataclasses import asdict
from typing import Self
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.engine import make_url
from tmk_core.gateway import Gateway, Selection
from tmk_core.inference import ProviderError
from tmk_core.ollama import local_endpoint, local_model
from tmk_core.security import Redactor

from tmk_api.config import Settings
from tmk_api.db import LOCAL_USER_ID
from tmk_api.models import AppSetting

MODEL_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,149}")


class PreferenceInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)
    provider: str = Field(min_length=1, max_length=30)
    model: str = Field(min_length=1, max_length=150)
    endpoint: str | None = Field(default=None, max_length=250)
    api_key: SecretStr | None = Field(default=None, min_length=1, max_length=512)
    clear_session_key: bool = False

    @model_validator(mode="after")
    def key_rules(self) -> Self:
        if self.api_key is not None and (
            self.clear_session_key or not re.fullmatch(r"[!-~]+", self.api_key.get_secret_value())
        ):
            raise ValueError("Invalid API key input.")
        return self


class InferenceSettings:
    def __init__(self, settings: Settings, gateway: Gateway):
        self.settings = settings
        self.gateway = gateway
        self.session_keys: dict[str, str] = {}
        self.session_bindings: dict[str, UUID] = {}
        self.environment_keys = {
            name: getattr(settings, spec.credential_env.lower(), SecretStr("")).get_secret_value()
            for name, spec in gateway.definitions.items()
            if spec.credential_env
        }
        self.provider = settings.provider
        self.models = {name: spec.default_model for name, spec in gateway.definitions.items()}
        self.endpoint = local_endpoint(settings.ollama_endpoint)
        default_model = settings.model or self.models.get(self.provider)
        self._validate_identity(self.provider, default_model)
        self.models[self.provider] = default_model
        self.last_check = None
        self._writes = asyncio.Lock()

    def _validate_identity(self, provider, model, extra_secret=""):
        definition = self.gateway.definition(provider)
        if (
            not model
            or not MODEL_ID.fullmatch(model)
            or ".." in model
            or model.endswith("/")
            or "//" in model
            or (definition.mode != "local" and ":" in model)
            or (definition.mode not in {"local"} and "/" in model and provider != "gemini")
            or self.redactor(extra_secret).text(model) != model
        ):
            raise ProviderError("invalid_configuration", "Enter a valid model identifier.")
        if definition.mode == "mock" and model != definition.default_model:
            raise ProviderError("invalid_configuration", "The mock provider requires mock-v1.")
        if definition.mode == "local" and not local_model(model):
            raise ProviderError("unsupported", "Select an installed local Ollama model.")

    def restore(self, value):
        if not value:
            return
        selection = value["provider"]
        models = value["models"]
        for provider, model in models.items():
            self._validate_identity(provider, model)
        self.gateway.definition(selection)
        self.provider = selection
        self.models.update(models)
        self.endpoint = local_endpoint(value["endpoint"])

    def selection(self, draft: PreferenceInput | None = None) -> Selection:
        provider = draft.provider if draft else self.provider
        model = draft.model if draft else self.models[provider]
        spec = self.gateway.definition(provider)
        key = self._key(provider)
        endpoint = self.endpoint if spec.mode == "local" else ""
        if draft:
            supplied = draft.api_key.get_secret_value() if draft.api_key is not None else ""
            self._validate_identity(provider, model, supplied)
            if (supplied or draft.clear_session_key) and not spec.credential_env:
                raise ProviderError(
                    "invalid_configuration", "This provider does not use an API key."
                )
            if draft.clear_session_key:
                key = self.environment_keys.get(provider, "")
            if supplied:
                key = supplied
            if draft.endpoint is not None:
                if spec.mode != "local":
                    raise ProviderError(
                        "invalid_configuration", "Only local inference uses an endpoint."
                    )
                if self.redactor(supplied).text(draft.endpoint) != draft.endpoint:
                    raise ProviderError(
                        "invalid_configuration", "The Ollama endpoint must not contain credentials."
                    )
                endpoint = local_endpoint(draft.endpoint)
        limits = self.settings.limits(local=spec.mode == "local")
        return Selection(provider, model, limits.provider_timeout, key, endpoint)

    def _key(self, provider):
        return self.session_keys.get(provider, self.environment_keys.get(provider, ""))

    def redactor(self, *additional):
        database_url = self.settings.database_url.get_secret_value()
        password = make_url(database_url).password or ""
        return Redactor(
            [
                database_url,
                password,
                *self.environment_keys.values(),
                *self.session_keys.values(),
                *additional,
            ],
            current_secrets=lambda: self.session_keys.values(),
        )

    def view(self):
        selection = self.selection()
        spec = self.gateway.definition(selection.provider)
        status = self.last_check[1] if self.last_check and self.last_check[0] == selection else None
        if status is None:
            status = {
                "status": "ready"
                if spec.mode == "mock"
                else "missing_key"
                if spec.credential_env and not selection.api_key
                else "unchecked",
                "capabilities": spec.capabilities(selection.model),
                "message": None,
                "error_code": None,
                "models": [],
            }
        return {
            "provider": selection.provider,
            "model": selection.model,
            "capabilities": status["capabilities"],
            "connection": status,
            "endpoint": self.endpoint,
            "limits": asdict(self.settings.limits(local=spec.mode == "local")),
            "providers": [
                {
                    "id": name,
                    "label": item.label,
                    "mode": item.mode,
                    "selected_model": self.models[name],
                    "default_model": item.default_model,
                    "models": item.models,
                    "credential_source": "session"
                    if name in self.session_keys
                    else "environment"
                    if self.environment_keys.get(name)
                    else None,
                }
                for name, item in self.gateway.definitions.items()
            ],
        }

    async def save(self, sessions, draft: PreferenceInput):
        async with self._writes:
            selection = self.selection(draft)
            provider = selection.provider
            models = {**self.models, provider: selection.model}
            endpoint = selection.endpoint or self.endpoint
            value = {"provider": provider, "models": models, "endpoint": endpoint}
            old_key = self._key(provider)
            old_model = self.models[provider]
            old_endpoint = self.endpoint
            async with sessions.begin() as session:
                statement = insert(AppSetting).values(
                    owner_id=LOCAL_USER_ID, key="inference_v2", value=value
                )
                await session.execute(
                    statement.on_conflict_do_update(
                        index_elements=[AppSetting.owner_id, AppSetting.key], set_={"value": value}
                    )
                )
            self.provider, self.models, self.endpoint = provider, models, endpoint
            if draft.clear_session_key:
                self.session_keys.pop(provider, None)
                self.session_bindings.pop(provider, None)
            if draft.api_key is not None:
                if self.session_keys.get(provider) != selection.api_key:
                    self.session_bindings[provider] = uuid4()
                self.session_keys[provider] = selection.api_key
            if (
                old_key != selection.api_key
                or old_model != selection.model
                or selection.endpoint
                and old_endpoint != endpoint
            ):
                self.last_check = None
                await self.gateway.invalidate(provider)
            return self.view()

    async def check(self, draft: PreferenceInput, *, discover=False):
        selection = self.selection(draft)
        spec = self.gateway.definition(selection.provider)
        if discover and spec.mode != "local":
            raise ProviderError("unsupported", "Installed model discovery is available for Ollama.")
        capabilities = spec.capabilities(selection.model)
        models = []
        status, code, message = "ready", None, None
        try:
            async with asyncio.timeout(8):
                # Draft connection settings never occupy the reusable client slot.
                temporary = selection != self.selection()
                async with self.gateway.lease(selection, temporary=temporary) as provider:
                    capabilities, models, error = await self.gateway.probe(
                        provider, discover=discover
                    )
                    if error is not None:
                        raise error
        except TimeoutError:
            status, code, message = "unavailable", "provider_timeout", "Connection check timed out."
        except ProviderError as exc:
            status = (
                "missing_key" if spec.credential_env and not selection.api_key else "unavailable"
            )
            code, message = exc.code, str(exc)
        redact = self.redactor(selection.api_key)
        result = {
            "status": status,
            "error_code": code,
            "message": message,
            "capabilities": capabilities,
            "models": [model for model in models if redact.text(model) == model],
        }
        if not discover and selection == self.selection():
            self.last_check = selection, result
        return result
