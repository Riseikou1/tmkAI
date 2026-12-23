from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from tmk_core.runtime import Limits
from tmk_core.security import Redactor


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    database_url: SecretStr = SecretStr("postgresql+psycopg://tmkai:tmkai@127.0.0.1:5432/tmkai")
    provider: Literal["mock", "openai"] = "mock"
    model: str = Field("", max_length=150)
    openai_api_key: SecretStr = SecretStr("")
    frontend_origins: str = "http://localhost:3000,http://127.0.0.1:3000"
    max_steps: int = Field(6, ge=1, le=30)
    max_tool_calls: int = Field(8, ge=1, le=50)
    execution_deadline: float = Field(60, gt=0, le=300)
    tool_timeout: float = Field(5, gt=0, le=60)
    provider_timeout: float = Field(20, gt=0, le=120)

    @model_validator(mode="after")
    def check_provider(self):
        if self.provider == "openai" and (
            not self.openai_api_key.get_secret_value() or not self.model
        ):
            raise ValueError("OpenAI requires MODEL and OPENAI_API_KEY.")
        if self.provider == "mock" and self.model not in ("", "mock-v1"):
            raise ValueError("Mock provider requires model mock-v1.")
        return self

    @property
    def limits(self) -> Limits:
        return Limits(
            self.max_steps,
            self.max_tool_calls,
            self.execution_deadline,
            self.tool_timeout,
            self.provider_timeout,
        )

    @property
    def redactor(self) -> Redactor:
        from sqlalchemy.engine import make_url

        database_url = self.database_url.get_secret_value()
        password = make_url(database_url).password or ""
        return Redactor([self.openai_api_key.get_secret_value(), database_url, password])
