from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict
from tmk_core.ollama import OLLAMA_ENDPOINT
from tmk_core.runtime import Limits
from tmk_core.tracing import Price


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", hide_input_in_errors=True)
    database_url: SecretStr = SecretStr("postgresql+psycopg://tmkai:tmkai@127.0.0.1:5432/tmkai")
    provider: str = "mock"
    model: str = Field("", max_length=150)
    openai_api_key: SecretStr = SecretStr("")
    anthropic_api_key: SecretStr = SecretStr("")
    gemini_api_key: SecretStr = SecretStr("")
    ollama_endpoint: str = OLLAMA_ENDPOINT
    frontend_origins: str = "http://localhost:3000,http://127.0.0.1:3000"
    max_steps: int = Field(6, ge=1, le=30)
    max_tool_calls: int = Field(8, ge=1, le=50)
    execution_deadline: float = Field(60, gt=0, le=300)
    tool_timeout: float = Field(5, gt=0, le=60)
    provider_timeout: float = Field(20, gt=0, le=120)
    ollama_timeout: float = Field(120, gt=0, le=600)
    ollama_execution_deadline: float = Field(240, gt=0, le=1200)

    inference_prices: dict[str, dict[str, Price]] = Field(default_factory=dict)

    def price(self, provider: str, model: str):
        return self.inference_prices.get(provider, {}).get(model)

    task_workers: int = Field(2, ge=1, le=8)
    task_lease_seconds: float = Field(15, ge=1, le=120)
    task_poll_seconds: float = Field(0.25, ge=0.05, le=10)

    def limits(self, *, local: bool = False) -> Limits:
        return Limits(
            self.max_steps,
            self.max_tool_calls,
            self.ollama_execution_deadline if local else self.execution_deadline,
            self.tool_timeout,
            self.ollama_timeout if local else self.provider_timeout,
        )
