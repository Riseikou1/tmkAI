"""Provider-neutral inference contract. Provider state is transient within a run."""

from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field


class ToolCall(BaseModel):
    id: str
    name: str
    arguments: str


class ToolResult(BaseModel):
    call_id: str
    name: str
    ok: bool
    data: dict[str, Any]


class Message(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str = ""
    calls: list[ToolCall] = Field(default_factory=list)
    result: ToolResult | None = None
    adapter_state: Any = Field(default=None, exclude=True, repr=False)


class ToolDefinition(BaseModel):
    name: str
    description: str
    input_schema: dict[str, Any]


class Capabilities(BaseModel):
    model_config = ConfigDict(frozen=True)

    text: bool = True
    tools: bool = False
    structured_outputs: bool = False
    vision: bool = False
    streaming: bool = False
    context_window: int | None = Field(default=None, gt=0)


class Usage(BaseModel):
    input_tokens: int | None = Field(default=None, ge=0, strict=True)
    output_tokens: int | None = Field(default=None, ge=0, strict=True)


class Response(BaseModel):
    message: Message
    usage: Usage | None = None
    structured: Any = None
    refusal: str | None = None


class ProviderError(Exception):
    """A safe, normalized error. Never include raw provider error bodies."""

    def __init__(self, code: str, message: str, usage: Usage | None = None):
        super().__init__(message)
        self.code = code
        self.usage = usage


class Provider(Protocol):
    name: str
    model: str
    capabilities: Capabilities

    async def complete(
        self,
        messages: list[Message],
        tools: list[ToolDefinition],
        *,
        output_schema: dict[str, Any] | None = None,
    ) -> Response: ...
#...