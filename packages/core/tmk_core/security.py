import json
import re
from collections.abc import Callable, Iterable
from typing import Any

KEY_PATTERNS = re.compile(r"\b(?:sk-[A-Za-z0-9_-]{12,}|AIza[A-Za-z0-9_-]{35})\b")


class Redactor:
    def __init__(
        self, secrets: list[str], current_secrets: Callable[[], Iterable[str]] = lambda: ()
    ):
        self.secrets = [secret for secret in secrets if secret]
        self.current_secrets = current_secrets

    def text(self, value: str) -> str:
        value = value.encode("utf-8", errors="replace").decode("utf-8").replace("\x00", "�")
        for secret in sorted(
            set(self.secrets).union(self.current_secrets()), key=len, reverse=True
        ):
            if secret:
                value = value.replace(secret, "[REDACTED]")
        return KEY_PATTERNS.sub("[REDACTED]", value)

    def arguments(self, value: str) -> str:
        try:
            parsed = json.loads(value)
            filtered = self.data(parsed)
            if filtered != parsed:
                return json.dumps(filtered, ensure_ascii=True)
        except (ValueError, RecursionError):
            pass
        return self.text(value)

    def data(self, value: Any) -> Any:
        if isinstance(value, str):
            return self.text(value)
        if isinstance(value, list):
            return [self.data(item) for item in value]
        if isinstance(value, dict):
            return {
                self.text(key): self.arguments(item)
                if key == "arguments" and isinstance(item, str)
                else self.data(item)
                for key, item in value.items()
            }
        return value
