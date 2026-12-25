"""Resolve immutable task identity without persisting or silently replacing credentials."""

from tmk_core.gateway import Selection

from tmk_api.inference_settings import InferenceSettings
from tmk_api.tasks.models import Task


class TaskCredentials:
    def __init__(self, inference: InferenceSettings):
        self.inference = inference

    def snapshot(self):
        selection = self.inference.selection()
        spec = self.inference.gateway.definition(selection.provider)
        binding = self.inference.session_bindings.get(selection.provider)
        if not spec.credential_env:
            source = "none"
        elif binding is None and self.inference.environment_keys.get(selection.provider):
            source = "environment"
        else:
            source = "session"
        return {
            "provider": selection.provider,
            "model": selection.model,
            "endpoint": selection.endpoint,
            "credential_source": source,
            "credential_binding": binding,
        }

    def resolve(self, task: Task, timeout: float) -> Selection | None:
        key = ""
        if task.credential_source == "environment":
            key = self.inference.environment_keys.get(task.provider, "")
        elif task.credential_source == "session":
            current = self.inference.session_bindings.get(task.provider)
            if current is not None and current == task.credential_binding:
                key = self.inference.session_keys.get(task.provider, "")
        if task.credential_source != "none" and not key:
            return None
        return Selection(task.provider, task.model, timeout, key, task.endpoint)

    def bind_current(self, task: Task):
        if task.credential_source == "session":
            task.credential_binding = self.inference.session_bindings.get(task.provider)
        return self.resolve(task, 1) is not None
