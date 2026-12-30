"""One-shot failure points for explicitly constructed, isolated evaluation apps."""

from typing import Literal

from tmk_core.tools import Schema

FaultCode = Literal[
    "tool_failure", "tool_timeout", "worker_interrupted", "lease_expired", "checkpoint_interrupted"
]


class Fault(Schema):
    code: FaultCode
    step: str


class SimulatedInterruption(Exception):
    pass


class Faults:
    def __init__(self, faults: tuple[Fault, ...], *, testing: bool):
        if not testing:
            raise ValueError("Fault injection requires an isolated test application.")
        self.pending = list(faults)
        self.triggered: list[str] = []

    def take(self, step, *codes):
        for index, fault in enumerate(self.pending):
            if fault.step == step and fault.code in codes:
                self.triggered.append(self.pending.pop(index).code)
                return fault.code
        return None
