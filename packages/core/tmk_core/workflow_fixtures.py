"""Offline workflow fixtures used by MockProvider."""

import re

from tmk_core.workflow import decode_object, encode

PLAN_REQUEST = "tmkAI durable task planning"
STEP_REQUEST = "tmkAI durable task inference"


def build_step(id, kind, *, tool=None, args=None, bindings=(), expected):
    return {
        "id": id,
        "kind": kind,
        "tool": tool,
        "arguments_json": encode(args or {}),
        "dependencies": list(dict.fromkeys(binding["step"] for binding in bindings)),
        "bindings": list(bindings),
        "expected_output": expected,
    }


def bind(target, step, field=None):
    return {"target": target, "step": step, "field": field}


def mock_plan(objective: str) -> dict:
    steps = []
    prompt = objective.lower()
    if re.search(r"\bnotes?\b", prompt):
        steps.append(build_step("read", "tool", tool="list_notes", expected="Local notes"))
        if "summar" in prompt:
            steps.append(
                build_step(
                    "summarize",
                    "inference",
                    args={
                        "instruction": "Summarize important information from the retrieved notes."
                    },
                    bindings=[bind("notes", "read", "notes")],
                    expected="Summary of retrieved notes",
                )
            )
            if re.search(r"\b(save|create|write)\b", prompt):
                steps.append(
                    build_step(
                        "save",
                        "tool",
                        tool="create_note",
                        args={"title": "Notes summary"},
                        bindings=[bind("body", "summarize", "text")],
                        expected="Saved note and UUID",
                    )
                )
    elif match := re.search(r"(-?\d+(?:\.\d+)?)\s*([+*/-])\s*(-?\d+(?:\.\d+)?)", prompt):
        left, symbol, right = match.groups()
        operation = {"+": "add", "-": "subtract", "*": "multiply", "/": "divide"}[symbol]
        steps.append(
            build_step(
                "calculate",
                "tool",
                tool="calculate",
                args={"operation": operation, "left": float(left), "right": float(right)},
                expected="Calculated value",
            )
        )
    elif re.search(r"\b(time|date|today)\b", prompt):
        steps.append(build_step("clock", "tool", tool="current_time", expected="UTC date and time"))
    if not steps:
        return {}
    steps.append(
        build_step(
            "result",
            "assemble",
            bindings=[bind("result", steps[-1]["id"])],
            expected="Recorded output from the preceding step",
        )
    )
    return {
        "objective": objective,
        "steps": steps,
        "completion_criteria": "Every step completes and the final result uses recorded input.",
    }


def mock_inference(raw: str) -> str:
    step = decode_object(raw, 160_000)
    notes = step["sources"].get("notes")
    if isinstance(notes, list):
        entries = [
            f"{note['title']}: {' '.join(note['body'].split())[:250]}" for note in notes[:10]
        ]
        return "\n".join(entries)[:3900] if entries else "No local notes were found."
    return encode(step["sources"])[:3900] or "No recorded sources."
