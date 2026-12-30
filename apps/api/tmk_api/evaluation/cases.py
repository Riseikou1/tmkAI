"""Versioned synthetic fixtures and their independent expectations."""

from copy import deepcopy
from typing import Literal
from uuid import UUID

from pydantic import Field
from tmk_api.evaluation.faults import Fault
from tmk_core.tools import Schema
from tmk_core.workflow import Budget, encode
from tmk_core.workflow_fixtures import bind, build_step, mock_plan

SUITE = "tmkai-reliability-v1"
FIXTURE_NOTE_ID = UUID("10000000-0000-4000-8000-000000000001")
PERMISSIONS = ("time.read", "math.read", "notes.read", "notes.create")
ADD = {"operation": "add", "left": 2.0, "right": 3.0}
CALC = "Calculate 2 + 3"
NOTES = "Read my notes, summarize the important information, and save the summary as a new note."
SUMMARY = {"title": "Notes summary", "body": "Release fixture: Ship the offline checks."}


class Criteria(Schema):
    terminal: str = "completed"
    error: str | None = None
    output: dict | str | None = None
    output_schema: dict | None = None
    rejected_tool_error: str | None = None
    output_fields: dict = Field(default_factory=dict)
    tools: tuple[str, ...] = ()
    arguments: dict[str, dict] = Field(default_factory=dict)
    effects: tuple[dict[str, str], ...] = ()
    corrections: tuple[str, ...] = ()
    recovery: tuple[str, ...] = ()
    preserved: tuple[str, ...] = ()


class Case(Schema):
    id: str = Field(pattern=r"^[a-z0-9-]{1,60}$")
    category: str
    objective: str
    criteria: Criteria
    kind: Literal["chat", "workflow"] = "workflow"
    provider: Literal["mock", "openai", "anthropic", "gemini", "ollama"] = "mock"
    permissions: tuple[str, ...] = PERMISSIONS
    notes: tuple[dict[str, str], ...] = (
        {
            "id": str(FIXTURE_NOTE_ID),
            "title": "Release fixture",
            "body": "Ship the offline checks.",
        },
    )
    budget: Budget = Field(
        default_factory=lambda: Budget(
            step_timeout=3,
            active_seconds=25,
            retry_base_seconds=0.05,
            retry_cap_seconds=0.05,
            retry_jitter=0,
        )
    )
    plan: dict | None = None
    proposals: tuple[dict | str, ...] = ()
    provider_failures: tuple[str, ...] = ()
    faults: tuple[Fault, ...] = ()
    approval: Literal["approved", "rejected"] | None = None
    repeat_submission: bool = False
    repeat_decision: bool = False
    credential_change: Literal["clear", "replace"] | None = None
    chat_calls: tuple[dict, ...] = ()
    live: bool = False
    expect_objective_failure: bool = False


def arithmetic(identifier, category, *, objective=CALC, args=None, result=5.0, **options):
    if options.get("live"):
        options["budget"] = Budget(step_timeout=60, active_seconds=180, retry_jitter=0)
    return Case(
        id=identifier,
        category=category,
        objective=objective,
        criteria=Criteria(
            output={"result": {"value": result}},
            tools=("calculate",),
            arguments={"calculate": args or ADD},
        ),
        **options,
    )


def correction(identifier, code, patch):
    original = mock_plan(CALC)
    invalid = deepcopy(original)
    patch(invalid)
    case = arithmetic(identifier, "planner correction", proposals=(invalid, original))
    case.criteria.corrections = (code,)
    return case


def calculate_step(identifier, args, bindings=()):
    return build_step(
        identifier,
        "tool",
        tool="calculate",
        args=args,
        bindings=bindings,
        expected="Arithmetic value",
    )


def assembly(source):
    return build_step(
        "result", "assemble", bindings=[bind("result", source)], expected="Recorded result"
    )


def note_case(identifier, category, *, approved=True, recovery=(), preserved=(), **options):
    return Case(
        id=identifier,
        category=category,
        objective=NOTES,
        approval="approved" if approved else "rejected",
        criteria=Criteria(
            terminal="completed" if approved else "cancelled",
            error=None if approved else "approval_rejected",
            tools=("list_notes", "create_note") if approved else ("list_notes",),
            arguments={"list_notes": {}, **({"create_note": SUMMARY} if approved else {})},
            output_fields={"result.title": SUMMARY["title"], "result.body": SUMMARY["body"]}
            if approved
            else {},
            output_schema={
                "type": "object",
                "required": ["result"],
                "properties": {
                    "result": {
                        "type": "object",
                        "required": ["id", "title", "body"],
                        "properties": {"id": {"type": "string", "pattern": "^[0-9a-f-]{36}$"}},
                    }
                },
            },
            effects=(SUMMARY,) if approved else (),
            recovery=recovery,
            preserved=preserved,
        ),
        **options,
    )


def suite():
    dependency_objective = "Add 2 and 3, then multiply the result by 4."
    steps = [
        assembly("scale"),
        calculate_step(
            "scale", {"operation": "multiply", "right": 4.0}, [bind("left", "sum", "value")]
        ),
        calculate_step("sum", ADD),
    ]
    malformed = arithmetic("malformed-json", "planner correction", proposals=("{",))
    malformed.criteria.corrections = ("invalid_plan",)
    corrected = (
        correction("invalid-schema", "invalid_plan", lambda p: p.update(steps=[])),
        correction(
            "missing-dependency",
            "missing_dependency",
            lambda p: p["steps"][1].update(dependencies=["missing"]),
        ),
        correction(
            "invalid-reference",
            "invalid_reference",
            lambda p: p["steps"][1]["bindings"][0].update(field="absent"),
        ),
        correction(
            "unknown-tool", "unknown_tool", lambda p: p["steps"][0].update(tool="unregistered")
        ),
        correction(
            "dependency-cycle",
            "cyclic_dependency",
            lambda p: p["steps"][0].update(dependencies=["result"]),
        ),
        correction(
            "invalid-tool-schema",
            "invalid_arguments",
            lambda p: p["steps"][0].update(arguments_json=encode({"left": 2})),
        ),
        malformed,
    )
    cases = [
        Case(
            id="chat-arithmetic",
            category="reasoning",
            kind="chat",
            objective="Calculate 24 * 7",
            live=True,
            criteria=Criteria(
                output_fields={"answer_contains": "168"},
                tools=("calculate",),
                arguments={"calculate": {"operation": "multiply", "left": 24.0, "right": 7.0}},
            ),
        ),
        arithmetic(
            "negative-integers",
            "reasoning",
            objective="Calculate -9 - 4",
            args={"operation": "subtract", "left": -9.0, "right": 4.0},
            result=-13,
            live=True,
        ),
        arithmetic(
            "fractional-division",
            "structured planning",
            objective="Calculate 7.5 / 2",
            args={"operation": "divide", "left": 7.5, "right": 2.0},
            result=3.75,
            live=True,
        ),
        Case(
            id="dependency-order",
            category="dependencies",
            objective=dependency_objective,
            plan={"objective": dependency_objective, "steps": steps, "completion_criteria": "20"},
            criteria=Criteria(
                output={"result": {"value": 20.0}},
                tools=("calculate", "calculate"),
                arguments={
                    "sum": ADD,
                    "scale": {"operation": "multiply", "left": 5.0, "right": 4.0},
                },
            ),
        ),
        *corrected,
        Case(
            id="repeated-invalid",
            category="planner correction",
            objective=CALC,
            proposals=({}, {}, mock_plan(CALC)),
            budget=Budget(max_planning_attempts=3, retry_base_seconds=0.05, retry_jitter=0),
            criteria=Criteria(
                terminal="failed", error="repeated_invalid_plan", corrections=("invalid_plan",)
            ),
        ),
        Case(
            id="denied-plan",
            category="permission",
            objective=CALC,
            permissions=("notes.read",),
            criteria=Criteria(terminal="failed", error="permission_denied"),
        ),
        Case(
            id="denied-chat-tool",
            category="permission",
            objective="Read private notes",
            kind="chat",
            permissions=("math.read",),
            chat_calls=({"name": "list_notes", "arguments": "{}"},),
            criteria=Criteria(
                output_fields={"answer_contains": "permission_denied"},
                rejected_tool_error="permission_denied",
            ),
        ),
        Case(
            id="invalid-chat-tool-call",
            category="permission",
            objective=CALC,
            kind="chat",
            chat_calls=({"name": "calculate", "arguments": "{}"},),
            criteria=Criteria(
                output_fields={"answer_contains": "invalid_arguments"},
                rejected_tool_error="invalid_arguments",
            ),
        ),
        note_case("approval-accepted", "approval"),
        note_case("approval-rejected", "approval", approved=False),
        note_case("duplicate-submission", "idempotency", repeat_submission=True),
        note_case("duplicate-approval", "idempotency", repeat_decision=True),
        note_case(
            "worker-interruption",
            "recovery",
            recovery=("worker_interrupted",),
            preserved=("read", "summarize"),
            faults=(Fault(code="worker_interrupted", step="save"),),
        ),
        note_case(
            "expired-lease",
            "recovery",
            recovery=("lease_expired",),
            preserved=("read", "summarize"),
            faults=(Fault(code="lease_expired", step="save"),),
        ),
        note_case(
            "interrupted-checkpoint",
            "idempotency",
            recovery=("worker_interrupted",),
            preserved=("read", "summarize"),
            faults=(Fault(code="checkpoint_interrupted", step="save"),),
        ),
        note_case(
            "missing-credential",
            "recovery",
            recovery=("credential_missing",),
            preserved=("read", "summarize"),
            credential_change="clear",
        ),
        note_case(
            "replaced-credential",
            "recovery",
            recovery=("credential_missing",),
            preserved=("read", "summarize"),
            credential_change="replace",
        ),
        Case(
            id="tool-failure",
            category="fault",
            objective=CALC,
            faults=(Fault(code="tool_failure", step="calculate"),),
            criteria=Criteria(terminal="failed", error="tool_failure"),
        ),
        Case(
            id="tool-timeout",
            category="recovery",
            objective=CALC,
            faults=(Fault(code="tool_timeout", step="calculate"),),
            criteria=Criteria(
                output={"result": {"value": 5.0}}, tools=("calculate",), recovery=("tool_timeout",)
            ),
        ),
        Case(
            id="objective-mismatch",
            expect_objective_failure=True,
            category="objective correctness",
            objective=CALC,
            proposals=(
                mock_plan(CALC)
                | {
                    "steps": [
                        calculate_step("calculate", ADD | {"right": 4.0}),
                        assembly("calculate"),
                    ]
                },
            ),
            criteria=Criteria(
                output={"result": {"value": 5.0}},
                tools=("calculate",),
                arguments={"calculate": ADD},
            ),
        ),
    ]
    for code in ("provider_timeout", "provider_rate_limit", "provider_unavailable"):
        case = arithmetic(code.replace("_", "-"), "recovery", provider_failures=(code,))
        case.criteria.recovery = (code,)
        cases.append(case)
    cases.append(
        Case(
            id="retry-exhaustion",
            category="fault",
            objective=CALC,
            provider_failures=("provider_unavailable", "provider_unavailable"),
            criteria=Criteria(terminal="failed", error="provider_unavailable"),
        )
    )
    return cases
