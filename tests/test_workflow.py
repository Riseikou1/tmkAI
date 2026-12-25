from copy import deepcopy
from uuid import uuid4

import pytest
from tmk_core.tools import ToolContext, workflow_registry
from tmk_core.workflow import Budget, WorkflowError, validate_plan
from tmk_core.workflow_fixtures import mock_plan

OBJECTIVE = (
    "Read my notes, summarize the important information, and save the summary as a new note."
)


async def empty_notes(_):
    return []


def validate(raw, *, permissions=None, **budget):
    context = ToolContext(
        uuid4(),
        permissions if permissions is not None else frozenset({"notes.read", "notes.create"}),
        empty_notes,
    )
    return validate_plan(raw, OBJECTIVE, workflow_registry(), context, Budget(**budget))


def test_mock_plan_orders_dependencies():
    plan = mock_plan(OBJECTIVE)
    plan["steps"].reverse()
    assert [s.id for s in validate(plan).steps] == ["read", "summarize", "save", "result"]


@pytest.mark.parametrize(
    ("step", "key", "value", "code"),
    [
        (0, "tool", "shell", "unknown_tool"),
        (0, "arguments_json", '{"unused":true}', "invalid_arguments"),
        (1, "dependencies", ["missing"], "missing_dependency"),
        (0, "dependencies", ["save"], "cyclic_dependency"),
        (
            1,
            "bindings",
            [{"target": "notes", "step": "read", "field": "wrong"}],
            "invalid_reference",
        ),
        (
            1,
            "bindings",
            [{"target": "notes", "step": "save", "field": "body"}],
            "invalid_reference",
        ),
        (0, "kind", "parallel", "invalid_plan"),
        (0, "arguments_json", '{"x":true,"x":false}', "invalid_plan"),
    ],
)
def test_invalid_plans_are_rejected(step, key, value, code):
    plan = deepcopy(mock_plan(OBJECTIVE))
    plan["steps"][step][key] = value
    with pytest.raises(WorkflowError, match=f"^{code}$"):
        validate(plan)


def test_limits_and_mutation_permission():
    plan = mock_plan(OBJECTIVE)
    with pytest.raises(WorkflowError, match="step_limit"):
        validate(plan, max_steps=3)
    with pytest.raises(WorkflowError, match="permission_denied"):
        validate(plan, permissions=frozenset({"notes.read"}))
    with pytest.raises(WorkflowError, match="plan_budget"):
        validate(plan, max_tool_calls=1)


async def test_planner_requests_portable_structured_output_when_supported():
    from jsonschema import Draft202012Validator
    from tmk_api.tasks.planner import propose
    from tmk_core.inference import Capabilities, Message, Response, Usage

    class StructuredProvider:
        capabilities = Capabilities(structured_outputs=True)

        async def complete(self, messages, tools, *, output_schema):
            assert not tools
            assert OBJECTIVE in messages[-1].content
            assert output_schema["additionalProperties"] is False
            raw = mock_plan(OBJECTIVE)
            Draft202012Validator(output_schema).validate(raw)
            return Response(
                message=Message(role="assistant"),
                structured=raw,
                usage=Usage(input_tokens=5),
            )

    registry = workflow_registry()
    context = ToolContext(uuid4(), frozenset({"notes.read", "notes.create"}), empty_notes)
    plan, usage = await propose(StructuredProvider(), OBJECTIVE, registry, context)
    assert validate(plan).steps[-1].kind == "assemble"
    assert usage.input_tokens == 5


def test_number_binding_can_feed_a_validated_tool_input():
    from tmk_core.workflow import resolved_inputs
    from tmk_core.workflow_fixtures import bind, build_step

    objective = "Add 2 and 3, then multiply the result by 10."
    context = ToolContext(uuid4(), frozenset({"math.read"}), empty_notes)
    raw = {
        "objective": objective,
        "completion_criteria": "Return the computed result.",
        "steps": [
            build_step(
                "add",
                "tool",
                tool="calculate",
                args={"operation": "add", "left": 2, "right": 3},
                expected="Sum",
            ),
            build_step(
                "multiply",
                "tool",
                tool="calculate",
                args={"operation": "multiply", "right": 10},
                bindings=[bind("left", "add", "value")],
                expected="Product",
            ),
            build_step(
                "result",
                "assemble",
                bindings=[bind("value", "multiply", "value")],
                expected="Computed result",
            ),
        ],
    }
    plan = validate_plan(raw, objective, workflow_registry(), context, Budget())
    assert resolved_inputs(plan.steps[1], {"add": {"value": 5.0}}) == {
        "operation": "multiply",
        "left": 5.0,
        "right": 10,
    }
