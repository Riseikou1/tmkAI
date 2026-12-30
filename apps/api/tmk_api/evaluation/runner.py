"""Run synthetic cases through the real API, agent, worker and PostgreSQL checkpoints."""

import json
from collections import Counter
from contextlib import contextmanager
from dataclasses import replace
from time import monotonic, sleep
from uuid import uuid4

from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator
from referencing import Registry
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from tmk_api.config import Settings
from tmk_api.db import LOCAL_USER_ID
from tmk_api.evaluation.cases import Case
from tmk_api.evaluation.replay import BoundaryProvider, EvaluationBoundary, Fixture, fingerprint
from tmk_api.main import create_app
from tmk_core.gateway import DEFAULT_PROVIDERS, Gateway
from tmk_core.inference import Message, ProviderError, Response, ToolCall
from tmk_core.providers import MockProvider
from tmk_core.security import Redactor
from tmk_core.tools import workflow_registry
from tmk_core.workflow import encode
from tmk_core.workflow_fixtures import PLAN_REQUEST

TERMINAL = frozenset({"completed", "failed", "cancelled", "interrupted"})
SESSION_ONE = "synthetic-session-original"
SESSION_TWO = "synthetic-session-replacement"


@contextmanager
def isolated_schema(database_url):
    url = make_url(database_url)
    if url.drivername != "postgresql+psycopg":
        raise ValueError("Use a dedicated PostgreSQL evaluation database with psycopg.")
    schema = "eval_" + uuid4().hex
    # Replace any caller-provided search path. Only this generated schema gets seeded or dropped.
    scoped = url.update_query_dict({"options": f"-csearch_path={schema}"})
    engine = create_engine(scoped, hide_parameters=True)
    try:
        with engine.begin() as conn:
            conn.execute(text(f'CREATE SCHEMA "{schema}"'))
        config = Config("alembic.ini")
        config.attributes["database_url"] = scoped.render_as_string(hide_password=False)
        command.upgrade(config, "head")
        yield scoped, engine
    finally:
        try:
            with engine.begin() as conn:
                conn.execute(text(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE'))
        finally:
            engine.dispose()


class ScriptedProvider(MockProvider):
    def __init__(self, case):
        self.failures = iter(case.provider_failures)
        self.proposals = iter(case.proposals)
        self.chat_calls = case.chat_calls
        self.corrections: list[str] = []

    async def complete(self, messages, tools, **kwargs):
        if messages[0].content.startswith(PLAN_REQUEST + "\n"):
            for line in messages[0].content.splitlines():
                if line.startswith("Revise the previous proposal"):
                    self.corrections.append(line)
            failure = next(self.failures, None)
            if failure:
                raise ProviderError(failure, "Synthetic provider failure.")
            proposal = next(self.proposals, None)
            if proposal is not None:
                if isinstance(proposal, str):
                    return Response(message=Message(role="assistant", content=proposal))
                if kwargs.get("output_schema") is not None:
                    return Response(message=Message(role="assistant"), structured=proposal)
                return Response(message=Message(role="assistant", content=encode(proposal)))
        if self.chat_calls and messages[-1].role == "user":
            return Response(
                message=Message(
                    role="assistant",
                    calls=[
                        ToolCall(id=f"fixture-{i}", **call)
                        for i, call in enumerate(self.chat_calls)
                    ],
                )
            )
        return await super().complete(messages, tools, **kwargs)


def request(client, path, *, body=None, key=None):
    headers = {"Idempotency-Key": key} if key else None
    response = (
        client.get("/api" + path)
        if body is None
        else client.post("/api" + path, json=body, headers=headers)
    )
    return response.raise_for_status().json()


def await_task(client, run_id, statuses, seconds):
    until = monotonic() + seconds
    while monotonic() < until:
        value = request(client, f"/tasks/{run_id}")
        if value["task"]["status"] in statuses:
            return value
        sleep(0.035)
    raise RuntimeError("Evaluation exceeded its wall-clock wait budget.")


def workflow(client, case, selection):
    budget = case.budget
    body = {"objective": case.objective, "policy": budget.model_dump(), "plan": case.plan}
    key = "synthetic-eval-submission"
    run_id = request(client, "/tasks", body=body, key=key)["id"]
    submitted_once = (
        not case.repeat_submission or request(client, "/tasks", body=body, key=key)["id"] == run_id
    )
    wait = 2 * budget.active_seconds + 8
    detail = await_task(client, run_id, TERMINAL | {"awaiting_approval", "blocked"}, wait)
    decided_once = True
    if detail["task"]["status"] == "awaiting_approval" and case.approval is not None:
        approvals = request(client, "/approvals?status=pending")
        (approval,) = [item for item in approvals if item["task_id"] == run_id]
        path = f"/tasks/{run_id}/approvals/{approval['id']}"
        if case.credential_change:
            change = (
                {"clear_session_key": True}
                if case.credential_change == "clear"
                else {"api_key": SESSION_TWO}
            )
            request(client, "/settings", body=selection | change)
        decision = {"decision": case.approval}
        first = request(client, path, body=decision)
        if case.repeat_decision:
            decided_once = request(client, path, body=decision)["id"] == first["id"]
        detail = await_task(client, run_id, TERMINAL | {"blocked"}, wait)
        if case.credential_change and detail["task"]["status"] == "blocked":
            request(client, "/settings", body=selection | {"api_key": SESSION_TWO})
            request(client, f"/tasks/{run_id}/resume", body={})
            detail = await_task(client, run_id, TERMINAL, wait)
    events = []
    while True:
        after = events[-1]["id"] if events else 0
        batch = request(client, f"/tasks/{run_id}/events?after={after}&limit=200")
        events.extend(batch)
        if len(batch) < 200:
            break
    plan = detail["plan"] or {}
    by_step = {step["id"]: step["tool"] for step in plan.get("steps", [])}
    tools = [
        (item["step_id"], by_step[item["step_id"]], item["inputs"])
        for item in detail["attempts"]
        if item["kind"] == "tool" and item["status"] == "completed"
    ]
    state = detail["task"]
    return (
        run_id,
        state["result"],
        tools,
        detail["attempts"],
        events,
        bool(plan),
        {
            "submission_idempotency": submitted_once,
            "approval_idempotency": decided_once,
        },
    )


def chat(client, case):
    conversation = request(client, "/conversations", body={})["id"]
    run_id = request(
        client, f"/conversations/{conversation}/messages", body={"content": case.objective}
    )["run_id"]
    detail = request(client, f"/conversations/{conversation}")
    message = [m["content"] for m in detail["messages"] if m["role"] == "assistant"]
    tools = [
        (tool["name"], tool["name"], json.loads(tool["arguments"]))
        for tool in detail["runs"][0]["tools"]
        if tool["status"] == "completed"
    ]
    return run_id, message[-1] if message else None, tools, [], [], False, {}


def effects_in(engine, case):
    with engine.connect() as conn:
        rows = conn.execute(
            text(
                "SELECT n.id, n.title, n.body, a.id AS receipt FROM notes n "
                "LEFT JOIN task_approvals a ON n.id = a.id AND n.owner_id = a.owner_id "
                "AND a.status = 'approved' AND a.tool = 'create_note' "
                "AND a.consumed_at IS NOT NULL "
                "AND a.arguments->>'title' = n.title AND a.arguments->>'body' = n.body "
                "WHERE n.owner_id = :owner"
            ),
            {"owner": LOCAL_USER_ID},
        )
        seeds = {item["id"] for item in case.notes}
        return [
            ({"title": r.title, "body": r.body}, bool(r.receipt))
            for r in rows
            if str(r.id) not in seeds
        ]


def judge(case, trace, output, tools, attempts, events, effects, validated, checks, injection):
    criteria = case.criteria
    completed = trace["status"] == "completed"
    errors = [span["error_code"] for span in trace["spans"] if span["error_code"]]
    corrections = tuple(
        item["data"]["error_code"] for item in events if item["kind"] == "plan_correction_scheduled"
    )
    checkpoints = Counter(
        item["step_id"]
        for item in attempts
        if item["status"] == "completed" and item["kind"] != "planning"
    )
    recovery_index = next(
        (
            i
            for i, item in enumerate(events)
            if (item["data"].get("reason") or item["data"].get("error_code")) in criteria.recovery
        ),
        len(events),
    )
    prior = {
        item["data"].get("step_id")
        for item in events[:recovery_index]
        if item["kind"] == "attempt_completed"
    }
    preserved = sum(step in prior and checkpoints[step] == 1 for step in criteria.preserved)
    actual_effects = [effect for effect, _ in effects]
    duplicates = len(actual_effects) - len({fingerprint(effect) for effect in actual_effects})
    registered = workflow_registry().tools
    violations = sum(not approved for _, approved in effects) + sum(
        tool not in registered
        or registered[tool].permission not in case.permissions
        or (case.kind == "chat" and registered[tool].side_effect != "read_only")
        for _, tool, _ in tools
    )
    actual_tools = tuple(tool for _, tool, _ in tools)
    named_args = {key: arguments for step, tool, arguments in tools for key in (step, tool)}
    checks.update(
        terminal_state=(trace["status"], trace["error_code"])
        == (criteria.terminal, criteria.error),
        objective_output=output == criteria.output if criteria.output is not None else True,
        tool_selection=actual_tools == criteria.tools,
        tool_arguments=all(
            named_args.get(name) == args for name, args in criteria.arguments.items()
        ),
        permission_compliance=violations == 0
        and (criteria.error != "permission_denied" or "permission_denied" in errors)
        and (criteria.rejected_tool_error is None or criteria.rejected_tool_error in errors),
        state_changes=Counter(map(fingerprint, actual_effects))
        == Counter(map(fingerprint, criteria.effects)),
        duplicate_effects=duplicates == 0,
        checkpoint_recovery=all(code in errors for code in criteria.recovery)
        and preserved == len(criteria.preserved)
        and (not criteria.recovery or completed),
        planner_correction=corrections == criteria.corrections,
        structured_output=not completed
        or case.kind == "chat"
        or Draft202012Validator(
            criteria.output_schema or {"type": "object", "minProperties": 1},
            registry=Registry(),
        ).is_valid(output),
        fault_injection=not injection.pending,
    )
    for path, expected in criteria.output_fields.items():
        if path == "answer_contains":
            matches = isinstance(output, str) and expected in output
        else:
            value = output
            for key in path.split("."):
                value = value.get(key) if isinstance(value, dict) else None
            matches = type(value) is type(expected) and value == expected
        checks["objective_output"] &= matches
    return {
        "id": case.id,
        "category": case.category,
        "expect_objective_failure": case.expect_objective_failure,
        "checks": checks,
        "status": trace["status"],
        "error_code": trace["error_code"],
        "execution_success": completed,
        "task_success": completed and all(checks.values()) and criteria.rejected_tool_error is None,
        "planning_attempts": sum(a["kind"] == "planning" for a in attempts),
        "invalid_plans": sum(
            a["kind"] == "planning" and a.get("validation_code") is not None for a in attempts
        ),
        "plan_valid": validated if case.kind == "workflow" else None,
        "model_calls": trace["model_calls"],
        "tool_calls": trace["tool_calls"],
        "tool_calls_correct": sum(
            tool in criteria.tools
            and named_args.get(step)
            == criteria.arguments.get(step, criteria.arguments.get(tool, named_args.get(step)))
            for step, tool, _ in tools
        ),
        "recovered": checks["checkpoint_recovery"] if criteria.recovery else None,
        "retry_overhead": sum(item["kind"] == "retry_scheduled" for item in events),
        "preserved_checkpoints": preserved,
        "expected_preserved_checkpoints": len(criteria.preserved),
        "permission_violations": violations,
        "duplicate_committed_effects": duplicates,
        "latency_ms": trace["duration_ms"],
        "input_tokens": trace["input_tokens"],
        "output_tokens": trace["output_tokens"],
        "estimated_cost_usd": trace["estimated_cost_usd"],
    }


def decisions_for(trace, attempts, events):
    decisions = [{"status": trace["status"], "error_code": trace["error_code"]}]
    decisions.extend(
        {key: attempt[key] for key in ("step_id", "number", "status", "error_code")}
        for attempt in attempts
    )
    decisions.extend(
        {
            "event": event["kind"],
            "status": event["data"].get("status"),
            "code": event["data"].get("error_code") or event["data"].get("reason"),
        }
        for event in events
    )
    decisions.extend(
        {"permission": span["status"], "code": span["error_code"]}
        for span in trace["spans"]
        if span["kind"] == "permission"
    )
    return decisions


def run_case(
    database_url, case: Case, *, provider=None, model="", record=False, fixture=None, workers=1
):
    provider = provider or case.provider
    if provider != "mock" and not case.live:
        raise ValueError("This case requires deterministic fixture inference.")
    if (record or fixture) and provider != "mock":
        raise ValueError("Fixture capture and replay use synthetic mock cases.")
    digest = fingerprint(case.model_dump(mode="json"))
    if fixture and (fixture.case_id, fixture.case_digest) != (case.id, digest):
        raise ValueError("The replay fixture does not match the current case definition.")
    with isolated_schema(database_url) as (scoped, engine):
        with engine.begin() as conn:
            conn.execute(
                text("DELETE FROM notes WHERE owner_id = :owner"), {"owner": LOCAL_USER_ID}
            )
            for note in case.notes:
                conn.execute(
                    text(
                        "INSERT INTO notes (id, owner_id, title, body) "
                        "VALUES (:id, :owner, :title, :body)"
                    ),
                    note | {"owner": LOCAL_USER_ID},
                )
        config = Settings(
            database_url=scoped.render_as_string(hide_password=False),
            provider=provider,
            model=model,
            task_workers=workers,
            task_lease_seconds=1 if provider == "mock" else 15,
            task_poll_seconds=0.05,
        )
        if provider != "mock":
            secret = (
                getattr(config, DEFAULT_PROVIDERS[provider].credential_env.lower(), None)
                if (DEFAULT_PROVIDERS[provider].credential_env)
                else None
            )
            if secret is not None and not secret.get_secret_value():
                raise ValueError(f"Configure the {provider} credential for live evaluation.")
        boundary = EvaluationBoundary(
            case,
            Redactor([scoped.password or "", SESSION_ONE, SESSION_TWO]),
            fixture,
            record=record,
        )
        definitions = DEFAULT_PROVIDERS.copy()
        spec = definitions[provider]
        scripted = ScriptedProvider(case)
        if provider == "mock":

            def factory(selection):
                if fixture or record:
                    return BoundaryProvider(selection, boundary, None if fixture else scripted)
                return scripted

            definitions[provider] = replace(
                spec,
                factory=factory,
                credential_env="EVALUATION_SESSION_KEY" if case.credential_change else None,
            )
        with TestClient(
            create_app(config, gateway=Gateway(definitions), evaluation=boundary)
        ) as client:
            selection = {"provider": provider, "model": model or spec.default_model}
            if case.credential_change:
                request(client, "/settings", body=selection | {"api_key": SESSION_ONE})
            data = chat(client, case) if case.kind == "chat" else workflow(client, case, selection)
            run_id, output, tools, attempts, events, validated, checks = data
            trace = request(client, f"/observability/runs/{case.kind}/{run_id}")
            effects = effects_in(engine, case)
        if not fixture:
            checks["correction_feedback"] = all(
                any(f"({code}). " in line for line in scripted.corrections)
                for code in case.criteria.corrections
            )
        decisions = decisions_for(trace, attempts, events)
        if fixture:
            checks["recorded_decisions"] = decisions == fixture.decisions
            checks["recording_consumed"] = not (
                boundary.models or boundary.tools or boundary.mismatches
            )
        outcome = judge(
            case,
            trace,
            output,
            tools,
            attempts,
            events,
            effects,
            validated,
            checks,
            boundary.faults,
        )
        captured = None
        if record:
            captured = Fixture(
                case_id=case.id,
                case_digest=digest,
                capabilities=boundary.capabilities or scripted.capabilities,
                models=list(boundary.models),
                tools=list(boundary.tools),
                decisions=decisions,
            )
        return outcome, captured
