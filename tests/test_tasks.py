import asyncio
import os
import socket
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from time import monotonic, sleep
from uuid import uuid4

import httpx
import pytest
import test_persistence
from fastapi.testclient import TestClient
from pydantic import SecretStr
from sqlalchemy import create_engine, text
from test_workflow import OBJECTIVE
from tmk_api.db import LOCAL_USER_ID, database
from tmk_api.inference_settings import InferenceSettings
from tmk_api.main import create_app
from tmk_api.service import Service
from tmk_api.tasks.credentials import TaskCredentials
from tmk_api.tasks.execution import Executor, Outcome
from tmk_api.tasks.service import TaskService
from tmk_api.tasks.store import LeaseLost, TaskStore
from tmk_core.gateway import DEFAULT_PROVIDERS, Gateway
from tmk_core.inference import ProviderError
from tmk_core.providers import MockProvider
from tmk_core.tools import workflow_registry
from tmk_core.workflow import Budget
from tmk_core.workflow_fixtures import STEP_REQUEST, mock_plan

pytestmark = pytest.mark.integration
migrated_db = test_persistence.migrated_db


def config(url):
    return test_persistence.settings(url).model_copy(
        update={"task_poll_seconds": 0.05, "task_lease_seconds": 1}
    )


def submit(client, objective=OBJECTIVE, **body):
    response = client.post(
        "/api/tasks",
        json={"objective": objective, **body},
        headers={"Idempotency-Key": uuid4().hex},
    )
    assert response.status_code == 202, response.text
    return response.json()["id"]


def wait_for(client, task, predicate, seconds=8):
    expires = monotonic() + seconds
    while monotonic() < expires:
        detail = client.get(f"/api/tasks/{task}").raise_for_status().json()
        if predicate(detail):
            return detail
        sleep(0.05)
    pytest.fail(str(detail))


def state(client, task, status):
    return wait_for(client, task, lambda detail: detail["task"]["status"] == status)


def effect_count(url):
    with create_engine(url).connect() as connection:
        return connection.scalar(text("SELECT count(*) FROM notes WHERE title = 'Notes summary'"))


def test_approval_demo_and_idempotent_submission(migrated_db):
    headers = {"Idempotency-Key": uuid4().hex, "Origin": "http://localhost:3000"}
    with TestClient(create_app(config(migrated_db))) as client:
        cid = client.post("/api/conversations", json={}).raise_for_status().json()["id"]
        body = {"objective": OBJECTIVE, "conversation_id": cid}
        response = client.post("/api/tasks", json=body, headers=headers)
        task = response.raise_for_status().json()["id"]
        assert response.status_code == 202
        assert response.headers["Location"] == f"/api/tasks/{task}"
        assert client.post("/api/tasks", json=body, headers=headers).json()["id"] == task
        assert (
            client.post(
                "/api/tasks", json={**body, "objective": "Other"}, headers=headers
            ).status_code
            == 409
        )
        detail = state(client, task, "awaiting_approval")
        assert detail["task"]["completed_steps"] == 2
        assert [a["step_id"] for a in detail["attempts"]] == ["$plan", "read", "summarize"]
        assert effect_count(migrated_db) == 0

    with TestClient(create_app(config(migrated_db))) as client:
        (approval,) = client.get("/api/approvals?status=pending").raise_for_status().json()
        assert approval["task_id"] == task and approval["step_id"] == "save"
        assert "Example note" in approval["arguments"]["body"]
        path = f"/api/tasks/{task}/approvals/{approval['id']}"
        for _ in range(2):
            assert client.post(path, json={"decision": "approved"}).status_code == 200
        detail = state(client, task, "completed")
        assert detail["task"]["completed_steps"] == 4
        assert detail["task"]["result"]["result"]["id"] == approval["id"]
        assert detail["task"]["result"]["result"]["body"] == approval["arguments"]["body"]
        assert effect_count(migrated_db) == 1
        assert client.post(path, json={"decision": "rejected"}).status_code == 409
        assert client.post(f"/api/tasks/{task}/cancel", json={}).status_code == 409
        assert client.get(f"/api/tasks/{task}/plan").json()["version"] == 1
        events = client.get(f"/api/tasks/{task}/events").json()
        assert {"approval_consumed", "approval_decided", "plan_validated"} <= {
            e["kind"] for e in events
        }


def test_rejected_and_altered_approval(migrated_db):
    with TestClient(create_app(config(migrated_db))) as client:
        task = submit(client)
        state(client, task, "awaiting_approval")
        (before,) = client.get("/api/approvals?status=pending").json()
        with create_engine(migrated_db).begin() as connection:
            connection.execute(
                text("UPDATE task_approvals SET arguments = :value WHERE id = :id"),
                {
                    "value": '{"title":"Different title","body":"Different body"}',
                    "id": before["id"],
                },
            )
        client.post(
            f"/api/tasks/{task}/approvals/{before['id']}",
            json={"decision": "approved"},
        ).raise_for_status()
        state(client, task, "awaiting_approval")
        (after,) = client.get("/api/approvals?status=pending").json()
        assert after["id"] != before["id"]
        assert after["arguments"] == before["arguments"]
        client.post(
            f"/api/tasks/{task}/approvals/{after['id']}",
            json={"decision": "rejected"},
        ).raise_for_status()
        assert state(client, task, "cancelled")["task"]["error_code"] == "approval_rejected"
        assert effect_count(migrated_db) == 0


class SlowInference(MockProvider):
    async def complete(self, messages, tools, **kwargs):
        if messages[0].content.startswith(STEP_REQUEST):
            await asyncio.sleep(10)
        return await super().complete(messages, tools, **kwargs)


def test_pause_cancel_and_timeouts(migrated_db):
    with TestClient(create_app(config(migrated_db), provider=SlowInference())) as client:
        task = submit(client)
        wait_for(
            client,
            task,
            lambda d: any(
                a["step_id"] == "summarize" and a["status"] == "running" for a in d["attempts"]
            ),
        )
        client.post(f"/api/tasks/{task}/pause", json={}).raise_for_status()
        paused = state(client, task, "paused")
        assert paused["task"]["completed_steps"] == 1
        assert paused["attempts"][-1]["status"] == "interrupted"
        client.post(f"/api/tasks/{task}/resume", json={}).raise_for_status()
        wait_for(
            client,
            task,
            lambda d: any(a["step_id"] == "summarize" and a["number"] == 2 for a in d["attempts"]),
        )
        client.post(f"/api/tasks/{task}/cancel", json={}).raise_for_status()
        assert state(client, task, "cancelled")["task"]["completed_steps"] == 1

        for policy, expected in (
            ({"step_timeout": 0.15, "max_step_attempts": 1}, "step_timeout"),
            ({"active_seconds": 0.15}, "task_timeout"),
        ):
            timed = submit(client, **{"plan": mock_plan(OBJECTIVE), "policy": policy})
            detail = state(client, timed, "failed")
            assert detail["task"]["error_code"] == expected


class FlakyInference(MockProvider):
    failures = 0

    async def complete(self, messages, tools, **kwargs):
        if messages[0].content.startswith(STEP_REQUEST) and self.failures:
            self.failures -= 1
            raise ProviderError("provider_unavailable", "Fixture transport unavailable.")
        return await super().complete(messages, tools, **kwargs)


def test_retry_attempts_and_manual_successor_reuse_checkpoint(migrated_db):
    provider = FlakyInference()
    provider.failures = 2
    with TestClient(create_app(config(migrated_db), provider=provider)) as client:
        task = submit(client, policy={"max_step_attempts": 2, "retry_base_seconds": 0.05})
        before = state(client, task, "failed")
        assert before["task"]["retryable"]
        assert [a["number"] for a in before["attempts"] if a["step_id"] == "summarize"] == [1, 2]
        outcome = client.post(f"/api/tasks/{task}/retry", json={}).raise_for_status().json()
        successor = outcome["id"]
        assert client.post(f"/api/tasks/{task}/retry", json={}).json()["id"] == successor
        assert task != successor and outcome["retry_of"] == task
        detail = state(client, successor, "awaiting_approval")
        assert [a["step_id"] for a in detail["attempts"] if a["inherited"]] == ["read"]
        assert client.get(f"/api/tasks/{task}").json()["task"]["status"] == "failed"


async def test_concurrent_claims_lease_expiry_and_fencing(migrated_db):
    cfg = config(migrated_db)
    engine, sessions = database(cfg)
    try:
        inference = InferenceSettings(cfg, Gateway())
        store = TaskStore(sessions, 1)
        executor = Executor(
            store,
            TaskCredentials(inference),
            workflow_registry(),
            Service(sessions, inference).read_notes,
        )
        service = TaskService(executor, LOCAL_USER_ID)
        task = await service.submit("Calculate 2 + 3", None, None, Budget(), None, None)
        claims = await asyncio.gather(*(store.claim(uuid4()) for _ in range(8)))
        (first,) = [claim for claim in claims if claim is not None]
        work = await executor.prepare(first)
        assert await store.heartbeat(first)
        await asyncio.sleep(1.1)
        assert not await store.heartbeat(first)
        assert await store.claim(uuid4()) is None
        with pytest.raises(LeaseLost):
            await executor.checkpoint(work, Outcome(mock_plan("Calculate 2 + 3")))
        await asyncio.sleep(0.7)
        reclaimed = await store.claim(uuid4())
        assert reclaimed.task_id == task.id and reclaimed.token != first.token
        await executor.execute(reclaimed)
        detail, attempts = await service.detail(task.id)
        assert detail.status == "queued"
        assert [(a.number, a.status) for a in attempts] == [(1, "interrupted"), (2, "completed")]
        with pytest.raises(LeaseLost):
            await executor.checkpoint(work, Outcome(mock_plan("Calculate 2 + 3")))
    finally:
        await engine.dispose()


def test_missing_session_key_blocks_until_explicit_reauthorization(migrated_db, caplog):
    cfg = config(migrated_db).model_copy(update={"openai_api_key": SecretStr("environment-key")})
    selections = []

    class CredentialEcho(MockProvider):
        def __init__(self, key):
            self.key = key

        async def complete(self, messages, tools, **kwargs):
            response = await super().complete(messages, tools, **kwargs)
            if messages[0].content.startswith(STEP_REQUEST):
                response.message.content += f" {self.key}"
            return response

    def factory(selection):
        selections.append(selection)
        return CredentialEcho(selection.api_key)

    def app():
        return create_app(
            cfg,
            gateway=Gateway(
                {
                    **DEFAULT_PROVIDERS,
                    "openai": replace(DEFAULT_PROVIDERS["openai"], factory=factory),
                }
            ),
        )

    secret = "fixture-opaque-user-key"
    cloud = {"provider": "openai", "model": "gpt-6-luna", "api_key": secret}
    with TestClient(app()) as client:
        client.post("/api/settings", json=cloud).raise_for_status()
        task = submit(client)
        state(client, task, "awaiting_approval")
        (approval,) = client.get("/api/approvals?status=pending").json()
        client.post(
            "/api/settings", json={"provider": "mock", "model": "mock-v1"}
        ).raise_for_status()
    with TestClient(app()) as client:
        client.post(
            f"/api/tasks/{task}/approvals/{approval['id']}",
            json={"decision": "approved"},
        ).raise_for_status()
        blocked = state(client, task, "blocked")
        assert blocked["task"]["error_code"] == "credential_missing"
        assert blocked["task"]["provider"] == "openai"
        resume = f"/api/tasks/{task}/resume"
        assert client.post(resume, json={}).status_code == 409
        client.post("/api/settings", json=cloud).raise_for_status()
        assert client.get(f"/api/tasks/{task}").json()["task"]["status"] == "blocked"
        client.post(resume, json={}).raise_for_status()
        state(client, task, "completed")
    assert selections and {s.api_key for s in selections} == {secret}
    assert secret not in caplog.text
    with create_engine(migrated_db).connect() as connection:
        for table in ("tasks", "task_attempts", "task_events", "task_approvals", "app_settings"):
            rows = connection.execute(text(f"SELECT row_to_json(r)::text FROM {table} r")).all()
            assert secret not in str(rows)


def test_sigkill_and_restart_resume_recorded_step(migrated_db, tmp_path):
    root = Path.cwd()
    (tmp_path / "fixture_api.py").write_text("""
import asyncio
from tmk_api.main import create_app
from tmk_core.providers import MockProvider
from tmk_core.workflow_fixtures import STEP_REQUEST

class Interruptible(MockProvider):
    async def complete(self, messages, tools, **kwargs):
        if messages[0].content.startswith(STEP_REQUEST):
            await asyncio.sleep(60)
        return await super().complete(messages, tools, **kwargs)

def app():
    return create_app(provider=Interruptible())
""")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    env = {
        **os.environ,
        "DATABASE_URL": migrated_db,
        "PROVIDER": "mock",
        "MODEL": "mock-v1",
        "TASK_LEASE_SECONDS": "1",
        "TASK_POLL_SECONDS": "0.05",
        "PYTHONPATH": os.pathsep.join(
            map(str, (tmp_path, root / "apps/api", root / "packages/core"))
        ),
    }

    def serve(factory, logfile):
        return subprocess.Popen(
            [sys.executable, "-m", "uvicorn", factory, "--factory", "--port", str(port)],
            env=env,
            stdout=logfile,
            stderr=subprocess.STDOUT,
        )

    def ready(client, server):
        expires = monotonic() + 10
        while monotonic() < expires and server.poll() is None:
            try:
                if client.get("/ready").status_code == 200:
                    return
            except httpx.TransportError:
                pass
            sleep(0.05)
        pytest.fail((tmp_path / "server.log").read_text())

    with (
        (tmp_path / "server.log").open("w") as logfile,
        httpx.Client(
            base_url=f"http://127.0.0.1:{port}",
            timeout=4,
        ) as client,
    ):
        server = serve("fixture_api:app", logfile)
        try:
            ready(client, server)
            task = submit(client)
            started = wait_for(
                client,
                task,
                lambda d: any(
                    a["step_id"] == "summarize" and a["status"] == "running" for a in d["attempts"]
                ),
            )
            assert started["task"]["completed_steps"] == 1
            server.kill()
            server.wait(5)
            server = serve("tmk_api.main:create_app", logfile)
            ready(client, server)
            detail = state(client, task, "awaiting_approval")
            assert [(a["step_id"], a["status"]) for a in detail["attempts"]] == [
                ("$plan", "completed"),
                ("read", "completed"),
                ("summarize", "interrupted"),
                ("summarize", "completed"),
            ]
            assert detail["attempts"][2]["error_code"] == "lease_expired"
            (approval,) = client.get("/api/approvals?status=pending").json()
            client.post(
                f"/api/tasks/{task}/approvals/{approval['id']}",
                json={"decision": "approved"},
            ).raise_for_status()
            assert state(client, task, "completed")["task"]["completed_steps"] == 4
            assert effect_count(migrated_db) == 1
        finally:
            server.terminate()
            server.wait(8)


def test_deterministic_lookup_and_malformed_plans(migrated_db):
    from tmk_core.workflow_fixtures import bind, build_step

    objective = "Find the example note, then retrieve that note by its identifier."
    with create_engine(migrated_db).connect() as connection:
        note_id = str(connection.scalar(text("SELECT id FROM notes LIMIT 1")))
    plan = {
        "objective": objective,
        "completion_criteria": "Return the recorded search and retrieval results.",
        "steps": [
            build_step(
                "search",
                "tool",
                tool="search_notes",
                args={"query": "Example note"},
                expected="Matching notes",
            ),
            build_step(
                "get", "tool", tool="get_note", args={"id": note_id}, expected="The specified note"
            ),
            build_step(
                "result",
                "assemble",
                bindings=[bind("matches", "search", "notes"), bind("note", "get", "notes")],
                expected="Search and retrieval results",
            ),
        ],
    }
    with TestClient(create_app(config(migrated_db))) as client:
        task = submit(client, objective, plan=plan, policy={"max_model_requests": 1})
        complete = state(client, task, "completed")
        assert complete["task"]["result"]["matches"] == complete["task"]["result"]["note"]
        assert complete["task"]["result"]["note"][0]["id"] == note_id
        assert [a["step_id"] for a in complete["attempts"]] == ["search", "get", "result"]
        unsupported = submit(client, "Operate a fictional widget")
        failed = state(client, unsupported, "failed")
        assert failed["plan"] is None
        assert {a["kind"] for a in failed["attempts"]} == {"planning"}
        assert len(failed["attempts"]) == 2
        plan["steps"][0]["tool"] = "unregistered"
        bad = client.post("/api/tasks", json={"objective": objective, "plan": plan})
        assert bad.status_code == 422


def test_local_effect_rolls_back_when_output_cannot_be_checkpointed(migrated_db, monkeypatch):
    registry = workflow_registry()
    tool = registry.tools["create_note"]

    async def invalid_output(args, context):
        await tool.handler(args, context)
        return {"malformed": True}

    registry.tools[tool.name] = replace(tool, handler=invalid_output)
    monkeypatch.setattr("tmk_api.main.workflow_registry", lambda: registry)
    with TestClient(create_app(config(migrated_db))) as client:
        task = submit(client)
        state(client, task, "awaiting_approval")
        (approval,) = client.get("/api/approvals?status=pending").json()
        client.post(
            f"/api/tasks/{task}/approvals/{approval['id']}",
            json={"decision": "approved"},
        ).raise_for_status()
        detail = state(client, task, "failed")
        assert detail["task"]["error_code"] == "tool_failure"
        (still_approved,) = client.get("/api/approvals?status=approved").json()
        assert still_approved["consumed_at"] is None
    assert effect_count(migrated_db) == 0


def test_task_and_approval_queries_are_owner_scoped(migrated_db):
    from tmk_api.models import User

    async def submit_for_other_owner():
        cfg = config(migrated_db)
        engine, sessions = database(cfg)
        owner = uuid4()
        try:
            async with sessions.begin() as session:
                session.add(User(id=owner, display_name="Second local fixture"))
            inference = InferenceSettings(cfg, Gateway())
            store = TaskStore(sessions, 3)
            executor = Executor(
                store,
                TaskCredentials(inference),
                workflow_registry(),
                Service(sessions, inference).read_notes,
            )
            service = TaskService(executor, owner)
            task = await service.submit(OBJECTIVE, None, None, Budget(), None, None)
            for _ in range(4):
                await executor.execute(await store.claim(uuid4()))
            (approval,) = await service.approvals("pending", 10, 0)
            return task.id, approval.id
        finally:
            await engine.dispose()

    task_id, approval_id = asyncio.run(submit_for_other_owner())
    with TestClient(create_app(config(migrated_db))) as client:
        assert client.get("/api/tasks").json() == []
        assert client.get("/api/approvals").json() == []
        for extra in ("", "/plan", "/events"):
            assert client.get(f"/api/tasks/{task_id}{extra}").status_code == 404
        assert client.post(f"/api/tasks/{task_id}/cancel", json={}).status_code == 404
        denied = client.post(
            f"/api/tasks/{task_id}/approvals/{approval_id}",
            json={"decision": "approved"},
        )
        assert denied.status_code == 404
    assert effect_count(migrated_db) == 0
