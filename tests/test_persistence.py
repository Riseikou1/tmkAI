import asyncio
import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Event
from uuid import uuid4

import httpx
import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from pydantic import SecretStr
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from tmk_api.config import Settings
from tmk_api.main import create_app
from tmk_core.gateway import DEFAULT_PROVIDERS, Gateway
from tmk_core.inference import Message, ProviderError, Response, ToolCall, Usage
from tmk_core.providers import MockProvider

pytestmark = pytest.mark.integration


@pytest.fixture
def migrated_db():
    raw = os.getenv("TEST_DATABASE_URL")
    if not raw:
        pytest.skip("Set TEST_DATABASE_URL to run PostgreSQL integration tests")
    url = make_url(raw)
    assert url.get_backend_name() == "postgresql"
    schema = "test_" + uuid4().hex
    scoped = url.update_query_dict({"options": f"-csearch_path={schema}"}).render_as_string(
        hide_password=False
    )
    engine = create_engine(url, hide_parameters=True)
    with engine.begin() as connection:
        connection.execute(text(f"CREATE SCHEMA {schema}"))
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("DATABASE_URL", scoped)
        patch.setenv("PROVIDER", "mock")
        patch.setenv("MODEL", "mock-v1")
        config = Config("alembic.ini")
        try:
            command.upgrade(config, "head")
            command.check(config)
            command.downgrade(config, "base")
            command.upgrade(config, "head")
            yield scoped
        finally:
            with engine.begin() as connection:
                connection.execute(text(f"DROP SCHEMA {schema} CASCADE"))
            engine.dispose()


def settings(url):
    return Settings(
        database_url=url,
        provider="mock",
        model="mock-v1",
        openai_api_key="sk-test-private-123456789",
    )


def create_conversation(client):
    result = client.post("/api/conversations", json={})
    assert result.status_code == 201
    return result.json()["id"]


def test_luna_openai_default_and_independent_provider_choices(migrated_db):
    config = settings(migrated_db).model_copy(
        update={"provider": "openai", "model": "", "openai_api_key": SecretStr("")}
    )
    with TestClient(create_app(config)) as client:
        config_view = client.get("/api/settings").json()
        assert (config_view["provider"], config_view["model"]) == ("openai", "gpt-6-luna")
        assert config_view["connection"]["status"] == "missing_key"
        providers = {option["id"]: option for option in config_view["providers"]}
        assert set(providers) == {"mock", "openai", "anthropic", "gemini", "ollama"}
        assert providers["openai"]["default_model"] == "gpt-6-luna"
        assert "gpt-5.4-mini" in providers["openai"]["models"]

        client.post(
            "/api/settings",
            json={"provider": "openai", "model": "gpt-5.4-mini", "api_key": "openai-test-key"},
        ).raise_for_status()
        switched = (
            client.post(
                "/api/settings",
                json={"provider": "gemini", "model": providers["gemini"]["default_model"]},
            )
            .raise_for_status()
            .json()
        )
        assert switched["connection"]["status"] == "missing_key"
        providers = {option["id"]: option for option in switched["providers"]}
        assert providers["openai"]["selected_model"] == "gpt-5.4-mini"
        assert providers["openai"]["credential_source"] == "session"
        assert providers["gemini"]["credential_source"] is None
        assert "openai-test-key" not in str(switched)


def test_migrations_persistence_and_restart(migrated_db):
    with TestClient(create_app(settings(migrated_db))) as client:
        assert client.get("/health").json() == {"status": "ok"}
        assert client.get("/ready").status_code == 200
        conversation_id = create_conversation(client)
        result = client.post(
            f"/api/conversations/{conversation_id}/messages", json={"content": "Calculate 24 * 7"}
        )
        assert result.status_code == 200
        detail = client.get(f"/api/conversations/{conversation_id}").json()
        run = detail["runs"][0]
        assert run["status"] == "completed"
        assert run["model_calls"] == 2 and run["tool_calls"] == 1
        assert all(item["status"] == "completed" for item in run["requests"])
        assert run["input_tokens"] is None and run["output_tokens"] is None
        assert run["duration_ms"] >= run["inference_latency_ms"] >= 0
        assert all(attempt["latency_ms"] >= 0 for attempt in run["requests"])
        assert run["tools"][0]["result"] == {"value": 168}
        assert run["tools"][0]["status"] == "completed"
        assert detail["messages"][1]["content"] == "The result is 168.0."
        assert "sk-test-private" not in client.get("/api/settings").text
        assert client.get("/api/conversations").json()[0]["id"] == conversation_id
        assert (
            client.post(
                "/api/conversations", headers={"Origin": "https://evil.example"}, json={}
            ).status_code
            == 403
        )
        assert (
            client.post(
                f"/api/conversations/{conversation_id}/messages", json={"content": ""}
            ).status_code
            == 422
        )

    with TestClient(create_app(settings(migrated_db))) as restarted:
        detail = restarted.get(f"/api/conversations/{conversation_id}").json()
        assert len(detail["messages"]) == 2
        assert detail["runs"][0]["tools"][0]["result"]["value"] == 168
        note_result = restarted.post(
            f"/api/conversations/{conversation_id}/messages", json={"content": "Show my notes"}
        )
        assert note_result.status_code == 200
        assert (
            "Example note"
            in restarted.get(f"/api/conversations/{conversation_id}").json()["messages"][-1][
                "content"
            ]
        )

    engine = create_engine(migrated_db)
    with engine.connect() as conn:
        assert conn.scalar(text("SELECT count(*) FROM model_usage WHERE input_tokens IS NULL")) >= 4
    engine.dispose()


class BadToolProvider(MockProvider):
    async def complete(self, messages, tools, **kwargs):
        if messages[-1].role == "tool":
            return Response(message=Message(role="assistant", content="Rejected securely."))
        return Response(
            message=Message(
                role="assistant",
                calls=[
                    ToolCall(
                        id="bad", name="shell", arguments='{"secret":"sk-test-private-123456789"}'
                    ),
                ],
            )
        )


def test_rejected_calls_and_redaction(migrated_db):
    with TestClient(create_app(settings(migrated_db), BadToolProvider())) as client:
        cid = create_conversation(client)
        client.post(
            f"/api/conversations/{cid}/messages", json={"content": "sk-test-private-123456789"}
        )
        detail = client.get(f"/api/conversations/{cid}").json()
        assert detail["runs"][0]["tools"][0]["status"] == "rejected"
        assert detail["runs"][0]["tools"][0]["result"] == {"error": "unknown_tool"}
        assert "sk-test-private" not in str(detail)
        assert detail["messages"][0]["content"] == "[REDACTED]"


def test_restart_marks_run_interrupted(migrated_db):
    with TestClient(create_app(settings(migrated_db))) as client:
        cid = create_conversation(client)
    engine = create_engine(migrated_db)
    with engine.begin() as conn:
        run_id = str(uuid4())
        conn.execute(
            text("""
            INSERT INTO agent_runs (id, owner_id, conversation_id, provider, model, status)
            VALUES (:run, '00000000-0000-4000-8000-000000000001',
                    :cid, 'mock', 'mock-v1', 'running')
        """),
            {"run": run_id, "cid": cid},
        )
        conn.execute(
            text("""
                INSERT INTO model_usage (id, owner_id, run_id, step, status)
                VALUES (:id, '00000000-0000-4000-8000-000000000001', :run, 1, 'running')
            """),
            {"id": str(uuid4()), "run": run_id},
        )
    engine.dispose()
    with TestClient(create_app(settings(migrated_db))) as client:
        interrupted = client.get(f"/api/conversations/{cid}").json()["runs"][0]
        assert interrupted["status"] == "interrupted"
        assert interrupted["requests"][0]["status"] == "interrupted"
        assert interrupted["requests"][0]["latency_ms"] is None
        assert (
            client.post(
                f"/api/conversations/{cid}/messages", json={"content": "What time is it?"}
            ).status_code
            == 200
        )


class HistoryProvider(MockProvider):
    async def complete(self, messages, tools, **kwargs):
        prior = [message.content for message in messages if message.role == "user"]
        return Response(message=Message(role="assistant", content=" | ".join(prior)))


def test_history_reloaded_into_provider_after_restart(migrated_db):
    with TestClient(create_app(settings(migrated_db), HistoryProvider())) as client:
        cid = create_conversation(client)
        assert (
            client.post(
                f"/api/conversations/{cid}/messages", json={"content": "First message"}
            ).status_code
            == 200
        )
    with TestClient(create_app(settings(migrated_db), HistoryProvider())) as client:
        assert (
            client.post(
                f"/api/conversations/{cid}/messages", json={"content": "Second message"}
            ).status_code
            == 200
        )
        detail = client.get(f"/api/conversations/{cid}").json()
        assert detail["messages"][-1]["content"] == "First message | Second message"


class CloudFixture(MockProvider):
    name = "anthropic"

    def __init__(self, selection, started=None, release=None):
        self.model = selection.model
        self.key = selection.api_key
        self.started = started
        self.release = release
        self.closed = False

    async def close(self):
        self.closed = True

    async def check(self):
        return self.capabilities

    async def complete(self, messages, tools, **kwargs):
        assert all(self.key not in message.content for message in messages)
        if self.started and not self.started.is_set():
            self.started.set()
            for _ in range(500):
                if self.release.is_set():
                    break
                await asyncio.sleep(0.01)
            else:
                pytest.fail("Timed out waiting for the workstation to switch providers")
        assert not self.closed
        result = await super().complete(messages, tools, **kwargs)
        if result.message.calls:
            return result.model_copy(update={"usage": Usage(input_tokens=10, output_tokens=3)})
        return result.model_copy(update={"usage": Usage(input_tokens=15, output_tokens=5)})


def cloud_gateway(factory):
    return Gateway(
        {
            **DEFAULT_PROVIDERS,
            "anthropic": replace(DEFAULT_PROVIDERS["anthropic"], factory=factory),
        }
    )


def test_inference_switch_pins_active_execution_and_persists_only_preferences(migrated_db):
    key = "session-memory-test-key-4548"
    started, release = Event(), Event()
    providers = []

    def factory(selection):
        provider = CloudFixture(selection, started, release)
        providers.append(provider)
        return provider

    with TestClient(create_app(settings(migrated_db), gateway=cloud_gateway(factory))) as client:
        cid = create_conversation(client)
        draft = {"provider": "anthropic", "model": "claude-custom", "api_key": key}
        assert client.post("/api/settings/check", json=draft).json()["status"] == "ready"
        assert providers[0].closed
        assert client.get("/api/settings").json()["provider"] == "mock"
        saved = client.post("/api/settings", json=draft)
        assert saved.status_code == 200
        assert key not in saved.text
        assert saved.json()["provider"] == "anthropic"

        with ThreadPoolExecutor(max_workers=1) as worker:
            execution = worker.submit(
                client.post,
                f"/api/conversations/{cid}/messages",
                json={"content": "Calculate 2 + 3"},
            )
            try:
                assert started.wait(5)
                running = client.get(f"/api/conversations/{cid}").json()["runs"][0]
                assert running["status"] == "running" and running["model_calls"] == 1
                assert running["requests"][0]["latency_ms"] is None
                saved = client.post("/api/settings", json={"provider": "mock", "model": "mock-v1"})
                assert saved.json()["provider"] == "mock"
                second = create_conversation(client)
                assert (
                    client.post(
                        f"/api/conversations/{second}/messages",
                        json={"content": "What time is it?"},
                    ).status_code
                    == 200
                )
                assert not providers[-1].closed
            finally:
                release.set()
            assert execution.result(timeout=10).status_code == 200

        final = client.get(f"/api/conversations/{cid}").json()
        run = final["runs"][0]
        assert final["messages"][-1]["content"] == "The result is 5.0."
        assert run["provider"] == "anthropic" and run["model"] == "claude-custom"
        assert (run["model_calls"], run["tool_calls"]) == (2, 1)
        assert (run["input_tokens"], run["output_tokens"]) == (25, 8)
        assert run["duration_ms"] >= run["inference_latency_ms"] >= 0
        assert (
            client.post(
                "/api/settings",
                json={
                    "provider": "anthropic",
                    "model": "claude-custom",
                },
            ).status_code
            == 200
        )
        assert len(providers) == 2

    engine = create_engine(migrated_db, hide_parameters=True)
    with engine.connect() as connection:
        assert key not in str(connection.execute(text("SELECT value FROM app_settings")).all())
        assert key not in str(connection.execute(text("SELECT content FROM messages")).all())
        assert key not in str(
            connection.execute(text("SELECT arguments FROM tool_executions")).all()
        )
    engine.dispose()
    with TestClient(create_app(settings(migrated_db))) as restarted:
        status = restarted.get("/api/settings").json()
        assert (status["provider"], status["model"]) == ("anthropic", "claude-custom")
        assert status["connection"]["status"] == "missing_key"
        result = restarted.post(f"/api/conversations/{cid}/messages", json={"content": "Hello"})
        assert result.status_code == 200
        failed = restarted.get(f"/api/conversations/{cid}").json()["runs"][-1]
        assert failed["status"] == "failed" and failed["error_code"] == "provider_auth"
        assert failed["model_calls"] == 0 and failed["inference_latency_ms"] is None


def test_settings_clear_key_recovers_environment_and_rejects_invalid_drafts(migrated_db, caplog):
    key = "session-key-that-must-not-leak"
    env = settings(migrated_db).model_copy(
        update={"anthropic_api_key": SecretStr("env-key-for-test")}
    )

    def factory(selection):
        assert selection.api_key == "env-key-for-test"
        return CloudFixture(selection)

    with TestClient(create_app(env, gateway=cloud_gateway(factory))) as client:
        draft = {"provider": "anthropic", "model": "claude-custom"}
        assert client.post("/api/settings", json={**draft, "api_key": key}).status_code == 200
        assert client.post("/api/settings", json={**draft, "model": key}).status_code == 422
        assert (
            client.post(
                "/api/settings",
                json={**draft, "api_key": key + "\n"},
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/api/settings",
                json={**draft, "clear_session_key": True},
                headers={"Origin": "https://evil.example"},
            ).status_code
            == 403
        )
        assert (
            client.post(
                "/api/settings", content="{}", headers={"Content-Type": "text/plain"}
            ).status_code
            == 415
        )
        cleared = client.post("/api/settings", json={**draft, "clear_session_key": True})
        providers = {option["id"]: option for option in cleared.json()["providers"]}
        assert providers["anthropic"]["credential_source"] == "environment"
        probe = client.post("/api/settings/check", json=draft)
        assert probe.json()["status"] == "ready"
        assert key not in probe.text and "env-key-for-test" not in probe.text
        assert key not in caplog.text


class FailingCloud(CloudFixture):
    async def complete(self, messages, tools, **kwargs):
        raise ProviderError(
            "incomplete_response", "The response was incomplete.", Usage(input_tokens=7)
        )


def test_failed_provider_attempt_retains_partial_usage(migrated_db):
    with TestClient(
        create_app(settings(migrated_db), gateway=cloud_gateway(FailingCloud))
    ) as client:
        cid = create_conversation(client)
        client.post(
            "/api/settings",
            json={
                "provider": "anthropic",
                "model": "claude-custom",
                "api_key": "fixture-key",
            },
        ).raise_for_status()
        client.post(
            f"/api/conversations/{cid}/messages", json={"content": "Hello"}
        ).raise_for_status()
        run = client.get(f"/api/conversations/{cid}").json()["runs"][0]
        assert run["status"] == "failed" and run["error_code"] == "incomplete_response"
        assert run["model_calls"] == 1 and run["requests"][0]["error_code"] == "incomplete_response"
        assert run["input_tokens"] == 7 and run["output_tokens"] is None


def test_downgrade_and_reupgrade_keep_existing_conversation_and_audit(migrated_db, monkeypatch):
    with TestClient(create_app(settings(migrated_db))) as client:
        cid = create_conversation(client)
        client.post(
            f"/api/conversations/{cid}/messages", json={"content": "Calculate 24 * 7"}
        ).raise_for_status()
    monkeypatch.setenv("DATABASE_URL", migrated_db)
    config = Config("alembic.ini")
    command.downgrade(config, "0001")
    engine = create_engine(migrated_db, hide_parameters=True)
    with engine.connect() as connection:
        assert connection.scalar(text("SELECT count(*) FROM model_usage")) == 2
        assert connection.scalar(text("SELECT count(*) FROM tool_executions")) == 1
    engine.dispose()
    command.upgrade(config, "head")
    command.check(config)
    with TestClient(create_app(settings(migrated_db))) as client:
        detail = client.get(f"/api/conversations/{cid}").json()
        assert detail["messages"][-1]["content"] == "The result is 168.0."
        run = detail["runs"][0]
        assert run["duration_ms"] is None and run["inference_latency_ms"] is None
        assert (run["model_calls"], run["tool_calls"]) == (2, 1)
        assert run["tools"][0]["result"] == {"value": 168}


async def test_request_disconnect_cancels_inference_and_finishes_audit(migrated_db):
    started = asyncio.Event()
    cancelled = asyncio.Event()
    disconnect = asyncio.Event()

    class BlockingProvider(MockProvider):
        async def complete(self, messages, tools, **kwargs):
            started.set()
            try:
                await asyncio.Future()
            finally:
                cancelled.set()

    app = create_app(settings(migrated_db), BlockingProvider())
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client,
    ):
        cid = (await client.post("/api/conversations", json={})).raise_for_status().json()["id"]
        path = f"/api/conversations/{cid}/messages"
        events = asyncio.Queue()
        events.put_nowait(
            {
                "type": "http.request",
                "body": json.dumps({"content": "Wait"}).encode(),
            }
        )

        async def receive():
            if not events.empty():
                return await events.get()
            await disconnect.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            pass

        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.4"},
            "scheme": "http",
            "method": "POST",
            "path": path,
            "query_string": b"",
            "headers": [(b"host", b"testserver"), (b"content-type", b"application/json")],
            "http_version": "1.1",
        }
        async with asyncio.TaskGroup() as group:
            group.create_task(app(scope, receive, send))
            try:
                async with asyncio.timeout(3):
                    await started.wait()
            finally:
                disconnect.set()
        assert cancelled.is_set()
        run = (await client.get(f"/api/conversations/{cid}")).json()["runs"][0]
        assert run["status"] == "interrupted" and run["error_code"] == "interrupted"
        assert run["model_calls"] == 1
        attempt = run["requests"][0]
        assert attempt["latency_ms"] is not None and attempt["error_code"] == "interrupted"
        assert attempt["input_tokens"] is None and attempt["output_tokens"] is None
        assert attempt["status"] == "interrupted"
