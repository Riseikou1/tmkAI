import os
from uuid import uuid4

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from tmk_api.config import Settings
from tmk_api.main import create_app
from tmk_core.inference import Message, Response, ToolCall
from tmk_core.providers import MockProvider

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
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
    engine.dispose()
    with TestClient(create_app(settings(migrated_db))) as client:
        assert client.get(f"/api/conversations/{cid}").json()["runs"][0]["status"] == "interrupted"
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
