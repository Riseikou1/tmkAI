import json
import os
from decimal import Decimal
from uuid import uuid4

import pytest
import test_persistence
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, insert, text
from tmk_api.config import Settings
from tmk_api.db import LOCAL_USER_ID
from tmk_api.evaluation.cases import suite
from tmk_api.evaluation.faults import Faults
from tmk_api.evaluation.replay import Fixture, clean
from tmk_api.evaluation.reports import Experiment, Report, compare, metrics
from tmk_api.evaluation.runner import run_case
from tmk_api.main import create_app
from tmk_api.models import EvaluationReport
from tmk_core.inference import Usage
from tmk_core.providers import MockProvider
from tmk_core.security import Redactor

migrated_db = test_persistence.migrated_db


def test_pricing_configuration_preserves_zero_and_unknown(monkeypatch):
    monkeypatch.setenv(
        "INFERENCE_PRICES",
        json.dumps(
            {"mock": {"mock-v1": {"input_usd_per_million": "2.50", "output_usd_per_million": 0}}}
        ),
    )
    price = Settings().price("mock", "mock-v1")
    assert price.estimate(Usage(input_tokens=4, output_tokens=0)) == Decimal(".00001")
    assert price.estimate(Usage(input_tokens=0, output_tokens=0)) == 0
    assert price.estimate(Usage(input_tokens=0)) is None
    assert Settings().price("mock", "unpriced") is None


def test_faults_require_explicit_test_configuration():
    with pytest.raises(ValueError, match="isolated test"):
        Faults((), testing=False)


def test_sanitized_capture_removes_private_fields_and_keys():
    payload = {
        "adapter_state": {"secret": "provider"},
        "thinking": "hidden",
        "Authorization": "private",
        "content": "Example known-secret",
    }
    assert clean(payload, Redactor(["known-secret"])) == {"content": "Example [REDACTED]"}
    nested = {"arguments": '{"x":1,"Authorization":"private"}', "schema": {"required": ["x"]}}
    assert clean(nested, Redactor([])) == {"arguments": '{"x":1}', "schema": {"required": ["x"]}}


def report(**values):
    return Report(
        cases={"example": "case-digest"},
        experiment=Experiment(
            provider="mock",
            model="mock-v1",
            application_version="dev",
            planner_prompt_version="2",
            runtime={},
            response_source="deterministic_mock",
        ),
        results=[],
        metrics=values,
    )


def test_comparison_cohort_thresholds_and_missing_usage():
    before = report(task_success_rate=1.0, latency_p95_ms=10, input_tokens=None)
    after = report(task_success_rate=0.5, latency_p95_ms=25, input_tokens=0)
    changes = {
        change.metric: change
        for change in compare(
            before, after, {"task_success_rate": 0.5, "latency_p95_ms": 10}
        ).changes
    }
    assert changes["latency_p95_ms"].regression
    assert not changes["task_success_rate"].regression
    assert changes["input_tokens"].delta is None
    with pytest.raises(ValueError, match="case cohort"):
        compare(before, after.model_copy(update={"cases": {"other": "digest"}}))
    with pytest.raises(ValueError, match="thresholds"):
        compare(before, after, {"latency_p95_ms": -1})


class MeasuredMock(MockProvider):
    async def complete(self, *args, **kwargs):
        result = await super().complete(*args, **kwargs)
        return result.model_copy(update={"usage": Usage(input_tokens=0, output_tokens=5)})


@pytest.mark.integration
def test_persisted_trace_hierarchy_report_and_ownership(migrated_db):
    config = Settings(
        database_url=migrated_db,
        provider="mock",
        model="mock-v1",
        inference_prices={
            "mock": {
                "mock-v1": {
                    "input_usd_per_million": "2",
                    "output_usd_per_million": "3",
                }
            }
        },
    )
    owned, foreign = uuid4(), uuid4()
    engine = create_engine(migrated_db)
    with engine.begin() as connection:
        other = uuid4()
        connection.execute(
            text("INSERT INTO users (id, display_name) VALUES (:id, 'Other')"), {"id": other}
        )
        for identifier, owner in ((owned, LOCAL_USER_ID), (foreign, other)):
            connection.execute(
                insert(EvaluationReport).values(
                    id=identifier,
                    owner_id=owner,
                    report=report(task_success_rate=1).model_dump(mode="json"),
                )
            )
    engine.dispose()
    with TestClient(create_app(config, MeasuredMock())) as client:
        conversation = client.post("/api/conversations", json={}).raise_for_status().json()["id"]
        run = (
            client.post(
                f"/api/conversations/{conversation}/messages", json={"content": "Calculate 24 * 7"}
            )
            .raise_for_status()
            .json()["run_id"]
        )
        assert client.get("/api/observability/runs").raise_for_status().json()[0]["trace_id"] == run
        path = f"/api/observability/runs/chat/{run}"
        trace = client.get(path).raise_for_status().json()
        models = [s for s in trace["spans"] if s["kind"] == "model"]
        (tool,) = [s for s in trace["spans"] if s["kind"] == "tool"]
        (permission,) = [s for s in trace["spans"] if s["kind"] == "permission"]
        assert trace["version"] == 1 and trace["run_id"] == run
        assert len(models) == trace["model_calls"] == 2
        assert models[0]["parent_id"] == trace["root_span_id"]
        assert tool["parent_id"] == models[0]["span_id"]
        assert permission["parent_id"] == tool["span_id"]
        assert permission["status"] == "allowed"
        assert tool["latency_ms"] >= 0 and trace["input_tokens"] == 0
        assert Decimal(trace["estimated_cost_usd"]) == Decimal(".00003")
        assert client.get(f"/api/observability/runs/workflow/{run}").status_code == 404
        path = "/api/observability/evaluations"
        assert [row["id"] for row in client.get(path).raise_for_status().json()] == [str(owned)]
        assert client.get(f"{path}/{foreign}").status_code == 404
        comparison = client.get(f"{path}/compare?baseline={owned}&candidate={owned}")
        assert comparison.raise_for_status().json()["regressed"] is False


@pytest.mark.integration
@pytest.mark.parametrize(
    "identifier",
    ["interrupted-checkpoint", "provider-rate-limit", "missing-dependency", "chat-arithmetic"],
)
def test_offline_replay_matches_captured_runtime(identifier, tmp_path):
    url = os.getenv("TEST_DATABASE_URL")
    if not url:
        pytest.skip("Set TEST_DATABASE_URL to run the replay integration tests")
    case = next(case for case in suite() if case.id == identifier)
    observed, recorded = run_case(url, case, record=True)
    fixture_path = tmp_path / "recording.json"
    fixture_path.write_text(recorded.model_dump_json())
    fixture = Fixture.load(fixture_path)
    replayed, _ = run_case(url, case, fixture=fixture)
    assert all(observed["checks"].values()), observed
    assert all(replayed["checks"].values()), replayed
    if identifier == "missing-dependency":
        assert replayed["planning_attempts"] == 2 and replayed["invalid_plans"] == 1
    if identifier == "interrupted-checkpoint":
        assert replayed["recovered"] and replayed["duplicate_committed_effects"] == 0
    if identifier == "chat-arithmetic":
        fixture.models[0] = fixture.models[0].model_copy(update={"request": "0" * 64})
        divergent, _ = run_case(url, case, fixture=fixture)
        assert not divergent["checks"]["recording_consumed"]
        assert not divergent["task_success"]


def test_metric_empty_cohort_does_not_invent_measurements():
    values = metrics([])
    assert values["input_tokens"] is None
    assert values["latency_p95_ms"] is None
    assert values["duplicate_committed_effects"] == 0
