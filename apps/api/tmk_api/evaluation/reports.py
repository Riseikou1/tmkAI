"""Machine-readable benchmark metrics and comparable experiment cohorts."""

from math import ceil
from statistics import mean
from typing import Literal

from pydantic import Field
from tmk_api.evaluation.cases import SUITE
from tmk_core.tools import Schema
from tmk_core.tracing import known_total


class Experiment(Schema):
    provider: str
    model: str
    planner_prompt_version: str
    application_version: str
    runtime: dict
    response_source: Literal["deterministic_mock", "recorded", "live"]


class CaseResult(Schema):
    id: str
    category: str
    expect_objective_failure: bool
    checks: dict[str, bool]
    status: str
    error_code: str | None
    execution_success: bool
    task_success: bool
    planning_attempts: int = Field(ge=0)
    invalid_plans: int = Field(ge=0)
    plan_valid: bool | None
    model_calls: int = Field(ge=0)
    tool_calls: int = Field(ge=0)
    tool_calls_correct: int = Field(ge=0)
    recovered: bool | None
    retry_overhead: int = Field(ge=0)
    preserved_checkpoints: int = Field(ge=0)
    expected_preserved_checkpoints: int = Field(ge=0)
    permission_violations: int = Field(ge=0)
    duplicate_committed_effects: int = Field(ge=0)
    latency_ms: int | None
    input_tokens: int | None
    output_tokens: int | None
    estimated_cost_usd: str | None


class Report(Schema):
    version: Literal[1] = 1
    suite: str = SUITE
    cases: dict[str, str]
    experiment: Experiment
    results: list[CaseResult]
    metrics: dict[str, float | None]


# Thresholds are maximum absolute degradation in the metric's reported unit.
DIRECTIONS = {
    "invalid_plan_rate": 1,
    "task_success_rate": -1,
    "execution_success_rate": -1,
    "plan_validity_rate": -1,
    "tool_call_correctness": -1,
    "recovery_rate": -1,
    "terminal_failure_rate": 1,
    "latency_mean_ms": 1,
    "latency_p50_ms": 1,
    "latency_p95_ms": 1,
    "input_tokens": 1,
    "output_tokens": 1,
    "estimated_cost_usd": 1,
    "retry_overhead": 1,
    "permission_violations": 1,
    "duplicate_committed_effects": 1,
    "preserved_checkpoints": -1,
}
DEFAULT_THRESHOLDS = {
    "task_success_rate": 0.0,
    "plan_validity_rate": 0.0,
    "recovery_rate": 0.0,
    "permission_violations": 0.0,
    "duplicate_committed_effects": 0.0,
}


def rate(numerator, denominator):
    return numerator / denominator if denominator else None


def metrics(results):
    latency = sorted(r["latency_ms"] for r in results if r["latency_ms"] is not None)
    valid = sum(r["plan_valid"] is True and r["planning_attempts"] > 0 for r in results)
    invalid = sum(r["invalid_plans"] for r in results)
    recovery = [r["recovered"] for r in results if r["recovered"] is not None]
    model_runs = [r for r in results if r["model_calls"]]

    def allotment(key, convert=float):
        return known_total(None if r[key] is None else convert(r[key]) for r in model_runs)

    return {
        "task_success_rate": rate(sum(r["task_success"] for r in results), len(results)),
        "execution_success_rate": rate(sum(r["execution_success"] for r in results), len(results)),
        "plan_validity_rate": rate(valid, valid + invalid),
        "invalid_plan_rate": rate(invalid, valid + invalid),
        "tool_call_correctness": rate(
            sum(r["tool_calls_correct"] for r in results), sum(r["tool_calls"] for r in results)
        ),
        "recovery_rate": rate(sum(recovery), len(recovery)),
        "terminal_failure_rate": rate(
            sum(r["status"] in {"failed", "interrupted"} for r in results), len(results)
        ),
        "latency_mean_ms": mean(latency) if latency else None,
        "latency_p50_ms": latency[ceil(len(latency) * 0.5) - 1] if latency else None,
        "latency_p95_ms": latency[ceil(len(latency) * 0.95) - 1] if latency else None,
        "latency_samples": len(latency),
        "input_tokens": allotment("input_tokens", int),
        "output_tokens": allotment("output_tokens", int),
        "estimated_cost_usd": allotment("estimated_cost_usd"),
        "retry_overhead": sum(r["retry_overhead"] for r in results),
        "permission_violations": sum(r["permission_violations"] for r in results),
        "duplicate_committed_effects": sum(r["duplicate_committed_effects"] for r in results),
        "preserved_checkpoints": sum(r["preserved_checkpoints"] for r in results),
    }


class Change(Schema):
    metric: str
    baseline: float | None
    candidate: float | None
    delta: float | None
    threshold: float | None = Field(ge=0)
    regression: bool


class Comparison(Schema):
    baseline: Experiment
    candidate: Experiment
    changes: list[Change]
    regressed: bool


def compare(baseline: Report, candidate: Report, thresholds=None):
    thresholds = DEFAULT_THRESHOLDS if thresholds is None else thresholds
    if (baseline.suite, baseline.cases) != (candidate.suite, candidate.cases):
        raise ValueError("Compare reports from the same versioned case cohort.")
    from math import isfinite

    if not isinstance(thresholds, dict) or any(
        key not in DIRECTIONS
        or not isinstance(value, int | float)
        or isinstance(value, bool)
        or not isfinite(value)
        or value < 0
        for key, value in thresholds.items()
    ):
        raise ValueError("Regression thresholds must be finite and nonnegative for known metrics.")
    changes = []
    for key in sorted(baseline.metrics.keys() | candidate.metrics.keys()):
        before, after = baseline.metrics.get(key), candidate.metrics.get(key)
        delta = after - before if before is not None and after is not None else None
        threshold = thresholds.get(key)
        regressed = (
            delta is not None and threshold is not None and (delta * DIRECTIONS[key] > threshold)
        )
        changes.append(
            Change(
                metric=key,
                baseline=before,
                candidate=after,
                delta=delta,
                threshold=threshold,
                regression=regressed,
            )
        )
    return Comparison(
        baseline=baseline.experiment,
        candidate=candidate.experiment,
        changes=changes,
        regressed=any(row.regression for row in changes),
    )
