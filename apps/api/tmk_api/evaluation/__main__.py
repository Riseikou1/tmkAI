"""CLI entry point for reproducible, independently runnable experiments."""

import argparse
import json
import os
import subprocess
from pathlib import Path
from uuid import uuid4

from sqlalchemy import create_engine, insert, text
from tmk_api.config import Settings
from tmk_api.db import LOCAL_USER_ID
from tmk_api.evaluation.cases import suite
from tmk_api.evaluation.replay import Fixture, fingerprint
from tmk_api.evaluation.reports import CaseResult, Experiment, Report, compare, metrics
from tmk_api.evaluation.runner import run_case
from tmk_api.models import EvaluationReport
from tmk_api.tasks.planner import PLANNER_PROMPT_VERSION
from tmk_core.gateway import DEFAULT_PROVIDERS


def parser():
    cli = argparse.ArgumentParser(prog="tmk_api.evaluation")
    commands = cli.add_subparsers(dest="command", required=True)
    commands.add_parser("list")
    run = commands.add_parser("run")
    run.add_argument("--provider", choices=DEFAULT_PROVIDERS, default="mock")
    run.add_argument("--model", default="")
    run.add_argument("--allow-live", action="store_true")
    run.add_argument("--case", action="append")
    run.add_argument(
        "--live-cohort", action="store_true", help="Use homogeneous live-compatible cases."
    )
    run.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    run.add_argument("--record-dir", type=Path)
    run.add_argument("--app-version")
    run.add_argument("--json", type=Path)
    run.add_argument(
        "--publish", action="store_true", help="Save results to the configured app DB."
    )
    replay = commands.add_parser("replay")
    replay.add_argument("fixture", type=Path)
    replay.add_argument("--json", type=Path)
    replay.add_argument("--publish", action="store_true")
    difference = commands.add_parser("compare")
    difference.add_argument("baseline", type=Path)
    difference.add_argument("candidate", type=Path)
    difference.add_argument("--thresholds", type=Path)
    difference.add_argument("--json", type=Path)
    return cli


def save(path, model):
    if path is not None:
        path.write_text(model.model_dump_json(indent=2) + "\n", encoding="utf-8")


def publish(report):
    engine = create_engine(Settings().database_url.get_secret_value(), hide_parameters=True)
    identifier = uuid4()
    try:
        with engine.begin() as conn:
            if conn.scalar(text("SELECT version_num FROM alembic_version")) != "0004":
                raise ValueError("Upgrade the application database before publishing.")
            conn.execute(
                insert(EvaluationReport).values(
                    id=identifier, owner_id=LOCAL_USER_ID, report=report.model_dump(mode="json")
                )
            )
    finally:
        engine.dispose()
    print(f"Published evaluation {identifier} to the application database.")


def passed(result):
    checks = result["checks"]
    if result["expect_objective_failure"]:
        return (
            result["execution_success"]
            and not result["task_success"]
            and not checks["objective_output"]
            and not checks["tool_arguments"]
            and all(
                value
                for key, value in checks.items()
                if key not in {"objective_output", "tool_arguments"}
            )
        )
    return all(checks.values())


def main():
    cli = parser()
    args = cli.parse_args()
    cases = {case.id: case for case in suite()}
    if args.command == "list":
        for case in cases.values():
            print(f"{case.id:<28} {case.category}")
        return 0
    if args.command == "compare":
        try:
            baseline, candidate = [
                Report.model_validate_json(path.read_bytes())
                for path in (args.baseline, args.candidate)
            ]
            thresholds = json.loads(args.thresholds.read_text()) if args.thresholds else None
            comparison = compare(baseline, candidate, thresholds)
        except ValueError as exc:
            cli.error(str(exc))
        save(args.json, comparison)
        for row in comparison.changes:
            mark = " regression" if row.regression else ""
            print(f"{row.metric:<28} {row.baseline} → {row.candidate}{mark}")
        return int(comparison.regressed)

    database_url = os.environ.get("EVALUATION_DATABASE_URL") or os.environ.get("TEST_DATABASE_URL")
    if not database_url:
        cli.error("Set EVALUATION_DATABASE_URL or TEST_DATABASE_URL to a dedicated PostgreSQL DB.")
    if args.command == "replay":
        fixture = Fixture.load(args.fixture)
        if fixture.case_id not in cases:
            cli.error("No matching evaluation case is installed.")
        selected = [cases[fixture.case_id]]
        model, provider, workers = "mock-v1", "mock", 1
    else:
        fixture = None
        if args.provider != "mock" and not args.allow_live:
            cli.error("Real-provider evaluation requires --allow-live and synthetic live cases.")
        if args.case and set(args.case) - cases.keys():
            cli.error("An unknown evaluation case was specified.")
        provider, workers = args.provider, args.workers
        model = args.model or DEFAULT_PROVIDERS[provider].default_model
        selected = [case for case in cases.values() if not args.case or case.id in args.case]
        if args.live_cohort or (provider != "mock" and not args.case):
            selected = [case for case in selected if case.live]
        if not selected or (provider != "mock" and any(not case.live for case in selected)):
            cli.error("No compatible live cases selected.")
        if args.record_dir:
            args.record_dir.mkdir(parents=True, exist_ok=True)
    source = "recorded" if fixture else "live" if provider != "mock" else "deterministic_mock"
    results = []
    for case in selected:
        record_dir = getattr(args, "record_dir", None)
        result, capture = run_case(
            database_url,
            case,
            provider=provider,
            model=model,
            workers=workers,
            record=bool(record_dir),
            fixture=fixture,
        )
        results.append(result)
        if capture is not None:
            save(record_dir / f"{case.id}.json", capture)
        failures = [key for key, value in result["checks"].items() if not value]
        print(
            f"{case.id:<28} {'PASS' if passed(result) else 'FAIL'}  "
            f"{result['status']}  {', '.join(failures)}"
        )
    git = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=False
    )
    report = Report(
        cases={case.id: fingerprint(case.model_dump(mode="json")) for case in selected},
        experiment=Experiment(
            provider=provider,
            model=model,
            planner_prompt_version=PLANNER_PROMPT_VERSION,
            application_version=getattr(args, "app_version", None) or git.stdout.strip() or "local",
            runtime={
                "workers": workers,
                "budgets": {case.id: case.budget.model_dump() for case in selected},
            },
            response_source=source,
        ),
        results=[CaseResult.model_validate(result) for result in results],
        metrics=metrics(results),
    )
    save(args.json, report)
    if args.publish:
        publish(report)
    for key, value in report.metrics.items():
        print(f"{key:<28} {value if value is not None else 'unavailable'}")
    return int(not all(map(passed, results)))


if __name__ == "__main__":
    raise SystemExit(main())
