"""Read persisted evaluation reports in the local workstation."""

from datetime import datetime
from uuid import UUID

from fastapi import APIRouter, HTTPException, Query
from sqlalchemy import select
from tmk_api.db import LOCAL_USER_ID
from tmk_api.evaluation.reports import Comparison, Experiment, Report, compare
from tmk_api.models import EvaluationReport
from tmk_core.tools import Schema


class Summary(Schema):
    id: UUID
    created_at: datetime
    suite: str
    case_count: int
    experiment: Experiment
    metrics: dict[str, float | None]


def evaluation_routes(sessions):
    router = APIRouter(prefix="/api/observability/evaluations")

    async def read(report_id):
        async with sessions() as session:
            report = await session.scalar(
                select(EvaluationReport.report).where(
                    EvaluationReport.id == report_id, EvaluationReport.owner_id == LOCAL_USER_ID
                )
            )
        if report is None:
            raise HTTPException(404, "Evaluation report not found.")
        return Report.model_validate(report)

    @router.get("", response_model=list[Summary])
    async def history(limit: int = Query(25, ge=1, le=100), offset: int = Query(0, ge=0)):
        statement = (
            select(
                EvaluationReport.id,
                EvaluationReport.created_at,
                EvaluationReport.report["suite"],
                EvaluationReport.report["experiment"],
                EvaluationReport.report["metrics"],
                EvaluationReport.report["cases"],
            )
            .where(EvaluationReport.owner_id == LOCAL_USER_ID)
            .order_by(EvaluationReport.created_at.desc(), EvaluationReport.id.desc())
            .limit(limit)
            .offset(offset)
        )
        async with sessions() as session:
            rows = await session.execute(statement)
            return [
                Summary(
                    id=row[0],
                    created_at=row[1],
                    suite=row[2],
                    experiment=Experiment.model_validate(row[3]),
                    metrics=row[4],
                    case_count=len(row[5]),
                )
                for row in rows
            ]

    @router.get("/compare", response_model=Comparison)
    async def comparison(baseline: UUID, candidate: UUID):
        try:
            return compare(await read(baseline), await read(candidate))
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None

    @router.get("/{report_id}", response_model=Report)
    async def detail(report_id: UUID):
        return await read(report_id)

    return router
