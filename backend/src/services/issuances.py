"""Persistent forecast-issuance ledger and scoring eligibility.

Rules enforced here:

* Only forecasts issued *before* the first actual reading of their target date
  can score.  A later actual reading does not revive an ineligible forecast.
* For concurrent issuances sharing the same origin, only the first issued run
  counts; reruns are kept on file but never re-scored.
* Model selection reads only the most recent four scored pairs per horizon.
"""

from sqlalchemy import select

from src.domain.selection import RECENT_PAIR_LIMIT
from src.models.dataset import Dataset
from src.models.issuance import ForecastIssuance
from src.models.run import Run

SCORED = "scored"
EXCLUDED = "excluded"

REASON_LATE = "签发时首条实测已经存在，不参与计分。"
REASON_RERUN = "同日起点已有更早签发的预测，重跑不重复计分。"


def _actual_by_date(rows: list[dict]) -> dict[str, float]:
    return {row["date"]: row["liters"] for row in rows if row["liters"] is not None}


def first_origin_run(session, origin_date: str) -> Run | None:
    """Earliest issued run for an origin date; ties break on the run id."""

    run_id = session.execute(
        select(ForecastIssuance.run_id)
        .join(Run, Run.id == ForecastIssuance.run_id)
        .where(ForecastIssuance.origin_date == origin_date)
        .order_by(Run.created_at, Run.id)
        .limit(1)
    ).first()
    return session.get(Run, run_id[0]) if run_id else None


def register_issuance(session, run, rows: list[dict], handover_table: dict) -> None:
    """Persist the seven forecast cells of one run with their score status."""

    actuals = _actual_by_date(rows)
    origin_date = _origin_of(rows)
    earliest = first_origin_run(session, origin_date)
    is_first = earliest is None or (run.created_at, run.id) < (earliest.created_at, earliest.id)
    for row in handover_table["rows"]:
        target = row["date"]
        actual = actuals.get(target)
        if actual is not None:
            status, reason = EXCLUDED, REASON_LATE
        elif not is_first:
            status, reason = EXCLUDED, REASON_RERUN
        else:
            status, reason = SCORED, None
        session.add(_cell(run, origin_date, row, target, actual, status, reason))


def _cell(run, origin_date, row, target, actual, status, reason) -> ForecastIssuance:
    return ForecastIssuance(
        run_id=run.id, dataset_id=run.dataset_id, origin_date=origin_date,
        target_date=target, step=row["step"], issued_at=run.created_at,
        hw_forecast=row["hw_liters"], naive_forecast=row["naive_liters"],
        actual_liters=actual, score_status=status, exclude_reason=reason,
        snapshots={"selected_model": row["selected_model"], "selection_basis": row["selection_basis"]},
    )


def _origin_of(rows: list[dict]) -> str:
    observed = [row["date"] for row in rows if row["liters"] is not None]
    return max(observed)


def score_pending(session) -> list[ForecastIssuance]:
    """Match newly arrived actual readings onto still-unmatched scored cells."""

    pending = session.scalars(
        select(ForecastIssuance)
        .where(ForecastIssuance.score_status == SCORED, ForecastIssuance.actual_liters.is_(None))
        .order_by(ForecastIssuance.id)
    ).all()
    matched = []
    for issuance in pending:
        run = session.get(Run, issuance.run_id)
        dataset_rows = run and _dataset_rows(session, run.dataset_id)
        if not dataset_rows:
            continue
        actual = _actual_by_date(dataset_rows).get(issuance.target_date)
        if actual is not None:
            issuance.actual_liters = actual
            matched.append(issuance)
    return matched


def _dataset_rows(session, dataset_id: int) -> list[dict]:
    dataset = session.get(Dataset, dataset_id)
    return dataset.rows if dataset else []


def recent_scored_pairs(session, limit: int = RECENT_PAIR_LIMIT) -> list[dict]:
    """Scored, actual-matched pairs: at most ``limit`` most recent per horizon."""

    rows = session.scalars(
        select(ForecastIssuance)
        .where(ForecastIssuance.score_status == SCORED,
               ForecastIssuance.actual_liters.is_not(None))
        .order_by(ForecastIssuance.target_date.desc(), ForecastIssuance.origin_date.desc())
    ).all()
    pairs, counts = [], {}
    for issuance in rows:
        seen = counts.get(issuance.step, 0)
        if seen >= limit:
            continue
        counts[issuance.step] = seen + 1
        pairs.append({
            "origin": issuance.origin_date, "target": issuance.target_date, "step": issuance.step,
            "actual": issuance.actual_liters, "holt_winters": issuance.hw_forecast,
            "seasonal_naive": issuance.naive_forecast,
        })
    return pairs


def ledger_rows(session) -> list[dict]:
    issuances = session.scalars(
        select(ForecastIssuance).order_by(ForecastIssuance.id)
    ).all()
    rows = []
    for item in issuances:
        hw_error = item.hw_forecast - item.actual_liters if item.actual_liters is not None else None
        naive_error = item.naive_forecast - item.actual_liters if item.actual_liters is not None else None
        rows.append({
            "origin_date": item.origin_date, "target_date": item.target_date, "step": item.step,
            "run_id": item.run_id, "issued_at": item.issued_at, "score_status": item.score_status,
            "exclude_reason": item.exclude_reason, "actual_liters": item.actual_liters,
            "hw_liters": item.hw_forecast, "naive_liters": item.naive_forecast,
            "hw_error_liters": hw_error, "naive_error_liters": naive_error,
        })
    return rows
