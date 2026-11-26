"""End-to-end tests for the issuance ledger and scoring eligibility.

Uses a file-backed SQLite database plus the real worker ``claim``/``execute``
path, so no Redis or MySQL is required.  Each scenario shifts the demo ledger
in time so issuance origins never collide across tests.
"""

import os
import tempfile
import unittest
from datetime import date, timedelta

_DB_DIR = tempfile.TemporaryDirectory()
os.environ["DATABASE_URL"] = f"sqlite:///{_DB_DIR.name}/issuance-test.db"
os.environ["SEED_DEMO"] = "false"

from sqlalchemy import select  # noqa: E402

from src.config.database import Base, Session, engine  # noqa: E402
from src.constants.workflow import RunStatus  # noqa: E402
from src.domain.fixtures import demo_rows  # noqa: E402
from src.models.account import Account  # noqa: E402
from src.models.dataset import Dataset  # noqa: E402
from src.models.issuance import ForecastIssuance  # noqa: E402
from src.models.run import Run  # noqa: E402
from src.services import issuances  # noqa: E402
from src.services.catalog import add_dataset  # noqa: E402
from src.services.execution import claim, execute  # noqa: E402
from src.utils.security import hash_password  # noqa: E402
from src.utils.time import utc_stamp  # noqa: E402


def table(result, key):
    return next(item for item in result["tables"] if item["key"] == key)


def shifted_rows(days):
    rows = []
    for row in demo_rows():
        moved = dict(row)
        moved["date"] = (date.fromisoformat(row["date"]) + timedelta(days=days)).isoformat()
        rows.append(moved)
    return rows


def advance_one_day(rows, actual=1234.5):
    """First pending day becomes a known holdout day; a new pending day appends."""

    updated = [dict(row) for row in rows]
    first_pending = next(row for row in updated if row["liters"] is None)
    first_pending["split"] = "holdout"
    first_pending["liters"] = actual
    last_day = date.fromisoformat(updated[-1]["date"])
    updated.append({"date": (last_day + timedelta(days=1)).isoformat(), "split": "pending", "liters": None})
    return updated


class IssuanceWorkflowTest(unittest.TestCase):
    def setUp(self):
        # Each scenario starts from an empty ledger so issuances never cross tests.
        Base.metadata.drop_all(bind=engine)
        Base.metadata.create_all(bind=engine)
        with Session.begin() as session:
            account = Account(email="analyst@test.local", role="analyst",
                              password_hash=hash_password("secret"))
            session.add(account)
            session.flush()
            self.owner_id = account.id

    def _add_dataset(self, rows, name):
        with Session.begin() as session:
            return add_dataset(session, name, rows, self.owner_id).id

    def _queue_run(self, dataset_id, stamp):
        with Session.begin() as session:
            run = Run(label=f"run-{stamp}", dataset_id=dataset_id, created_by=self.owner_id,
                      created_at=stamp, status=RunStatus.QUEUED, settings={})
            session.add(run)
            session.flush()
            run_id = run.id
        job = claim()
        self.assertIsNotNone(job)
        self.assertEqual(job[0], run_id)
        execute(job)
        with Session() as session:
            return session.get(Run, run_id)

    def test_first_run_falls_back_and_records_seven_scored_cells(self):
        rows = shifted_rows(0)
        dataset_id = self._add_dataset(rows, "ledger-demo-1.csv")
        run = self._queue_run(dataset_id, "2026-11-20T01:00:00+00:00")
        self.assertEqual(run.status, RunStatus.COMPLETED, run.error)
        handover = table(run.result, "staging_handover")
        self.assertTrue(all(row["selected_model"] == "holt_winters" for row in handover["rows"]))
        self.assertTrue(all(row["used_pairs"] == 0 for row in handover["rows"]))
        ledger = table(run.result, "forecast_ledger")
        self.assertEqual(len(ledger["rows"]), 7)
        self.assertTrue(all(row["score_status"] == "scored" for row in ledger["rows"]))
        self.assertTrue(all(row["actual_liters"] is None for row in ledger["rows"]))
        origin = max(row["date"] for row in rows if row["liters"] is not None)
        with Session() as session:
            stored = session.scalars(select(ForecastIssuance)).all()
            self.assertEqual({item.origin_date for item in stored}, {origin})

    def test_actuals_match_only_pre_issued_forecasts_and_feed_selection(self):
        rows = shifted_rows(100)
        dataset_id = self._add_dataset(rows, "ledger-demo-2.csv")
        first = self._queue_run(dataset_id, "2027-02-28T01:00:00+00:00")
        first_targets = [row["date"] for row in table(first.result, "staging_handover")["rows"]]

        updated = advance_one_day(rows)
        with Session.begin() as session:
            dataset = session.get(Dataset, dataset_id)
            dataset.rows = updated
            dataset.checksum = "updated-checksum-2"

        second = self._queue_run(dataset_id, "2027-03-01T01:00:00+00:00")
        self.assertEqual(second.status, RunStatus.COMPLETED, second.error)
        with Session() as session:
            first_cells = session.scalars(
                select(ForecastIssuance).where(ForecastIssuance.run_id == first.id)
                .order_by(ForecastIssuance.step)).all()
            # The step-1 forecast was issued before the first actual of that day.
            self.assertEqual(first_cells[0].target_date, first_targets[0])
            self.assertEqual(first_cells[0].actual_liters, 1234.5)
            self.assertEqual(first_cells[0].score_status, "scored")
            # Longer horizons still await their actuals.
            self.assertIsNone(first_cells[-1].actual_liters)

            pairs = issuances.recent_scored_pairs(session)
            self.assertEqual(len(pairs), 1)
            self.assertEqual(pairs[0]["step"], 1)
            self.assertEqual(pairs[0]["target"], first_targets[0])

        # Only one matched pair exists -> every horizon still falls back.
        handover = table(second.result, "staging_handover")
        self.assertTrue(all(row["used_pairs"] in (0, 1) for row in handover["rows"]))
        step_one = next(row for row in handover["rows"] if row["step"] == 1)
        self.assertEqual(step_one["eligible_pairs"], 1)
        self.assertEqual(step_one["selected_model"], "holt_winters")
        self.assertIn("不足", step_one["selection_basis"])
        self.assertTrue(any("不足四对" in warning for warning in second.result["warnings"]))

    def test_rerun_same_origin_is_kept_but_never_scored(self):
        rows = shifted_rows(200)
        dataset_id = self._add_dataset(rows, "ledger-demo-3.csv")
        first = self._queue_run(dataset_id, "2027-06-08T01:00:00+00:00")
        rerun = self._queue_run(dataset_id, "2027-06-08T05:00:00+00:00")
        self.assertEqual(rerun.status, RunStatus.COMPLETED)
        with Session() as session:
            rerun_cells = session.scalars(
                select(ForecastIssuance).where(ForecastIssuance.run_id == rerun.id)).all()
            self.assertEqual(len(rerun_cells), 7)
            self.assertTrue(all(cell.score_status == "excluded" for cell in rerun_cells))
            self.assertTrue(all("重跑" in (cell.exclude_reason or "") for cell in rerun_cells))
            first_cells = session.scalars(
                select(ForecastIssuance).where(ForecastIssuance.run_id == first.id)).all()
            self.assertTrue(all(cell.score_status == "scored" for cell in first_cells))

    def test_same_timestamp_concurrent_issuances_keep_only_lowest_run_id(self):
        rows = shifted_rows(300)
        dataset_id = self._add_dataset(rows, "ledger-demo-4.csv")
        stamp = "2027-09-16T01:00:00+00:00"
        run_a = self._queue_run(dataset_id, stamp)
        run_b = self._queue_run(dataset_id, stamp)
        self.assertLess(run_a.id, run_b.id)
        with Session() as session:
            cells = session.scalars(select(ForecastIssuance)).all()
            scored_runs = {cell.run_id for cell in cells if cell.score_status == "scored"}
            excluded_runs = {cell.run_id for cell in cells if cell.score_status == "excluded"}
            self.assertEqual(scored_runs, {run_a.id})
            self.assertEqual(excluded_runs, {run_b.id})

    def test_forecast_issued_after_actual_arrived_cannot_score(self):
        rows = shifted_rows(400)
        dataset_id = self._add_dataset(rows, "ledger-demo-5.csv")
        with Session.begin() as session:
            dataset = session.get(Dataset, dataset_id)
            run = Run(label="late", dataset_id=dataset_id, created_by=self.owner_id,
                      created_at=utc_stamp(), status=RunStatus.RUNNING, settings={})
            session.add(run)
            session.flush()
            # Handover targets deliberately point inside the already-known holdout.
            known_dates = [r["date"] for r in rows if r["liters"] is not None]
            handover_table = {
                "rows": [
                    {"date": known_dates[-7 + step - 1], "step": step,
                     "hw_liters": 900.0, "naive_liters": 950.0,
                     "selected_model": "holt_winters", "selection_basis": "测试"}
                    for step in range(1, 8)
                ]
            }
            issuances.register_issuance(session, run, dataset.rows, handover_table)
            cells = session.scalars(select(ForecastIssuance)
                                    .where(ForecastIssuance.run_id == run.id)).all()
            self.assertTrue(all(cell.score_status == "excluded" for cell in cells))
            self.assertTrue(all("首条实测" in (cell.exclude_reason or "") for cell in cells))
            self.assertTrue(all(cell.actual_liters is not None for cell in cells))

    def test_persisted_result_keeps_original_selection_after_later_actuals(self):
        rows = shifted_rows(500)
        dataset_id = self._add_dataset(rows, "ledger-demo-6.csv")
        first = self._queue_run(dataset_id, "2027-12-25T01:00:00+00:00")
        original_rows = [dict(row) for row in table(first.result, "staging_handover")["rows"]]

        updated = advance_one_day(rows)
        with Session.begin() as session:
            dataset = session.get(Dataset, dataset_id)
            dataset.rows = updated
            dataset.checksum = "updated-checksum-6"
        self._queue_run(dataset_id, "2027-12-26T01:00:00+00:00")

        with Session() as session:
            reloaded = table(session.get(Run, first.id).result, "staging_handover")
            self.assertEqual(reloaded["rows"], original_rows)

    def test_database_allows_one_scored_cell_per_origin_target(self):
        from sqlalchemy.exc import IntegrityError

        rows = shifted_rows(600)
        dataset_id = self._add_dataset(rows, "ledger-demo-7.csv")
        run_id = self._queue_run(dataset_id, "2028-04-04T01:00:00+00:00").id
        with Session() as session:
            session.add(ForecastIssuance(
                run_id=run_id, dataset_id=dataset_id, origin_date="2028-04-03",
                target_date="2028-04-10", step=7, issued_at="2028-04-04T01:00:00+00:00",
                hw_forecast=10.0, naive_forecast=11.0, actual_liters=None,
                score_status="scored", exclude_reason=None, snapshots={},
            ))
            session.commit()

        with Session() as session:
            session.add(ForecastIssuance(
                run_id=run_id, dataset_id=dataset_id, origin_date="2028-04-03",
                target_date="2028-04-10", step=7, issued_at="2028-04-04T02:00:00+00:00",
                hw_forecast=12.0, naive_forecast=13.0, actual_liters=None,
                score_status="scored", exclude_reason=None, snapshots={},
            ))
            with self.assertRaises(IntegrityError):
                session.commit()
            session.rollback()

        # Excluded cells for the same origin/target stay allowed (留底不冲突）。
        with Session() as session:
            session.add(ForecastIssuance(
                run_id=run_id, dataset_id=dataset_id, origin_date="2028-04-03",
                target_date="2028-04-10", step=7, issued_at="2028-04-04T03:00:00+00:00",
                hw_forecast=14.0, naive_forecast=15.0, actual_liters=None,
                score_status="excluded", exclude_reason="重跑", snapshots={},
            ))
            session.commit()


if __name__ == "__main__":
    unittest.main(verbosity=2)
