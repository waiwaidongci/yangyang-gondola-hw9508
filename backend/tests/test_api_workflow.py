"""HTTP-level smoke test for the selection-aware handover workflow."""

import os
import tempfile
import unittest

_DB_DIR = tempfile.TemporaryDirectory()
os.environ["DATABASE_URL"] = f"sqlite:///{_DB_DIR.name}/api-test.db"
os.environ["SEED_DEMO"] = "false"
os.environ["JWT_SECRET"] = "test-secret"

from fastapi.testclient import TestClient  # noqa: E402

from src.config.database import Base, engine  # noqa: E402
from src.domain.fixtures import demo_csv  # noqa: E402
from src.main import app  # noqa: E402
from src.services.execution import claim, execute  # noqa: E402
from src.utils.security import hash_password  # noqa: E402
from src.models.account import Account  # noqa: E402
from src.config.database import Session  # noqa: E402


class HandoverApiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        Base.metadata.create_all(bind=engine)
        with Session() as session:
            session.add_all([
                Account(email="admin@demo.local", role="admin", password_hash=hash_password("Demo-2611!")),
                Account(email="analyst@demo.local", role="analyst", password_hash=hash_password("Demo-2611!")),
            ])
            session.commit()
        cls.client = TestClient(app)

    def _token(self, email):
        response = self.client.post("/api/auth/login", json={"email": email, "password": "Demo-2611!"})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()["access_token"]

    def test_full_workflow_handover_carries_selection_and_exports(self):
        analyst = {"Authorization": f"Bearer {self._token('analyst@demo.local')}"}
        admin = {"Authorization": f"Bearer {self._token('admin@demo.local')}"}

        imported = self.client.post("/api/datasets", headers=analyst,
                                    json={"name": "api-smoke.csv", "csv": demo_csv()})
        self.assertEqual(imported.status_code, 201, imported.text)
        dataset_id = imported.json()["id"]

        created = self.client.post("/api/runs", headers=analyst,
                                   json={"dataset_id": dataset_id, "label": "api 冒烟", "settings": {}})
        self.assertEqual(created.status_code, 202, created.text)
        run_id = created.json()["id"]
        execute(claim())  # 测试环境内同步执行 worker 取队与计算。

        detail = self.client.get(f"/api/runs/{run_id}", headers=analyst)
        self.assertEqual(detail.status_code, 200, detail.text)
        body = detail.json()
        self.assertEqual(body["status"], "completed")
        keys = {table["key"] for table in body["result"]["tables"]}
        self.assertEqual(keys, {
            "staging_handover", "model_selection", "backtest_accuracy",
            "rolling_backtest", "fit_state", "forecast_ledger",
        })
        handover = next(t for t in body["result"]["tables"] if t["key"] == "staging_handover")
        for row in handover["rows"]:
            self.assertIn(row["selected_model"], ("holt_winters", "seasonal_naive"))
            self.assertTrue(row["selection_basis"])
            self.assertIsNotNone(row["hw_liters"])
            self.assertIsNotNone(row["naive_liters"])

        # 未审批不得下载。
        blocked = self.client.get(f"/api/runs/{run_id}/export/staging_handover", headers=analyst)
        self.assertEqual(blocked.status_code, 409)

        review = self.client.post(f"/api/runs/{run_id}/review", headers=admin,
                                  json={"decision": "approved", "note": "同意按选用模型备水。"})
        self.assertEqual(review.status_code, 201, review.text)

        exported = self.client.get(f"/api/runs/{run_id}/export/staging_handover", headers=analyst)
        self.assertEqual(exported.status_code, 200)
        self.assertIn("attachment", exported.headers["content-disposition"])
        self.assertTrue(exported.text.startswith("﻿"))
        self.assertIn("季节平滑", exported.text)
        self.assertIn("selection_basis", exported.text)

        ledger = self.client.get(f"/api/runs/{run_id}/export/forecast_ledger", headers=analyst)
        self.assertEqual(ledger.status_code, 200)
        self.assertIn("score_status", ledger.text)
        self.assertIn("scored", ledger.text)

        selection = self.client.get(f"/api/runs/{run_id}/export/model_selection", headers=analyst)
        self.assertEqual(selection.status_code, 200)
        self.assertIn("selection_basis", selection.text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
