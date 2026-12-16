import json
import unittest
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from beer4rec.api import app
from beer4rec.recommender import top_items


class ServiceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        cls.client.__enter__()
        cls.engine = app.state.engine

    @classmethod
    def tearDownClass(cls):
        cls.client.__exit__(None, None, None)

    def test_notebook_reference(self):
        reference = json.loads(Path("tests/reference_recommendations.json").read_text())
        self.assertEqual(self.engine.manifest["csv_sha256"], reference["csv_sha256"])
        self.assertEqual(self.engine.manifest["cutoff"], reference["cutoff"])
        for row in reference["users"]:
            with self.subTest(user=row["user_id"]):
                result = self.client.get(
                    "/recommendations", params={"user_id": row["user_id"], "k": 20}
                )
                self.assertEqual(result.status_code, 200)
                self.assertEqual([b["beer_id"] for b in result.json()["items"]], row["beer_ids"])

    def test_history_threshold(self):
        counts = self.engine.data["user_count"]
        for count, mode in [(0, "baseline"), (9, "baseline"), (10, "personal")]:
            user = int(np.flatnonzero(counts == count)[0])
            result = self.client.get("/recommendations", params={"user_id": user}).json()
            self.assertEqual(result["mode"], mode)
        result = self.client.get("/recommendations", params={"user_id": len(counts) + 1}).json()
        self.assertEqual(result["mode"], "baseline")

    def test_filters_and_history(self):
        user = 164
        result = self.client.get(
            "/recommendations",
            params={
                "user_id": user,
                "k": 20,
                "style": "American IPA",
                "abv_min": 5,
                "abv_max": 8,
            },
        ).json()
        self.assertTrue(result["items"])
        history = set(self.engine.catalog.reindex(self.engine.history[user].indices).beer_beerid)
        ids = [row["beer_id"] for row in result["items"]]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(set(ids).isdisjoint(history))
        for row in result["items"]:
            self.assertEqual(row["style"], "American IPA")
            self.assertTrue(5 <= row["abv"] <= 8)

    def test_empty_and_short_results(self):
        result = self.client.get("/recommendations", params={"user_id": 164, "style": "missing"})
        self.assertEqual(result.json()["items"], [])
        style = self.engine.catalog.beer_style.value_counts().idxmin()
        result = self.client.get(
            "/recommendations", params={"user_id": 999999, "style": style, "k": 20}
        )
        self.assertLess(len(result.json()["items"]), 20)

    def test_invalid_queries(self):
        for params in [
            {"user_id": -1},
            {"user_id": 164, "k": 21},
            {"user_id": 164, "k": 0},
            {"user_id": 164, "abv_min": 8, "abv_max": 5},
            {"user_id": 164, "abv_max": 101},
        ]:
            with self.subTest(params=params):
                self.assertEqual(
                    self.client.get("/recommendations", params=params).status_code, 422
                )

    def test_ties_use_item_id(self):
        items = np.array([9, 1, 7])
        self.assertEqual(top_items(items, np.ones(3), 2).tolist(), [1, 7])

    def test_health(self):
        self.assertEqual(self.client.get("/health").json()["status"], "ok")


if __name__ == "__main__":
    unittest.main()
