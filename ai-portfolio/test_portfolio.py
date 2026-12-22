import unittest
from retrieve import SearchIndex, DEMO, evaluate
import telemetry
import vision
from fastapi.testclient import TestClient
from api import app

class PortfolioTests(unittest.TestCase):
    def test_retrieval(self):
        self.assertEqual(evaluate()["accuracy"], 1)
        self.assertEqual(SearchIndex(DEMO).search("neutrino astrophysics")["status"], "insufficient_evidence")

    def test_retrieval_errors(self):
        with self.assertRaises(ValueError):
            SearchIndex({})
        with self.assertRaises(ValueError):
            SearchIndex(DEMO).search(" ")

    def test_vision(self):
        _, metrics, x, y = vision.train()
        self.assertGreater(metrics["accuracy"], .9)
        self.assertIn(int(y[0]), [entry["digit"] for entry in vision.predict(x[0])["top3"]])
        with self.assertRaises(ValueError):
            vision.predict([17]*64)

    def test_telemetry(self):
        self.assertGreater(telemetry.train()[2]["roc_auc"], .9)
        self.assertTrue(telemetry.predict([65, 450, 8, 500])["alert"])
        with self.assertRaises(ValueError):
            telemetry.predict([1, 2, -1, 4])

    def test_api(self):
        client = TestClient(app)
        self.assertEqual(client.get("/health").status_code, 200)
        self.assertEqual(client.post("/retrieve", json={"query":"database backups"}).status_code, 200)
        self.assertEqual(client.post("/digit", json={"pixels":[0]*64}).status_code, 200)
        self.assertEqual(client.post("/digit", json={"pixels":[0]*63}).status_code, 422)
        self.assertEqual(client.post("/anomaly", json={"cpu_pct":65, "latency_ms":450, "error_pct":8, "requests_per_sec":500}).status_code, 200)

if __name__ == "__main__":
    unittest.main()
