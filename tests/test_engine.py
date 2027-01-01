import sys, unittest
from pathlib import Path
import numpy as np, pandas as pd
ML = Path(__file__).resolve().parents[1] / "ml_pipeline"
sys.path[:0] = [str(Path(__file__).parent), str(ML)]
from client import TestClient
import engine, features as F, forecast as V
from api import app

AT = "2025-03-15 22:00"

class EngineTests(unittest.TestCase):
    def test_serving_matches_training(self):
        x, links = engine.store()
        full = F.targets(F.features(F.clean(x)[0], links))
        for h in F.HORIZONS:
            x = V.frame(full, "occupancy", h)
            rows = x[x.ts == pd.Timestamp(AT)].sort_values("zone_id")
            want = V.predict("occupancy", h, rows)
            got = [z["expected"] for z in engine.predict(f"occupancy_{h}", AT)["zones"]]
            np.testing.assert_allclose(got, want, atol=0.06)

    def test_batch_features_use_the_past_only(self):
        """خصائص الجدول الكامل تطابق حساباً لا يرى إلا الماضي."""
        x, links = engine.store()
        for at in (AT, "2026-03-14 22:00", "2026-07-10 05:30"):
            t = pd.Timestamp(at)
            past = F.features(F.clean(x[(x.ts <= t) & (x.ts > t - pd.Timedelta("8D"))])[0], links)
            want = past[past.ts == t].sort_values("zone_id")[F.REL].to_numpy(float)
            np.testing.assert_allclose(engine.at_time(at)[F.REL].to_numpy(float), want, atol=1e-9)

    def test_crowd_api(self):
        r = TestClient(app).get("/predict/crowd_30m", params={"at": AT}).json()
        self.assertEqual(len(r["zones"]), 10)
        for z in r["zones"]:
            self.assertAlmostEqual(sum(z["probabilities"].values()), 1, places=2)

    def test_errors(self):
        c = TestClient(app)
        self.assertEqual(c.get("/predict/nope", params={"at": AT}).status_code, 404)
        self.assertEqual(c.get("/predict/crowd_30m", params={"at": "2024-01-01"}).status_code, 422)

if __name__ == "__main__":
    unittest.main()

class AllocationTests(unittest.TestCase):
    def test_moves_staff_without_creating_them(self):
        import intel
        heads, eff, _ = intel.allocate(np.array([10, 2]), np.array([3, 9]), np.array([[0.0, 3.0], [3.0, 0.0]]))
        self.assertEqual(heads.sum(), 12)
        self.assertGreaterEqual(heads[1], 2)
        self.assertGreater(eff[0], 3)

class AnomalyTests(unittest.TestCase):
    def test_serving_uses_the_past_only(self):
        """نتيجة الخادم تطابق كشفاً لا يرى إلا ما قبل الوقت المطلوب."""
        import agent, anomaly
        x, moves = anomaly.prepared(str(engine.DATA)), anomaly.load_moves(engine.DATA)
        for at in (AT, "2026-09-18 15:00", "2026-03-14 22:00"):
            t = pd.Timestamp(at)
            near = lambda d: d[(d.ts <= t) & (d.ts > t - pd.Timedelta("40D"))]
            past = near(x).reset_index(drop=True)
            d = anomaly.detect(past, near(moves), anomaly.params())
            want = {z: bool(f) for z, f, ts in zip(past.zone_id, d.anomalous, past.ts) if ts == t}
            got = {z["zone_id"]: z["anomalous"] for z in agent.detect_anomalies(at)["zones"]}
            self.assertEqual(got, want)

    def test_every_alert_has_a_reason(self):
        import agent, anomaly
        d = agent.anomaly_table()[0]
        self.assertTrue((d.reason[d.anomalous] != "").all() and set(d.reason[d.anomalous]) <= set(anomaly.REASONS))
        self.assertLess(d.anomalous.mean(), .05)
