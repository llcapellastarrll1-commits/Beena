import sys, unittest
from pathlib import Path
import joblib, numpy as np, pandas as pd
ML = Path(__file__).resolve().parents[1] / "ml_pipeline"
sys.path.insert(0, str(ML))
import demand as D, engine, features as F, models_io
from api import app
from fastapi.testclient import TestClient

AT = "2025-03-15 22:00"

class EngineTests(unittest.TestCase):
    def test_serving_matches_training(self):
        x, links = engine.store()
        full = F.targets(F.features(F.clean(x)[0], links))
        for h in F.HORIZONS:
            _, va, cols = D.frame(full, "occupancy", h)
            rows = va[va.ts == pd.Timestamp(AT)].sort_values("zone_id")
            want = np.clip(models_io.load(ML / f"runs/demand_xgboost_{h}.joblib").predict(rows[cols]), 0, None)
            got = [z["expected"] for z in engine.predict(f"occupancy_{h}", AT)["zones"]]
            np.testing.assert_allclose(got, want, atol=0.06)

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
    def test_serving_matches_batch(self):
        import json, agent, anomaly
        x = anomaly.prepared(str(engine.DATA))
        flag = anomaly.detect(x, json.loads(anomaly.PARAMS.read_text()))[1]
        want = dict(zip(x.zone_id[x.ts == pd.Timestamp(AT)], flag[(x.ts == pd.Timestamp(AT)).to_numpy()]))
        got = {z["zone_id"]: z["anomalous"] for z in agent.detect_anomalies(AT)["zones"]}
        self.assertEqual(got, {k: bool(v) for k, v in want.items()})
