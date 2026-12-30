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
    def test_never_exceeds_available(self):
        import ops
        got = ops.allocate(np.array([10, 2]), np.array([3, 5]), 8)
        self.assertLessEqual(got.sum(), 8)
        self.assertGreaterEqual(got[1], 0)
        self.assertEqual(int(np.maximum(np.array([10, 2]) - got, 0).sum()), 4)
