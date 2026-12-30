"""الخطوة 14: اختبار 2026 المولدة ببذرة جديدة، مرة واحدة فقط."""
import json, sys
from pathlib import Path
import joblib
import numpy as np

sys.path.insert(0, "ml_pipeline")
import demand as D
import features as F
import models_io
import train as T

out = Path("ml_pipeline/runs/final_test.json")
if out.exists():
    sys.exit("الاختبار النهائي نُفذ من قبل، ولا يعاد")
raw, links = F.load("data_fresh")
full = F.targets(F.features(F.clean(raw)[0], links))

def year2026(x, h):
    end = x.ts + np.timedelta64(30 * h, "m")
    return x[(x.ts.dt.year == 2026) & (end.dt.year == 2026)]

te = year2026(full, 1)
model = models_io.load("ml_pipeline/runs/xgboost.joblib")
res = {"seed": 2027, "rows": len(te),
       "crowd_xgboost": T.score(te, model.predict(T.F_X(te)).astype(int)),
       "crowd_persistence": T.score(te, te.level.map(F.LEVELS.index).to_numpy())}
intervals = json.load(open("ml_pipeline/runs/intervals.json"))
_frame_split = F.split
for target in ("occupancy", "arrivals"):
    for name, h in F.HORIZONS.items():
        F.split = lambda x, h=h: (x.head(0), year2026(x, h))
        _, part, cols = D.frame(full, target, name)
        prefix = "demand" if target == "occupancy" else "arrivals"
        p = np.clip(models_io.load(f"ml_pipeline/runs/{prefix}_xgboost_{name}.joblib").predict(part[cols]), 0, None)
        lo = part.zone_id.map(lambda z: intervals[f"{target}_{name}"][z][0]).to_numpy()
        hi = part.zone_id.map(lambda z: intervals[f"{target}_{name}"][z][1]).to_numpy()
        res[f"{target}_{name}"] = {**D.score(part.y, p), "last_value_mae": D.score(part.y, part[target])["mae"],
                                   "coverage80": round(float(((part.y >= p + lo) & (part.y <= p + hi)).mean()), 3)}
out.write_text(json.dumps(res, indent=1))
print(json.dumps(res))
