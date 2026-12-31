"""المرحلة 3 (الجزء 3): نتائج كل منطقة على البذور 3001-3005 مجمعة. النماذج مجمدة.
التشغيل: python ml_pipeline/zone_report.py"""
import json, sys, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, "ml_pipeline")
import demand as D
import features as F
import models_io
import robustness as R
import train as T

crowd = models_io.load("ml_pipeline/runs/xgboost.joblib")
occ = models_io.load("ml_pipeline/runs/demand_xgboost_30m.joblib")
rows, split = [], F.split
for seed in R.SEEDS:
    with tempfile.TemporaryDirectory() as folder:
        R.build(seed, folder)
        raw, links = F.load(folder)
    full = F.targets(F.features(F.clean(raw)[0], links))
    def year2026(x, h=1):
        end = x.ts + np.timedelta64(30, "m")
        return x.head(0), x[(x.ts.dt.year == 2026) & (end.dt.year == 2026)]
    te = year2026(full)[1]
    c = pd.DataFrame({"zone": te.zone_id.to_numpy(), "y": te.y_level.map(F.LEVELS.index).to_numpy(),
                      "now": te.level.map(F.LEVELS.index).to_numpy(),
                      "pred": crowd.predict(T.F_X(te)).astype(int)})
    F.split = year2026
    _, part, cols = D.frame(full, "occupancy", "30m")
    F.split = split
    err = np.abs(np.clip(occ.predict(part[cols]), 0, None) - part.y)
    rows.append((c, pd.DataFrame({"zone": part.zone_id.to_numpy(), "err": err.to_numpy(), "y": part.y.to_numpy()})))
    print(seed, "done", flush=True)
c = pd.concat([r[0] for r in rows])
o = pd.concat([r[1] for r in rows])
ratio = lambda num, den: round(float(num.sum() / den.sum()), 3) if den.sum() else None
out = {}
for z, g in c.groupby("zone"):
    hi, said = g.y >= 2, g.pred >= 2
    onset = hi & (g.now < 2)
    e = o[o.zone == z]
    out[z] = {"high_crit_rows": int(hi.sum()), "recall": ratio(said & hi, hi), "precision": ratio(said & hi, said),
              "onset_rows": int(onset.sum()), "onset_recall": ratio(said & onset, onset),
              "occupancy_30m_mae": round(float(e.err.mean()), 1), "wape": round(float(e.err.sum() / e.y.sum()), 4)}
Path("ml_pipeline/runs/zone_report.json").write_text(json.dumps(out, indent=1))
for z, v in out.items():
    print(z, v)
