"""يقارن النطاق القديم والجديد على بذور جديدة، كل الأوقات وأوقات الزحام (أعلى 10% توقعاً لكل منطقة)."""
import json, sys, tempfile
from pathlib import Path
import numpy as np
sys.path.insert(0, "ml_pipeline")
import demand as D
import features as F
import models_io
import robustness as R

old = json.load(open("ml_pipeline/runs/intervals.json"))
new = json.load(open("ml_pipeline/runs/intervals_rel.json"))
res, _split = {}, F.split
for seed, factor in [(4001, 1.0), (4002, 1.0), (4003, 1.0), (4006, 1.25)]:
    with tempfile.TemporaryDirectory() as folder:
        R.build(seed, folder, factor)
        raw, links = F.load(folder)
    full = F.targets(F.features(F.clean(raw)[0], links))
    for target in ("occupancy", "arrivals"):
        for name, h in F.HORIZONS.items():
            def year2026(x, h=h):
                end = x.ts + np.timedelta64(30 * h, "m")
                return x.head(0), x[(x.ts.dt.year == 2026) & (end.dt.year == 2026)]
            F.split = lambda x, _h=1: year2026(x)
            _, part, cols = D.frame(full, target, name)
            F.split = _split
            prefix = "demand" if target == "occupancy" else "arrivals"
            p = np.clip(models_io.load(f"ml_pipeline/runs/{prefix}_xgboost_{name}.joblib").predict(part[cols]), 0, None)
            z, y = part.zone_id.to_numpy(), part.y.to_numpy()
            busy = np.zeros(len(part), bool)
            for zone in np.unique(z):
                m = z == zone
                busy[m] = p[m] >= np.quantile(p[m], .9)
            key, row = f"{target}_{name}", {}
            for label, q in (("old", old[key]), ("new", new[key])):
                q0, q1 = (np.array([q[k][i] for k in z]) for i in (0, 1))
                lo, hi = (p + q0, p + q1) if label == "old" else models_io.bounds(p, (q0, q1))
                cov = (y >= lo) & (y <= hi)
                row[label] = {"all": round(float(cov.mean()), 3), "busy": round(float(cov[busy].mean()), 3),
                              "width": round(float((hi - lo).mean()))}
            res.setdefault(key, {})[str(seed)] = row
    print(seed, "done", flush=True)
Path("ml_pipeline/runs/interval_check.json").write_text(json.dumps(res, indent=1))
for k, v in res.items():
    for label in ("old", "new"):
        normal = [v[s][label] for s in ("4001", "4002", "4003")]
        print(k, label, {m: round(float(np.mean([x[m] for x in normal])), 3) for m in ("all", "busy", "width")},
              "stress", v["4006"][label])
