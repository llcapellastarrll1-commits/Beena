"""الاختبار النهائي لـv3 على 15 عالماً جديداً (2026)، مرة واحدة. لا ضبط بعده."""
import json, sys
import numpy as np
import pandas as pd
sys.path.insert(0, "ml_pipeline")
import features as F
import forecast as V
import train as T
import worlds as W
from train_v3 import CODE, onset_scores, ready, trend

out = V.RUNS / "test.json"
if out.exists():
    sys.exit("نُفذ من قبل")
res, conf_rows = {}, []
for name, kw in W.TEST.items():
    v = ready(name, kw, 2026)
    p, k = V.crowd(v)
    y, now = v.y_level.map(CODE).to_numpy(), v.level.map(CODE).to_numpy()
    r = {"crowd": {**T.score(v, k), **onset_scores(v, k)}, "trend": {**T.score(v, trend(v)), **onset_scores(v, trend(v))},
         "persistence": {**T.score(v, now), **onset_scores(v, now)}, "zones": {}}
    for z in sorted(v.zone_id.unique()):
        m = (v.zone_id == z).to_numpy()
        hi, said = m & (y >= 2), m & (k >= 2)
        r["zones"][z] = [int(hi.sum()), int((hi & said).sum()), int(said.sum())]
    c = V.confidence(k, p.max(1))
    conf_rows.append(pd.DataFrame({"tag": name.split("_")[1], "k": k, "c": c, "ok": k == y}))
    full = W.world(name, 2026, **kw)
    for target in ("occupancy", "arrivals"):
        for h in F.HORIZONS:
            x = V.frame(full, target, h)
            x = x[x.ts.dt.year == 2026].dropna(subset=V.COLS + ["y"])
            pred, true, cap = V.predict(target, h, x), x[f"y_{target}_{h}"].to_numpy(), x.effective_capacity.to_numpy()
            lo, hi = V.bounds(target, h, x.zone_id, pred, cap)
            ok = (true >= lo) & (true <= hi)
            busy = np.zeros(len(x), bool)
            for z in x.zone_id.unique():
                m = (x.zone_id == z).to_numpy()
                busy[m] = pred[m] >= np.quantile(pred[m], .9)
            r[f"{target}_{h}"] = {"mae": round(float(np.abs(pred - true).mean()), 1), "last_value_mae": round(float(np.abs(x[target] - true).mean()), 1),
                                  "last_week_mae": round(float(np.abs(x.same_week_rel * cap - true).mean()), 1),
                                  "coverage80": round(float(ok.mean()), 3), "coverage80_busy": round(float(ok[busy].mean()), 3)}
    res[name] = r
    print(name, "model", r["crowd"], "\n   trend", r["trend"], flush=True)
summary = {}
for tag in ("base", "minus20", "plus20"):
    runs = [v for n, v in res.items() if n.endswith("_" + tag)]
    summary[tag] = {part: {m: round(float(np.mean([v[part][m] for v in runs])), 4) for m in runs[0][part]} for part in runs[0] if part != "zones"}
c = pd.concat(conf_rows)
c["bin"] = pd.cut(c.c, [0, .7, .9, 1])
cal = {f"{'high' if g else 'low'}|{b}": [len(d), round(float(d.c.mean()), 3), round(float(d.ok.mean()), 3)]
       for (g, b), d in c.groupby([c.k >= 2, "bin"], observed=True)}
out.write_text(json.dumps({"summary": summary, "confidence": cal, "worlds": res}, indent=1))
print(json.dumps(summary, indent=1)); print(cal)
