"""المرحلة 3 (الجزء 1): ثبات النماذج المجمدة على بيانات جديدة. لا تدريب ولا ضبط.
التشغيل: python ml_pipeline/robustness.py"""
import json, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, "ml_pipeline")
sys.path.insert(0, "simulator")
import demand as D
import features as F
import generate as G
import models_io
import train as T

SEEDS = [3001, 3002, 3003, 3004, 3005]
STRESS_SEED, STRESS = 3006, 1.25  # طلب 2026 أعلى بـ25%

def build(seed, folder, factor=1.0):
    base = G.month_totals
    def scaled(d):
        res = base(d)
        for tot, _ in res.values():
            keys = [k for k in tot.index if k[0] == 2026]
            tot[keys] = (tot[keys] * factor).round().astype(int)
        return res
    G.month_totals = scaled
    argv, sys.argv = sys.argv, ["generate.py", "--seed", str(seed), "--out", folder]
    try:
        G.main()
    finally:
        sys.argv, G.month_totals = argv, base

def evaluate(folder):
    raw, links = F.load(folder)
    full = F.targets(F.features(F.clean(raw)[0], links))
    def year2026(x, h):
        end = x.ts + np.timedelta64(30 * h, "m")
        return x[(x.ts.dt.year == 2026) & (end.dt.year == 2026)]
    te = year2026(full, 1)
    pred = models_io.load("ml_pipeline/runs/xgboost.joblib").predict(T.F_X(te)).astype(int)
    now = te.level.map(F.LEVELS.index).to_numpy()
    res = {"crowd": T.score(te, pred), "persistence": T.score(te, now),
           "high_crit_share": round(float(te.y_level.isin(F.LEVELS[2:]).mean()), 4),
           "by_zone": {}, "unseen_events": {}}
    for z in sorted(te.zone_id.unique()):
        m = (te.zone_id == z).to_numpy()
        y = te.y_level[m].map(F.LEVELS.index).to_numpy()
        hi = y >= 2
        res["by_zone"][z] = {"high_crit_rows": int(hi.sum()),
                             "recall": round(float((pred[m][hi] >= 2).mean()), 4) if hi.any() else None}
    scen = pd.read_csv(f"{folder}/crowd_density.csv", usecols=["ts", "zone_id", "scenario"], parse_dates=["ts"])
    scen = te[["ts", "zone_id"]].merge(scen, on=["ts", "zone_id"], how="left").scenario
    for kind in ("gate_closure", "compound"):  # لم تظهر في التدريب 2024
        m = scen.str.contains(kind).to_numpy()
        res["unseen_events"][kind] = {"rows": int(m.sum()), **T.score(te[m], pred[m])}
    _split = F.split
    for target in ("occupancy", "arrivals"):
        for name, h in F.HORIZONS.items():
            F.split = lambda x, h=h: (x.head(0), year2026(x, h))
            _, part, cols = D.frame(full, target, name)
            prefix = "demand" if target == "occupancy" else "arrivals"
            p = np.clip(models_io.load(f"ml_pipeline/runs/{prefix}_xgboost_{name}.joblib").predict(part[cols]), 0, None)
            iv = json.load(open("ml_pipeline/runs/intervals.json"))[f"{target}_{name}"]
            lo, hi = (part.zone_id.map(lambda z: iv[z][i]).to_numpy() for i in (0, 1))
            res[f"{target}_{name}"] = {"mae": D.score(part.y, p)["mae"],
                                       "last_value_mae": D.score(part.y, part[target])["mae"],
                                       "coverage80": round(float(((part.y >= p + lo) & (part.y <= p + hi)).mean()), 3)}
    F.split = _split
    return res

def main():
    path = Path("ml_pipeline/runs/robustness.json")
    out = json.loads(path.read_text()) if path.exists() else {}
    for seed, factor in [(s, 1.0) for s in SEEDS] + [(STRESS_SEED, STRESS)]:
        if str(seed) in out:  # يكمل من آخر بذرة محفوظة
            continue
        with tempfile.TemporaryDirectory() as folder:
            build(seed, folder, factor)
            out[str(seed)] = {"demand_factor": factor, **evaluate(folder)}
        path.write_text(json.dumps(out, indent=1))
        print(seed, factor, out[str(seed)]["crowd"], flush=True)

if __name__ == "__main__":
    main()
