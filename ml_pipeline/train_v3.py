"""تدريب v3 على عوالم متنوعة. التشغيل: python ml_pipeline/train_v3.py crowd | demand | calibrate"""
import json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, "ml_pipeline")
import features as F
import forecast as V
import train as T
import worlds as W
from sklearn.isotonic import IsotonicRegression
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier, XGBRegressor

V.RUNS.mkdir(exist_ok=True)
CODE = {v: i for i, v in enumerate(F.LEVELS)}

def ready(name, kw, year, h=1):
    x = W.world(name, year, **kw)
    return x[(x.ts.dt.year == year) & x.ratio_lag335.notna() & ((x.ts + pd.Timedelta(minutes=30 * h)).dt.year == year)]

def thin(x, seed=0):
    """كل الصفوف المهمة و20% من الهادئة بوزن 5، لتقليل الذاكرة."""
    keep = (x.ratio > .3) | (x.trend_ratio > .3)
    quiet = x[~keep].sample(frac=.2, random_state=seed)
    return pd.concat([x[keep], quiet]), np.r_[np.ones(keep.sum()), np.full(len(quiet), 5.0)]

def onset_scores(part, pred):
    y, now = part.y_level.map(CODE).to_numpy(), part.level.map(CODE).to_numpy()
    alarm, onset = (pred >= 2) & (now < 2), (y >= 2) & (now < 2)
    r = float((pred[onset] >= 2).mean()) if onset.any() else 0.0
    p = float((y[alarm] >= 2).mean()) if alarm.any() else 0.0
    return {"early_recall": round(r, 4), "early_precision": round(p, 4), "early_f1": round(2 * p * r / max(p + r, 1e-9), 4),
            "early_cases": int(onset.sum()), "early_alarms": int(alarm.sum())}

def trend(part):
    return np.digitize(part.trend_ratio, F.LEVEL_BOUNDS, right=True)

def crowd():
    parts = [thin(ready(n, kw, 2024), i) for i, (n, kw) in enumerate(W.TRAIN.items())]
    tr, w = pd.concat([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
    X, y = tr[F.REL].to_numpy(np.float32), tr.y_level.map(CODE).to_numpy()
    print("train rows", len(tr), np.bincount(y), flush=True)
    valid = {n: ready(n, kw, 2025) for n, kw in W.VALID.items()}
    base = {n: {**T.score(v, trend(v)), **onset_scores(v, trend(v))} for n, v in valid.items()}
    mean = lambda d, k: float(np.mean([s[k] for s in d.values()]))
    print("trend", {k: round(mean(base, k), 4) for k in ("macro_f1", "early_f1", "early_recall", "early_precision", "recall_high_crit")}, flush=True)
    best, log = None, []
    balanced = compute_sample_weight("balanced", y)
    for depth, trees, power in [(4, 400, 0), (4, 400, .5), (6, 400, 0), (6, 400, .5), (6, 400, .25)]:
        start = time.time()
        m = XGBClassifier(n_estimators=trees, max_depth=depth, learning_rate=.06, subsample=.8, colsample_bytree=.7,
                          min_child_weight=10, n_jobs=2, random_state=0, tree_method="hist")
        m.fit(X, y, sample_weight=w * balanced ** power)
        s = {n: (lambda p: {**T.score(v, p), **onset_scores(v, p)})(m.predict(v[F.REL].to_numpy(np.float32)).astype(int)) for n, v in valid.items()}
        run = {"max_depth": depth, "n_estimators": trees, "balance_power": power, "learning_rate": .06, "seconds": round(time.time() - start),
               **{k: round(mean(s, k), 4) for k in ("macro_f1", "early_f1", "early_recall", "early_precision", "recall_high_crit", "precision_high_crit")}}
        log.append(run); print(run, flush=True)
        if best is None or run["macro_f1"] + run["early_f1"] > best[0]["macro_f1"] + best[0]["early_f1"]:
            best = (run, m, s)
    best[1].save_model(V.RUNS / "crowd.ubj")
    (V.RUNS / "crowd_validation.json").write_text(json.dumps({"selected": best[0], "tried": log, "by_world": best[2], "trend_by_world": base}, indent=1))

def demand():
    res = {}
    for target in ("occupancy", "arrivals"):
        for name, h in F.HORIZONS.items():
            parts = []
            for i, (n, kw) in enumerate(W.TRAIN.items()):
                x = V.frame(W.world(n, 2024, **kw), target, name)
                x = x[(x.ts.dt.year == 2024) & x.ratio_lag335.notna() & x.y.notna()].dropna(subset=V.COLS)
                parts.append(x.sample(frac=.35, random_state=i)[V.COLS + ["y", target, "effective_capacity"]])
            tr = pd.concat(parts)
            m = XGBRegressor(n_estimators=350, max_depth=7, learning_rate=.08, objective="reg:absoluteerror", subsample=.8,
                             colsample_bytree=.8, n_jobs=2, random_state=0, tree_method="hist")
            m.fit(tr[V.COLS], tr.y - tr[target] / tr.effective_capacity)
            m.save_model(V.RUNS / f"{target}_{name}.ubj")
            print(target, name, len(tr), flush=True)

def calibrate():
    probs, frames = [], []
    for n, kw in W.VALID.items():
        v = ready(n, kw, 2025)
        p, k = V.crowd(v)
        probs.append(pd.DataFrame({"k": k, "conf": p.max(1), "ok": (k == v.y_level.map(CODE).to_numpy()).astype(float)}))
    d, out = pd.concat(probs), {}
    for name, m in (("low_medium", d.k < 2), ("high_critical", d.k >= 2)):
        iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(d.conf[m], d.ok[m])
        out[name] = {"x": iso.X_thresholds_.tolist(), "y": iso.y_thresholds_.tolist()}
    (V.RUNS / "confidence.json").write_text(json.dumps(out))
    inter = {}
    for target in ("occupancy", "arrivals"):
        for name, h in F.HORIZONS.items():
            rows = []
            for n, kw in W.VALID.items():
                x = V.frame(W.world(n, 2025, **kw), target, name)
                x = x[(x.ts.dt.year == 2025)].dropna(subset=V.COLS + ["y"])
                p = V.predict(target, name, x) / x.effective_capacity
                rows.append(pd.DataFrame({"z": x.zone_id, "b": np.digitize(p, V.BINS), "e": x.y - p}))
            r, table = pd.concat(rows), {}
            for z, g in r.groupby("z"):
                table[z], last = [], None
                for b in range(len(V.BINS) + 1):
                    e = g.e[g.b == b]
                    if len(e) >= 200 or last is None:
                        last = [round(float(v), 5) for v in (e if len(e) >= 50 else g.e).quantile([.1, .9])]
                    table[z].append(last)   # شريحة نادرة تأخذ نطاق الشريحة الأدنى منها
            inter[f"{target}_{name}"] = table
    (V.RUNS / "intervals.json").write_text(json.dumps(inter))
    print("calibrated")

if __name__ == "__main__":
    {"crowd": crowd, "demand": demand, "calibrate": calibrate}[sys.argv[1]]()
