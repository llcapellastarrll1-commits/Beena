"""محرك الطلب: الإشغال والوافدون على أربع فترات. التشغيل: python ml_pipeline/demand.py lightgbm"""
import json, sys, time
from pathlib import Path
import joblib
import numpy as np

sys.path.insert(0, "ml_pipeline")
import features as F
import models_io

CAL = ["slot_sin", "slot_cos", "weekday", "hijri_month", "hijri_day", "is_ramadan", "is_last_ten", "is_eid"]
OUT = Path("ml_pipeline/runs")

def data():
    raw, links = F.load()
    return F.targets(F.features(F.clean(raw)[0], links))

def frame(full, target, horizon):
    h = F.HORIZONS[horizon]
    x, g = full.copy(), full.groupby("zone_id")
    for c in CAL:  # تقويم وقت الهدف معروف مسبقاً
        x[f"t_{c}"] = g[c].shift(-h)
    x["same_day"] = g[target].shift(48 - h)    # نفس وقت الهدف أمس
    x["same_week"] = g[target].shift(336 - h)  # نفس وقت الهدف الأسبوع الماضي
    x["y"] = x[f"y_{target}_{horizon}"]
    cols = list(dict.fromkeys(F.CROWD + ["arrivals", "same_day", "same_week"] + [f"t_{c}" for c in CAL]))
    tr, va = F.split(x, h)
    tr, va = tr.dropna(subset=cols + ["y"]), va.dropna(subset=cols + ["y"])
    return tr, va, cols

def score(y, p):
    e = np.asarray(p) - np.asarray(y)
    return {"mae": round(float(np.abs(e).mean()), 2), "rmse": round(float(np.sqrt((e ** 2).mean())), 2),
            "wape": round(float(np.abs(e).sum() / np.sum(y)), 4),
            "r2": round(float(1 - (e ** 2).sum() / ((y - np.mean(y)) ** 2).sum()), 4)}

def configs(name):
    if name == "forest":
        from sklearn.ensemble import RandomForestRegressor as M
        base = dict(n_estimators=40, max_samples=.3, n_jobs=-1, random_state=0, max_features=.5)
        return [lambda: M(min_samples_leaf=3, **base), lambda: M(min_samples_leaf=20, **base)]
    if name == "xgboost":
        from xgboost import XGBRegressor as M
        base = dict(n_estimators=300, learning_rate=.08, objective="reg:absoluteerror", random_state=0)
        return [lambda: M(max_depth=6, **base), lambda: M(max_depth=8, **base)]
    from lightgbm import LGBMRegressor as M
    base = dict(n_estimators=300, learning_rate=.08, objective="mae", random_state=0, verbose=-1)
    return [lambda: M(num_leaves=31, **base), lambda: M(num_leaves=127, **base)]

def main(name):
    full, path = data(), OUT / f"demand_{name}.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    if "config" not in res:
        # الضبط على الإشغال بعد ساعة، ثم تثبيت الإعداد لبقية الأهداف
        tr, va, cols = frame(full, "occupancy", "1h")
        tried = [score(va.y, make().fit(tr[cols], tr.y).predict(va[cols]))["mae"] for make in configs(name)]
        res["config"] = int(np.argmin(tried))
        path.write_text(json.dumps(res))
        print(name, "tuning MAE", tried, flush=True)
    for target in ("occupancy", "arrivals"):
        for horizon in F.HORIZONS:
            key = f"{target}_{horizon}"
            if key in res:
                continue
            tr, va, cols = frame(full, target, horizon)
            m = configs(name)[res["config"]]().fit(tr[cols], tr.y)
            res[key] = score(va.y, np.clip(m.predict(va[cols]), 0, None))
            if target == "occupancy":
                models_io.save(m, OUT / f"demand_{name}_{horizon}.joblib")
            path.write_text(json.dumps(res))
            print(key, res[key]["mae"], flush=True)

def baselines():
    full, res = data(), {}
    for target in ("occupancy", "arrivals"):
        for horizon in F.HORIZONS:
            _, va, _ = frame(full, target, horizon)
            res[f"{target}_{horizon}"] = {"last_value": score(va.y, va[target]), "last_week": score(va.y, va.same_week)}
    (OUT / "demand_baselines.json").write_text(json.dumps(res))
    print({k: [v["last_value"]["mae"], v["last_week"]["mae"]] for k, v in res.items()})

if __name__ == "__main__":
    baselines() if sys.argv[1] == "baselines" else main(sys.argv[1])
