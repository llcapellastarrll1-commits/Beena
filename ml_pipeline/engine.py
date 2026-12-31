"""BEENA engine: سجل النماذج والاستدعاء الموحد. يستخدم بيانات حتى وقت الطلب فقط."""
import hashlib, json, sys
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
import xgboost

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import features as F
import forecast as V

REGISTRY, DATA = HERE / "registry.json", HERE.parent / "data"

def build_registry():
    test = json.loads((V.RUNS / "test.json").read_text())["summary"]
    params = json.loads((V.RUNS / "crowd_validation.json").read_text())["selected"]
    version = hashlib.sha256((DATA / "flows.csv").read_bytes()).hexdigest()[:12]
    def entry(task, metrics):
        path = f"runs/v3/{'crowd' if task == 'crowd_30m' else task}.ubj"
        return {"id": f"{task}-3.0.0", "task": task, "version": "3.0.0", "status": "active", "artifact": path,
                "data_version": version, "trained_on": "2024، عالم الأساس و10 عوالم متنوعة", "test_2026": metrics,
                "sha256": hashlib.sha256((HERE / path).read_bytes()).hexdigest(),
                "hyperparameters": {k: params[k] for k in ("n_estimators", "max_depth", "learning_rate")} if task == "crowd_30m"
                                   else {"n_estimators": 350, "max_depth": 7, "learning_rate": .08}}
    items = [entry("crowd_30m", {k: test[k]["crowd"] for k in test})]
    for target in ("occupancy", "arrivals"):
        items += [entry(f"{target}_{h}", {k: test[k][f"{target}_{h}"] for k in test}) for h in F.HORIZONS]
    REGISTRY.write_text(json.dumps(items, indent=1, ensure_ascii=False))

def activate(model_id):
    """الرجوع إلى إصدار سابق أو تفعيل إصدار آخر لنفس المهمة."""
    items = json.loads(REGISTRY.read_text())
    task = next(m["task"] for m in items if m["id"] == model_id)
    for m in items:
        if m["task"] == task:
            m["status"] = "active" if m["id"] == model_id else "archived"
    REGISTRY.write_text(json.dumps(items, indent=1))

def active(task):
    for m in json.loads(REGISTRY.read_text()):
        if m["task"] == task and m["status"] == "active":
            return m
    raise KeyError(f"unknown task: {task}")

@lru_cache(maxsize=1)
def store():
    return F.load(str(DATA))

@lru_cache(maxsize=1)
def table():
    """خصائص كل الأوقات مرتبة بالوقت ثم المنطقة. كل خاصية تنظر للماضي فقط، والاختبار يقارنها بحساب من الماضي وحده."""
    x, links = store()
    f = F.features(F.clean(x)[0], links)
    f["arrivals"] = f.external_in + f.transfer_in
    keep = list(dict.fromkeys(["ts", "zone_id", "occupancy", "arrivals", "effective_capacity", "slot"] + F.REL))
    f = f[keep].sort_values(["ts", "zone_id"], ignore_index=True)
    times = f.ts.drop_duplicates()
    return f, dict(zip(times, times.index)), f.zone_id.nunique()

def at_time(at):
    """صفوف وقت واحد. يشترط 7 أيام من التاريخ قبله."""
    f, where, n = table()
    at = pd.Timestamp(at)
    if at not in where or where[at] < 335 * n:
        raise ValueError("needs a timestamp on the half hour with 7 days of history")
    return f.iloc[where[at]:where[at] + n]

def block(at):
    f, where, n = table()
    return f.iloc[where[at]:where[at] + n] if at in where else None

def predict(task, at):
    meta = active(task)
    at = pd.Timestamp(at)
    now = at_time(at).copy()
    out = {"task": task, "model_id": meta["id"], "input_time": str(at),
           "predicted_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "synthetic": True}
    if task == "crowd_30m":
        X = now[F.REL].to_numpy(dtype=float)
        proba, level = V.crowd(now)
        conf = V.confidence(level, proba.max(1))
        contrib = V.load("crowd").get_booster().predict(xgboost.DMatrix(X), pred_contribs=True)
        out["zones"] = []
        for i, zone in enumerate(now.zone_id):
            k = int(level[i])
            top = np.argsort(-np.abs(contrib[i, k, :-1]))[:3]
            out["zones"].append({"zone_id": zone, "level": F.LEVELS[k], "confidence": round(float(conf[i]), 3),
                "probabilities": dict(zip(F.LEVELS, np.round(proba[i].astype(float), 4).tolist())),
                "top_features": [{"name": F.REL[j], "effect": round(float(contrib[i, k, j]), 3)} for j in top]})
        return out
    target, horizon = task.rsplit("_", 1)
    steps = F.HORIZONS[horizon]
    when = at + pd.Timedelta(minutes=30 * steps)
    future = block(when)   # يُقرأ منه التقويم فقط
    if future is None:
        raise ValueError("no calendar row for the target time")
    for c in V.CAL:  # تقويم وقت الهدف معروف مسبقاً
        now[f"t_{c}"] = future[c].iloc[0]
    now["arrivals_rel"] = now.arrivals / now.effective_capacity
    for name, back in [("same_day_rel", 48), ("same_week_rel", 336)]:
        now[name] = block(when - pd.Timedelta(minutes=30 * back))[target].to_numpy() / now.effective_capacity.to_numpy()
    pred = V.predict(target, horizon, now)
    lo, hi = V.bounds(target, horizon, now.zone_id, pred, now.effective_capacity.to_numpy())
    out.update(target_time=str(when), zones=[{"zone_id": z, "expected": round(float(p), 1),
        "interval80": [round(float(a), 1), round(float(b), 1)],
        "capacity_ratio_now_capacity": round(float(p / c), 3) if target == "occupancy" else None}
        for z, p, a, b, c in zip(now.zone_id, pred, lo, hi, now.effective_capacity)])
    return out

if __name__ == "__main__":
    build_registry()
