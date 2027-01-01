"""نماذج v3 النسبية: الخصائص والهدف منسوبة إلى السعة، فلا تعتمد على حجم المكان."""
import json
from functools import lru_cache
from pathlib import Path
import numpy as np
import features as F

RUNS = Path(__file__).parent / "runs/v3"
CAL = ["slot_sin", "slot_cos", "weekday", "is_ramadan", "is_last_ten", "is_eid"]
COLS = F.REL + ["arrivals_rel", "same_day_rel", "same_week_rel"] + [f"t_{c}" for c in CAL]
QUANTILES = [.5, .8, .9, .96, .99]  # شرائح نطاق 80%: نسبة إلى المعتاد في كل منطقة، فتُعاير أوقات الذروة وحدها

def frame(full, target, horizon):
    """يضيف خصائص الهدف. y نسبة إلى السعة الحالية."""
    h, g = F.HORIZONS[horizon], full.groupby("zone_id")
    x = full.copy()
    for c in CAL:  # تقويم وقت الهدف معروف مسبقاً
        x[f"t_{c}"] = g[c].shift(-h)
    x["arrivals_rel"] = x.arrivals / x.effective_capacity
    x["same_day_rel"] = g[target].shift(48 - h) / x.effective_capacity
    x["same_week_rel"] = g[target].shift(336 - h) / x.effective_capacity
    x["y"] = x[f"y_{target}_{horizon}"] / x.effective_capacity
    return x

@lru_cache(maxsize=16)
def load(name):
    import xgboost
    m = xgboost.XGBClassifier() if name == "crowd" else xgboost.XGBRegressor()
    m.load_model(RUNS / f"{name}.ubj")
    return m

@lru_cache(maxsize=4)
def read(name):
    return json.loads((RUNS / name).read_text())

def predict(target, horizon, rows, model=None):
    """عدد الأشخاص المتوقع. النموذج يتوقع التغير عن الوضع الحالي."""
    m = model or load(f"{target}_{horizon}")
    return np.clip((rows[target].to_numpy() / rows.effective_capacity.to_numpy() + m.predict(rows[COLS])), 0, None) * rows.effective_capacity.to_numpy()

def bounds(target, horizon, zones, pred, capacity):
    """حدا نطاق 80%: خطأ نسبي حسب المنطقة وشريحة التوقع فيها."""
    table, zones, ratio = read("intervals_v2.json")[f"{target}_{horizon}"], np.asarray(zones), np.asarray(pred) / capacity
    e = np.empty((len(zones), 2))
    for z in np.unique(zones):
        m = zones == z
        e[m] = np.array(table[z]["error"])[np.digitize(ratio[m], table[z]["edges"])]
    return np.clip(pred + e[:, 0] * capacity, 0, None), pred + e[:, 1] * capacity

def crowd(rows):
    """احتمالات المستويات والمستوى المتوقع."""
    p = load("crowd").predict_proba(rows[F.REL].to_numpy(dtype=float))
    return p, p.argmax(1)

def confidence(levels, raw):
    """ثقة معايرة للمستوى المتوقع، أقصاها 99%."""
    m, out = read("confidence.json"), np.empty(len(levels))
    for name, sel in (("low_medium", np.asarray(levels) < 2), ("high_critical", np.asarray(levels) >= 2)):
        out[sel] = np.interp(np.asarray(raw)[sel], m[name]["x"], m[name]["y"])
    return np.minimum(out, .99)
