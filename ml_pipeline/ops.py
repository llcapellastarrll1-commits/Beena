"""تجهيز البيانات وخطة التوزيع. الكاشف في anomaly.py ومحرك التوزيع في intel.py."""
import json, sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import demand as D
import features as F
import models_io

RUNS = Path(__file__).parent / "runs"
ANOM = ["ratio_delta", "net_rate", "in_vs_week", "out_rate", "speed_m_s", "vs_week"]

def prepare(folder):
    raw, links = F.load(folder)
    x = F.targets(F.features(F.clean(raw)[0], links))
    x["arr"] = x.external_in + x.transfer_in
    x["net_rate"] = x.net_flow / x.effective_capacity
    x["in_vs_week"] = (x.arr - x.groupby("zone_id").arr.shift(336)) / x.effective_capacity
    x["out_rate"] = (x.transfer_out + x.external_out) / (x.occupancy + 1)
    x["vs_week"] = x.ratio - x.groupby("zone_id").ratio.shift(336)
    return x.dropna(subset=ANOM).copy()

def truth(times, folder):
    y = pd.Series(False, index=times)
    ev = pd.read_csv(f"{folder}/events.csv", parse_dates=["start", "end"])
    for e in ev[ev.scenario != "staff_shortage"].itertuples():  # نقص الموظفين لا يظهر في الحركة
        y[(y.index >= e.start) & (y.index < e.end)] = True
    return y

def scores(x, forest, mad):
    return {"isolation_forest": -forest.score_samples(x[ANOM]),
            "statistical": np.abs(x.vs_week) / x.zone_id.map(mad)}

def evaluate(x, s, threshold, folder, year):
    m = x.ts.dt.year == year
    flag = pd.Series(np.asarray(s)[m] > threshold, index=x.ts[m]).groupby(level=0).max()
    y = truth(flag.index, folder)
    tp, fp = int((flag & y).sum()), int((flag & ~y).sum())
    p, r = tp / max(tp + fp, 1), tp / max(int(y.sum()), 1)
    return {"precision": round(p, 3), "recall": round(r, 3), "f1": round(2 * p * r / max(p + r, 1e-9), 3),
            "false_positive_rate": round(fp / int((~y).sum()), 3)}

def plan(x, folder, margin):
    """التوزيع لوقت t+30 من توقع الإشغال، ويُقاس على الإشغال الفعلي."""
    full = x.copy()
    staff = pd.read_csv(f"{folder}/resources.csv", parse_dates=["ts"])[["ts", "zone_id", "staff_available", "staff_required"]]
    for c in D.CAL:
        full[f"t_{c}"] = full.groupby("zone_id")[c].shift(-1)
    full["same_day"] = full.groupby("zone_id").occupancy.shift(47)
    full["same_week"] = full.groupby("zone_id").occupancy.shift(335)
    cols = list(dict.fromkeys(F.CROWD + ["arrivals", "same_day", "same_week"] + [f"t_{c}" for c in D.CAL]))
    full = full.dropna(subset=cols).copy()
    pred = np.clip(models_io.load(RUNS / "demand_xgboost_30m.joblib").predict(full[cols]), 0, None)
    q = json.loads((RUNS / "intervals.json").read_text())["occupancy_30m"]
    full["forecast"] = pred + (full.zone_id.map(lambda z: q[z][1]) if margin else 0)
    full["at"] = full.ts + pd.Timedelta("30min")
    return full.merge(staff.rename(columns={"ts": "at"}), on=["at", "zone_id"])

def optimize(p):
    """محرك التوزيع الموحد (intel.allocate): يحترم زمن التنقل والحد الأدنى في كل منطقة."""
    import intel
    _, travel = intel.travel_matrix()
    p["allocated"], p["effective"] = 0, 0.0
    for _, g in p.groupby("ts", sort=True):
        g = g.sort_values("zone_id")
        req, av = np.ceil(g.forecast.to_numpy() / 250), g.staff_available.to_numpy()
        heads, eff, _ = (av, av, []) if (req <= av).all() else intel.allocate(req, av, travel)
        p.loc[g.index, "allocated"], p.loc[g.index, "effective"] = heads, eff
    deficit = lambda c: int(round(float((p.staff_required - p[c]).clip(lower=0).sum())))
    return {"static_deficit": deficit("staff_available"), "optimized_deficit": deficit("effective"),
            "staff_moves": int((p.allocated - p.staff_available).clip(lower=0).sum()), "slots": int(p.ts.nunique())}
