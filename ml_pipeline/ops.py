"""محرك الشذوذ (Isolation Forest وإحصائي) ومحرك توزيع الموظفين (برمجة صحيحة مختلطة)."""
import json, sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from sklearn.ensemble import IsolationForest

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

def allocate(required, static, total, move_cost=.05):
    """المتغيرات: x توزيع، d عجز، m تنقل. المجموع لا يتجاوز المتاح."""
    n = len(required); I = np.eye(n); Z = np.zeros((n, n))
    cons = [LinearConstraint(np.hstack([I, I, Z]), required, np.inf),
            LinearConstraint(np.hstack([-I, Z, I]), -static, np.inf),
            LinearConstraint(np.hstack([I, Z, I]), static, np.inf),
            LinearConstraint(np.r_[np.ones(n), np.zeros(2 * n)], -np.inf, total)]
    res = milp(np.r_[np.zeros(n), np.ones(n), np.full(n, move_cost)], constraints=cons,
               integrality=np.r_[np.ones(n), np.zeros(2 * n)], bounds=Bounds(0, np.inf))
    if not res.success:
        raise ValueError(res.message)
    return np.round(res.x[:n]).astype(int)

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
    out = []
    for _, g in p.groupby("ts", sort=True):
        req = np.ceil(g.forecast.to_numpy() / 250)
        st = g.staff_available.to_numpy()
        out.append(pd.Series(allocate(req, st, st.sum()), index=g.index))
    p["allocated"] = pd.concat(out)
    deficit = lambda c: int((p.staff_required - p[c]).clip(lower=0).sum())
    return {"static_deficit": deficit("staff_available"), "optimized_deficit": deficit("allocated"),
            "staff_moves": int((p.allocated - p.staff_available).clip(lower=0).sum()), "slots": int(p.ts.nunique()),
            "over_budget_slots": int((p.groupby("ts").allocated.sum() > p.groupby("ts").staff_available.sum()).sum())}

def main():
    x = prepare("data")
    tr = x[x.ts.dt.year == 2024]
    forest = IsolationForest(n_estimators=100, random_state=0).fit(tr[ANOM])
    mad = (tr.vs_week - tr.groupby("zone_id").vs_week.transform("median")).abs().groupby(tr.zone_id).median() * 1.4826
    res = {"anomaly_validation_2025": {}}
    best = None
    for name, s in scores(x, forest, mad).items():
        tries = [(t, evaluate(x, s, t, "data", 2025)) for t in np.quantile(s[x.ts.dt.year == 2024], [.95, .98, .99, .995, .998, .999])]
        t, m = max(tries, key=lambda a: a[1]["f1"])
        res["anomaly_validation_2025"][name] = m
        if best is None or m["f1"] > best[2]["f1"]:
            best = (name, float(t), m)
    name, threshold, _ = best
    fresh = prepare("data_fresh")
    res["anomaly_selected"] = name
    res["anomaly_test_2026"] = evaluate(fresh, scores(fresh, forest, mad)[name], threshold, "data_fresh", 2026)
    val = {m: optimize(plan(x[x.ts.dt.year == 2025], "data", m)) for m in (False, True)}
    margin = min(val, key=lambda m: val[m]["optimized_deficit"])
    res["optimizer_validation"] = {"point": val[False], "upper": val[True]}
    res["optimizer_test_2026"] = optimize(plan(fresh[fresh.ts.dt.year == 2026], "data_fresh", margin))
    res["margin"] = margin
    joblib.dump({"forest": forest, "mad": mad, "method": name, "threshold": threshold}, RUNS / "anomaly.joblib", compress=3)
    (RUNS / "ops.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res))

if __name__ == "__main__":
    main()
