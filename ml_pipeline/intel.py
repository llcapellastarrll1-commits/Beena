"""شذوذ على مستوى المنطقة والحدث، وتوزيع موظفين بزمن تنقل وقيود."""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from scipy.optimize import Bounds, LinearConstraint, milp
from sklearn.ensemble import IsolationForest

sys.path.insert(0, str(Path(__file__).parent))
import ops

HERE = Path(__file__).parent
WALK_MPS, MAX_TRAVEL_MIN, MIN_STAFF = 1.2, 10, 2   # افتراضات، ليست معايير ميدانية

def affected(event, zones):
    if event.target == "ALL" or event.scenario == "compound":
        return list(zones)
    return [z for z in event.target.split(">") if z in zones]

def labels(x, folder):
    ev = pd.read_csv(f"{folder}/events.csv", parse_dates=["start", "end"])
    ev = ev[ev.scenario != "staff_shortage"]
    zones, y = x.zone_id.unique(), np.zeros(len(x), bool)
    for e in ev.itertuples():
        y |= (x.zone_id.isin(affected(e, zones)) & (x.ts >= e.start) & (x.ts < e.end)).to_numpy()
    return y, ev

def anomaly_metrics(x, s, threshold, folder, year):
    m = (x.ts.dt.year == year).to_numpy()
    part, flag = x[m], np.asarray(s)[m] > threshold
    y, ev = labels(part, folder)
    tp, fp = int((flag & y).sum()), int((flag & ~y).sum())
    p, r = tp / max(tp + fp, 1), tp / max(int(y.sum()), 1)
    hits, zones = [], part.zone_id.unique()
    for e in ev[ev.start.dt.year == year].itertuples():
        w = (part.ts >= e.start) & (part.ts < e.end) & part.zone_id.isin(affected(e, zones))
        hits.append(bool(flag[w.to_numpy()].any()))
    return {"precision": round(p, 3), "recall": round(r, 3), "f1": round(2 * p * r / max(p + r, 1e-9), 3),
            "false_positive_rate": round(fp / int((~y).sum()), 3), "event_recall": round(float(np.mean(hits)), 3), "events": len(hits)}

def travel_matrix():
    z = pd.read_csv(HERE.parent / "data/spatial_zones.csv").set_index("zone_id").sort_index()
    cx, cy = (z.x_m + z.width_m / 2).to_numpy(), (z.y_m + z.height_m / 2).to_numpy()
    return list(z.index), np.hypot(cx[:, None] - cx, cy[:, None] - cy) / WALK_MPS / 60

def allocate(required, available, travel, specialists=None, min_staff=MIN_STAFF):
    """y[i,j]: موظفون من i إلى j. المتأخر بالتنقل يُحسب بجزء من نصف الساعة."""
    n = len(required)
    pairs = [(i, j) for i in range(n) for j in range(n) if travel[i, j] <= MAX_TRAVEL_MIN]
    k = len(pairs)
    eff = np.array([max(0, 1 - travel[i, j] / 30) for i, j in pairs])
    src = np.array([[p[0] == i for p in pairs] for i in range(n)], float)
    dst = np.array([[p[1] == j for p in pairs] for j in range(n)], float)
    floor = np.minimum(min_staff, available)
    cons = [LinearConstraint(np.hstack([src, np.zeros((n, n))]), available, available),
            LinearConstraint(np.hstack([dst * eff, np.eye(n)]), required, np.inf),
            LinearConstraint(np.hstack([dst, np.zeros((n, n))]), floor, np.inf)]
    low = np.zeros(k + n)
    for idx, (i, j) in enumerate(pairs):
        if i == j and specialists is not None:  # المتخصصون لا يُنقلون
            low[idx] = min(specialists[i], available[i])
    cost = np.r_[[0.01 * travel[i, j] for i, j in pairs], np.ones(n)]
    res = milp(cost, constraints=cons, integrality=np.r_[np.ones(k), np.zeros(n)],
               bounds=Bounds(low, np.inf), options={"time_limit": 5})
    if res.x is None:  # خطأ نادر في حلّال HiGHS (status 4): نعيد المحاولة بدون presolve
        res = milp(cost, constraints=cons, integrality=np.r_[np.ones(k), np.zeros(n)],
                   bounds=Bounds(low, np.inf), options={"time_limit": 5, "presolve": False})
    if res.x is None:
        raise ValueError("لا يوجد توزيع يحقق القيود")
    y = np.round(res.x[:k])
    moves = [(i, j, int(v), float(travel[i, j])) for (i, j), v in zip(pairs, y) if i != j and v > 0]
    return (dst @ y).astype(int), dst @ (y * eff), moves

def main():
    x = ops.prepare("data")
    tr = x[x.ts.dt.year == 2024]
    mad = (tr.vs_week - tr.groupby("zone_id").vs_week.transform("median")).abs().groupby(tr.zone_id).median() * 1.4826
    forest = IsolationForest(n_estimators=100, random_state=0).fit(tr[ops.ANOM])
    res, best = {"validation_2025": {}}, None
    for name, s in ops.scores(x, forest, mad).items():
        qs = np.quantile(s[x.ts.dt.year == 2024], [.9, .95, .98, .99, .995, .998])
        t, m = max(((t, anomaly_metrics(x, s, t, "data", 2025)) for t in qs), key=lambda a: a[1]["f1"])
        res["validation_2025"][name] = m
        if best is None or m["f1"] > best[2]["f1"]:
            best = (name, float(t), m)
    fresh = ops.prepare("data_2028")
    res["selected"] = best[0]
    res["test_2026_seed2028"] = anomaly_metrics(fresh, ops.scores(fresh, forest, mad)[best[0]], best[1], "data_2028", 2026)
    joblib.dump({"forest": forest, "mad": mad, "method": best[0], "threshold": best[1]}, HERE / "runs/anomaly_zone.joblib", compress=3)
    (HERE / "runs/anomaly_zone.json").write_text(json.dumps({"method": best[0], "threshold": best[1],
        "mad": {k: float(v) for k, v in mad.items()}}, indent=1))
    print(json.dumps(res), flush=True)

    (HERE / "runs/intel.json").write_text(json.dumps(res, indent=1))

def allocation():
    """يعمل على دفعات ويحفظ تقدمه؛ أعيدي تشغيله حتى يكتمل."""
    import time
    start, state = time.time(), HERE / "runs/alloc_state.json"
    plan_file = HERE / "runs/plan.npz"
    if not plan_file.exists():
        fresh = ops.prepare("data_2028")
        p = ops.plan(fresh[fresh.ts.dt.year == 2026], "data_2028", False).sort_values(["ts", "zone_id"])
        av, req, act = (p[c].to_numpy().reshape(-1, p.zone_id.nunique()) for c in ["staff_available", "forecast", "staff_required"])
        np.savez(plan_file, av=av, req=np.ceil(req / 250), act=act)
    d = np.load(plan_file)
    av, req, act = d["av"], d["req"], d["act"]
    s = json.loads(state.read_text()) if state.exists() else {"next": 0, "static": 0, "opt": 0.0, "moves": 0, "below": 0}
    zones, travel = travel_matrix()
    while s["next"] < len(av) and time.time() - start < 270:
        a, r, truth = av[s["next"]], req[s["next"]], act[s["next"]]
        # إذا لا يوجد عجز متوقع فلا حاجة للنقل
        heads, effective, moves = (a, a, []) if (r <= a).all() else allocate(r, a, travel)
        s["static"] += int(np.maximum(truth - a, 0).sum())
        s["opt"] += float(np.maximum(truth - effective, 0).sum())
        s["moves"] += sum(m[2] for m in moves)
        s["below"] += int((heads < MIN_STAFF).sum())
        s["next"] += 1
    state.write_text(json.dumps(s))
    print("slots done", s["next"], "of", len(av), flush=True)
    if s["next"] == len(av):
        res = json.loads((HERE / "runs/intel.json").read_text())
        res["allocation_2026_seed2028"] = {"static_deficit": s["static"], "optimized_effective_deficit": round(s["opt"]),
            "moves": s["moves"], "zone_slots_below_minimum": s["below"], "max_travel_min": MAX_TRAVEL_MIN, "slots": len(av)}
        (HERE / "runs/intel.json").write_text(json.dumps(res, indent=1))
        print(json.dumps(res["allocation_2026_seed2028"]))

if __name__ == "__main__":
    allocation() if "alloc" in sys.argv else main()
