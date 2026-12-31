"""يبني web/engine.html: إعادة عرض يومين من 2026 بمخرجات المحركات."""
import json, re, sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import anomaly
import features as F
import models_io
import ops

web = Path(sys.argv[1])
x = ops.prepare("data")
x = x[x.ts.dt.year == 2026]
proba = models_io.load(ops.RUNS / "xgboost.joblib").predict_proba(x[F.CROWD].to_numpy(float))
x["pred"] = proba.argmax(1)
x["conf"] = [models_io.confidence(k, c) for k, c in zip(x.pred, proba.max(1))]
x = x.sort_values(["zone_id", "ts"])
x["odd"] = anomaly.detect(x, json.loads(anomaly.PARAMS.read_text()))[1]
x["day"] = x.ts.dt.strftime("%Y-%m-%d")
ram = x[x.is_ramadan == 1].assign(bad=lambda d: d.pred >= 2).groupby("day").bad.sum().idxmax()
calm = x[(x.is_ramadan == 0) & x.odd].groupby("day").size().idxmax()
days = {}
for label, day in [("يوم في رمضان", ram), ("يوم فيه حركة غير معتادة", calm)]:
    d = x[x.day == day]
    full = ops.plan(x[(x.ts >= pd.Timestamp(day) - pd.Timedelta("8D")) & (x.ts < pd.Timestamp(day) + pd.Timedelta("1D"))], "data", False)
    full = full[full.ts.dt.strftime("%Y-%m-%d") == day].copy()
    ops.optimize(full)
    m = d.merge(full[["ts", "zone_id", "allocated", "staff_available", "forecast"]], on=["ts", "zone_id"])
    slots = []
    for ts, g in m.groupby("ts"):
        slots.append({"t": ts.strftime("%H:%M"), "z": {r.zone_id: [int(r.pred), round(float(r.conf) * 100),
            round(float(r.ratio) * 100), int(bool(r.odd)), int(np.ceil(r.forecast / 250)), int(r.staff_available),
            int(r.allocated), round(float(r.vs_week) * 100)] for r in g.itertuples()}})
    days[f"{label} ({day})"] = slots
zones = pd.read_csv("data/spatial_zones.csv")[["zone_id", "x_m", "y_m", "width_m", "height_m"]].values.tolist()
links = pd.read_csv("data/zone_links.csv").query("to_zone != 'OUT'")[["from_zone", "to_zone"]].values.tolist()
read = lambda n: json.loads((ops.RUNS / n).read_text())
check = [v["new"] for v in read("anomaly_check.json").values()]
alloc = read("intel.json")["allocation_2026_seed2028"]
results = {"anomaly_test_2026": {"recall": float(np.mean([v["event_recall"] for v in check])),
                                 "precision": float(np.mean([v["precision"] for v in check]))},
           "optimizer_test_2026": {"static_deficit": alloc["static_deficit"],
                                   "optimized_deficit": alloc["optimized_effective_deficit"]}}
normal = [v for v in read("robustness.json").values() if v["demand_factor"] == 1]
seeds = {"recall": float(np.mean([v["crowd"]["recall_high_crit"] for v in normal])),
         "mae1h": float(np.mean([v["occupancy_1h"]["mae"] for v in normal]))}
data = {"seeds": seeds, "days": days, "zones": zones, "links": links, "ops": results}
html = (Path(__file__).parent / "engine_template.html").read_text(encoding="utf-8")
(web / "engine.html").write_text(html.replace("__DATA__", json.dumps(data, ensure_ascii=False)), encoding="utf-8")
print(list(days))
