"""يبني web/engine.html: إعادة عرض يومين من 2026 بمخرجات المحركات."""
import json, re, sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import anomaly
import features as F
import forecast as V
import ops

web = Path(sys.argv[1])
x = ops.prepare("data")
x = x[x.ts.dt.year == 2026]
proba, x["pred"] = V.crowd(x)
x["conf"] = V.confidence(x.pred, proba.max(1))
x = x.sort_values(["zone_id", "ts"])
odd = anomaly.prepared("data")
odd = odd[["ts", "zone_id"]].assign(odd=anomaly.detect(odd, anomaly.load_moves("data"), anomaly.params()).anomalous)
x = x.merge(odd, on=["ts", "zone_id"], how="left")
x["day"] = x.ts.dt.strftime("%Y-%m-%d")
ram = x[x.is_ramadan == 1].assign(bad=lambda d: d.pred >= 2).groupby("day").bad.sum().idxmax()
calm = x[(x.is_ramadan == 0) & x.odd].groupby("day").size().idxmax()
days = {}
for label, day in [("يوم في رمضان", ram), ("يوم فيه حركة غير معتادة", calm)]:
    d = x[x.day == day]
    full = ops.plan(x[(x.ts >= pd.Timestamp(day) - pd.Timedelta("8D")) & (x.ts < pd.Timestamp(day) + pd.Timedelta("1D"))], "data")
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
check = read("anomaly_v3_test.json")["summary"]
alloc = read("v3/allocation.json")["allocation_2026_seed7101"]
results = {"anomaly_test_2026": {"recall": check["v3_noisy"]["event_recall"],
                                 "precision": check["v3_noisy"]["precision"]},
           "optimizer_test_2026": {"static_deficit": alloc["static_deficit"],
                                   "optimized_deficit": alloc["optimized_effective_deficit"]}}
base = read("v3/test.json")["summary"]["base"]
seeds = {"recall": base["crowd"]["recall_high_crit"], "early": base["crowd"]["early_recall"], "early_trend": base["trend"]["early_recall"],
         "early_ok": base["crowd"]["early_precision"], "early_ok_trend": base["trend"]["early_precision"], "mae1h": base["occupancy_1h"]["mae"]}
data = {"seeds": seeds, "days": days, "zones": zones, "links": links, "ops": results}
html = (Path(__file__).parent / "engine_template.html").read_text(encoding="utf-8")
(web / "engine.html").write_text(html.replace("__DATA__", json.dumps(data, ensure_ascii=False)), encoding="utf-8")
print(list(days))
