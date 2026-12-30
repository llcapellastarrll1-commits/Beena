"""يبني web/engine.html: إعادة عرض يومين من 2026 بمخرجات المحركات."""
import json, re, sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import features as F
import models_io
import ops

web = Path(sys.argv[1])
x = ops.prepare("data")
x = x[x.ts.dt.year == 2026]
proba = models_io.load(ops.RUNS / "xgboost.joblib").predict_proba(x[F.CROWD].to_numpy(float))
x["pred"], x["conf"] = proba.argmax(1), proba.max(1)
a = joblib.load(ops.RUNS / "anomaly.joblib")
x["odd"] = ops.scores(x, a["forest"], a["mad"])[a["method"]] > a["threshold"]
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
data = {"days": days, "zones": zones, "links": links, "ops": json.loads((ops.RUNS / "ops.json").read_text()),
        "final": json.loads((ops.RUNS / "final_test.json").read_text())}
html = (Path(__file__).parent / "engine_template.html").read_text(encoding="utf-8")
(web / "engine.html").write_text(html.replace("__DATA__", json.dumps(data, ensure_ascii=False)), encoding="utf-8")
print(list(days))
