"""تجهيز البيانات وخطة التوزيع. الكاشف في anomaly.py ومحرك التوزيع في intel.py."""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import features as F
import forecast as V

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

def plan(x, folder):
    """التوزيع لوقت t+30 من توقع الإشغال، ويُقاس على الإشغال الفعلي."""
    staff = pd.read_csv(f"{folder}/resources.csv", parse_dates=["ts"])[["ts", "zone_id", "staff_available", "staff_required"]]
    full = V.frame(x, "occupancy", "30m").dropna(subset=V.COLS)
    full["forecast"] = V.predict("occupancy", "30m", full)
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
