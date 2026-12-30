"""SARIMAX لكل منطقة على لقطة كل ساعة، ويقارن مع نماذج الساعة على نفس الأوقات."""
import json, sys, warnings
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

sys.path.insert(0, "ml_pipeline")
import demand as D

warnings.filterwarnings("ignore")
full = D.data()
rows = []
for zone, z in full[full.ts.dt.year < 2026].groupby("zone_id"):
    s = z[z.ts.dt.minute == 0].set_index("ts").occupancy.asfreq("h")
    fit = SARIMAX(s["2024-10-01":"2024-12-31"], order=(2, 0, 0), seasonal_order=(1, 0, 0, 24)).fit(disp=False, maxiter=50)
    pred = fit.apply(s["2024-12-01":"2025-12-31"]).predict()["2025-01-01":]  # خطوة واحدة = ساعة
    rows.append(pd.DataFrame({"zone_id": zone, "ts": pred.index - pd.Timedelta("1h"), "sarimax": pred.clip(lower=0).values}))
sx = pd.concat(rows)
tr, va, cols = D.frame(full, "occupancy", "1h")
m = va.merge(sx, on=["ts", "zone_id"])
res = {"rows": len(m), "sarimax": D.score(m.y, m.sarimax), "last_value": D.score(m.y, m.occupancy)}
for n in ("forest", "xgboost", "lightgbm"):
    res[n] = D.score(m.y, np.clip(joblib.load(D.OUT / f"demand_{n}_1h.joblib").predict(m[cols]), 0, None))
(D.OUT / "sarimax.json").write_text(json.dumps(res))
print({k: (v["mae"] if isinstance(v, dict) else v) for k, v in res.items()})
