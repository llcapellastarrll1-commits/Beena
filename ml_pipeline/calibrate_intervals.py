"""المرحلة 3 (الجزء 2): نطاق 80% يتسع مع حجم الزحام. من بواقي تحقق 2025 فقط، دون تدريب.
النطاق = التوقع + q * (التوقع + 100) لكل منطقة. التشغيل: python ml_pipeline/calibrate_intervals.py"""
import json, sys
sys.path.insert(0, "ml_pipeline")
import numpy as np
import demand as D
import features as F
import models_io

full, out = D.data(), {}
for target in ("occupancy", "arrivals"):
    prefix = "demand" if target == "occupancy" else "arrivals"
    for h in F.HORIZONS:
        _, va, cols = D.frame(full, target, h)
        pred = np.clip(models_io.load(f"ml_pipeline/runs/{prefix}_xgboost_{h}.joblib").predict(va[cols]), 0, None)
        err = (va.y - pred) / (pred + models_io.SCALE)
        q = err.groupby(va.zone_id).quantile([.1, .9]).unstack()
        out[f"{target}_{h}"] = {z: [round(float(r[.1]), 5), round(float(r[.9]), 5)] for z, r in q.iterrows()}
json.dump(out, open("ml_pipeline/runs/intervals_rel.json", "w"))
print("intervals_rel saved")
