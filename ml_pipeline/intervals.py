"""نماذج الوافدين وفترات عدم اليقين 80% من بواقي تحقق 2025."""
import json, sys
sys.path.insert(0, "ml_pipeline")
import joblib
import numpy as np
import demand as D
import features as F
import models_io

# حفظ نماذج الوافدين، وفترات عدم اليقين من بواقي التحقق (80%)
full, params, intervals = D.data(), D.configs("xgboost"), {}
best = json.load(open("ml_pipeline/runs/demand_xgboost.json"))["config"]
for target in ("occupancy", "arrivals"):
    for h in F.HORIZONS:
        tr, va2, cols = D.frame(full, target, h)
        path = f"ml_pipeline/runs/demand_xgboost_{h}.joblib" if target == "occupancy" else f"ml_pipeline/runs/arrivals_xgboost_{h}.joblib"
        if target == "arrivals":
            joblib.dump(params[best]().fit(tr[cols], tr.y), path, compress=3)
        err = va2.y - np.clip(joblib.load(path).predict(va2[cols]), 0, None)
        q = err.groupby(va2.zone_id).quantile([.1, .9]).unstack()
        intervals[f"{target}_{h}"] = {z: [round(float(r[.1]), 1), round(float(r[.9]), 1)] for z, r in q.iterrows()}
json.dump(intervals, open("ml_pipeline/runs/intervals.json", "w"))
print("intervals saved")

# تصدير الصيغة المحمولة لنماذج الوافدين المحفوظة أعلاه
for h in F.HORIZONS:
    p = f"ml_pipeline/runs/arrivals_xgboost_{h}.joblib"
    models_io.save(joblib.load(p), p)
