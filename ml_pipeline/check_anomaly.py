"""اختبار الكاشف القديم والجديد على بذور جديدة 5001-5003، مرة واحدة بعد تثبيت الإعدادات."""
import json, sys, tempfile
from pathlib import Path
import numpy as np
sys.path.insert(0, "ml_pipeline")
import anomaly as A
import intel
import robustness as R

out = Path("ml_pipeline/runs/anomaly_check.json")
if out.exists():
    sys.exit("نُفذ من قبل")
old = json.loads(Path("ml_pipeline/runs/anomaly_zone.json").read_text())
new = json.loads(A.PARAMS.read_text())
res = {}
for seed in (5001, 5002, 5003):
    with tempfile.TemporaryDirectory() as folder:
        R.build(seed, folder)
        x = A.prepared(folder)
        before = (x.vs_week.abs() / x.zone_id.map(old["mad"])).to_numpy()
        value, _, cap = A.detect(x, new)
        res[str(seed)] = {"old": intel.anomaly_metrics(x, before, old["threshold"], folder, 2026),
                          "new": intel.anomaly_metrics(x, np.where(cap, 1e9, value), new["threshold"], folder, 2026)}
    print(seed, res[str(seed)], flush=True)
out.write_text(json.dumps(res, indent=1))
for k in ("old", "new"):
    print(k, {m: round(float(np.mean([v[k][m] for v in res.values()])), 3) for m in res["5001"][k]})
