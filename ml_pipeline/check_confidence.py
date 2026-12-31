"""فحص الثقة قبل وبعد المعايرة على بذور جديدة 4001-4003 و4006 (ضغط)."""
import json, sys, tempfile
from pathlib import Path
import numpy as np
sys.path.insert(0, "ml_pipeline")
import features as F
import models_io
import robustness as R
import train as T

res = {}
model = models_io.load("ml_pipeline/runs/xgboost.joblib")
for seed, factor in [(4001, 1.0), (4002, 1.0), (4003, 1.0), (4006, 1.25)]:
    with tempfile.TemporaryDirectory() as folder:
        R.build(seed, folder, factor)
        raw, links = F.load(folder)
    x = F.targets(F.features(F.clean(raw)[0], links))
    x = x[(x.ts.dt.year == 2026) & x.y_level.notna()]
    proba = model.predict_proba(T.F_X(x))
    pred, before = proba.argmax(1), proba.max(1)
    ok = pred == x.y_level.map(F.LEVELS.index).to_numpy()
    after = np.array([models_io.confidence(k, c) for k, c in zip(pred, before)])
    row = {}
    for group, m in (("high_critical", pred >= 2), ("low_medium", pred < 2)):
        for label, c in (("before", before), ("after", after)):
            for lo, up in ((0, .7), (.7, .9), (.9, 1.01)):
                s = m & (c >= lo) & (c < up)
                row[f"{group}|{label}|{lo}"] = [int(s.sum()), round(float(c[s].mean()), 3) if s.any() else None,
                                              round(float(ok[s].mean()), 3) if s.any() else None]
    res[str(seed)] = row
    print(seed, "done", flush=True)
Path("ml_pipeline/runs/confidence_check.json").write_text(json.dumps(res, indent=1))
for key in res["4001"]:
    for name, seeds in (("normal", ("4001", "4002", "4003")), ("stress", ("4006",))):
        v = [res[s][key] for s in seeds if res[s][key][0]]
        n = sum(a[0] for a in v)
        if n:
            print(key, name, "n", n, "said", round(sum(a[0] * a[1] for a in v) / n, 3), "true", round(sum(a[0] * a[2] for a in v) / n, 3))
