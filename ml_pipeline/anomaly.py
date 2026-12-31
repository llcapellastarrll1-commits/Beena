"""المرحلة 4: كاشف الحركة غير المعتادة (إحصائي، دون تدريب نموذج).
يقارن تدفقات كل منطقة وحصتها من الحركة بنفس الوقت قبل أسبوع وأسبوعين (يشترط اختلافاً عن الاثنين)،
وينبه عند تغير السعة المبلغة أكثر من 5%. الضبط على 2025. التشغيل: python ml_pipeline/anomaly.py"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

PARAMS = Path(__file__).parent / "runs/anomaly_v2.json"
SIG = ["external_in", "transfer_in", "transfer_out", "external_out", "occupancy"]
LAGS, CAP_CHANGE = (336, 672), 0.05  # أسبوع وأسبوعان بفترات نصف ساعة

def signals(x):
    """x مرتب حسب المنطقة ثم الوقت، ويحوي كل المناطق."""
    g = x.groupby("zone_id")
    total = x.groupby("ts")[SIG].transform("sum")
    share = x[SIG] / (total + 1)
    out = {}
    for lag in LAGS:
        old = g[SIG].shift(lag)
        out[f"flow{lag}"] = (x[SIG] - old) / np.sqrt(old + 200)
        out[f"share{lag}"] = share - share.groupby(x.zone_id).shift(lag)
    return out

def score(x, mad):
    """الدرجة لكل صف، ومؤشر تغير السعة."""
    s = {}
    for name, d in signals(x).items():
        z = pd.DataFrame({c: d[c].abs() / x.zone_id.map(mad[name][c]).replace(0, np.nan) for c in SIG})
        top = np.sort(z.fillna(0).to_numpy(), axis=1)[:, -2:].mean(1)
        s[name] = np.where(d.isna().all(axis=1), np.nan, top)
    a, b = LAGS
    value = np.fmax(np.fmin(s[f"flow{a}"], s[f"flow{b}"]), np.fmin(s[f"share{a}"], s[f"share{b}"]))
    before = x.groupby("zone_id").effective_capacity.shift(a)
    return np.nan_to_num(value), ((x.effective_capacity / before - 1).abs() > CAP_CHANGE).to_numpy()

def detect(x, params):
    value, cap = score(x, params["mad"])
    return value, (value > params["threshold"]) | cap, cap

def prepared(folder):
    import ops
    return ops.prepare(folder).sort_values(["zone_id", "ts"]).reset_index(drop=True)

def main():
    import intel
    x = prepared("data")
    train = x.ts.dt.year == 2024
    mad = {}
    for name, d in signals(x).items():
        d, z = d[train], x.zone_id[train]
        m = (d - d.groupby(z).transform("median")).abs().groupby(z).median() * 1.4826
        mad[name] = {c: {k: float(v) for k, v in m[c].items()} for c in SIG}
    value, cap = score(x, mad)
    tries = []
    for t in np.quantile(value[train], [.9, .93, .95, .97, .98, .99, .995]):
        v = np.where(cap, 1e9, value)
        tries.append((intel.anomaly_metrics(x, v, t, "data", 2025), float(t)))
    best, t = max(tries, key=lambda a: a[0]["f1"])
    PARAMS.write_text(json.dumps({"threshold": t, "mad": mad, "validation_2025": best}, indent=1))
    print(best)

if __name__ == "__main__":
    main()
