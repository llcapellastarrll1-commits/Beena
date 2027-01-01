"""اختبار مرة واحدة بعد تثبيت الإعدادات: الكاشف v3 مقابل v2، ونطاق 80% الجديد مقابل السابق. بذور 5201-5205 (سنة 2026).
البذور 5101-5103 استُهلكت في محاولة أولى: دقة 0.90 نظيفة و0.16 مع ضجيج، فأُعيد تصميم الحدود لتتسع مع الضجيج.
الضجيج في anomaly.noisy: ±15% (كالضبط) و±25% (لم يُضبط عليه)."""
import json, sys, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, "ml_pipeline")
import anomaly as A
import features as F
import forecast as V
import intel
import worlds as W

OUT, WORLDS = Path("ml_pipeline/runs/anomaly_v3_test.json"), {5201: 1.0, 5202: 1.0, 5203: 1.0, 5204: .8, 5205: 1.2}

def v2(x):
    """الكاشف السابق (المرحلة 4)، للمقارنة فقط."""
    p, sig = json.loads(Path("ml_pipeline/runs/anomaly_v2.json").read_text()), ["external_in", "transfer_in", "transfer_out", "external_out", "occupancy"]
    g, s = x.groupby("zone_id"), {}
    share = x[sig] / (x.groupby("ts")[sig].transform("sum") + 1)
    for lag in (336, 672):
        old = g[sig].shift(lag)
        for name, d in ((f"flow{lag}", (x[sig] - old) / np.sqrt(old + 200)), (f"share{lag}", share - share.groupby(x.zone_id).shift(lag))):
            z = pd.DataFrame({c: d[c].abs() / x.zone_id.map(p["mad"][name][c]).replace(0, np.nan) for c in sig})
            s[name] = np.where(d.isna().all(axis=1), np.nan, np.sort(z.fillna(0).to_numpy(), axis=1)[:, -2:].mean(1))
    value = np.nan_to_num(np.fmax(np.fmin(s["flow336"], s["flow672"]), np.fmin(s["share336"], s["share672"])))
    return (value > p["threshold"]) | ((x.effective_capacity / g.effective_capacity.shift(336) - 1).abs() > .05).to_numpy()

def coverage(full, name, res):
    old = json.loads((V.RUNS / "intervals.json").read_text())
    for target in ("occupancy", "arrivals"):
        for h in F.HORIZONS:
            x = V.frame(full, target, h)
            x = x[x.ts.dt.year == 2026].dropna(subset=V.COLS + ["y"])
            pred, true, cap = V.predict(target, h, x), x[f"y_{target}_{h}"].to_numpy(), x.effective_capacity.to_numpy()
            busy = (pred >= pd.Series(pred, index=x.index).groupby(x.zone_id).transform(lambda s: s.quantile(.9))).to_numpy()
            e = np.array([old[f"{target}_{h}"][z][k] for z, k in zip(x.zone_id, np.digitize(pred / cap, [.2, .4, .65]))])
            for label, (lo, hi) in {"before": (np.clip(pred + e[:, 0] * cap, 0, None), pred + e[:, 1] * cap), "after": V.bounds(target, h, x.zone_id, pred, cap)}.items():
                ok = (true >= lo) & (true <= hi)
                res.setdefault(f"{target}_{h}", {}).setdefault(label, []).append([float(ok.mean()), float(ok[busy].mean()), float((hi - lo).mean())])

def main():
    if OUT.exists():
        sys.exit("نُفذ من قبل")
    worlds, cover = {}, {}
    for seed, cap in WORLDS.items():
        with tempfile.TemporaryDirectory() as folder:
            W.generate(folder, seed, cap=cap)
            x, moves = A.prepared(folder), A.load_moves(folder)
            raw, links = F.load(folder)
            m = lambda flag, **k: intel.anomaly_metrics(x, np.asarray(flag, float), .5, folder, 2026, **k)
            xn, mn = A.noisy(x, moves, seed)
            xh, mh = A.noisy(x, moves, seed + 1, .25)
            clean = A.detect(x, moves, A.params()).anomalous
            worlds[seed] = {"capacity": cap, "v2": m(v2(x)), "v3": m(clean), "v2_noisy": m(v2(xn)), "v3_noisy": m(A.detect(xn, mn, A.params()).anomalous),
                            "v3_noisy25": m(A.detect(xh, mh, A.params()).anomalous),
                            "v3_unseen_types_event_recall": m(clean, scenarios=["gate_closure", "compound"])["event_recall"]}
        full = F.targets(F.features(F.clean(raw)[0], links))
        coverage(full[full.ts >= "2025-12-15"], seed, cover)
        print(seed, worlds[seed], flush=True)
    mean = lambda k, f: round(float(np.mean([w[k][f] for w in worlds.values()])), 3)
    summary = {k: {f: mean(k, f) for f in ("precision", "recall", "event_recall", "false_positive_rate")} for k in ("v2", "v3", "v2_noisy", "v3_noisy", "v3_noisy25")}
    summary["v3_unseen_types_event_recall"] = round(float(np.mean([w["v3_unseen_types_event_recall"] for w in worlds.values()])), 3)
    inter = {t: {l: dict(zip(("all", "busy", "width"), np.mean(v, axis=0).round(3).tolist())) for l, v in d.items()} for t, d in cover.items()}
    OUT.write_text(json.dumps({"summary": summary, "intervals": inter, "worlds": worlds}, indent=1))
    print(json.dumps(summary, indent=1)); [print(k, v) for k, v in inter.items()]

if __name__ == "__main__":
    main()
