import marimo

app = marimo.App()

@app.cell
def _():
    import json, sys
    sys.path.insert(0, "ml_pipeline")
    import joblib
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import xgboost
    import demand as D
    import features as F
    import train as T
    return D, F, T, joblib, json, np, pd, plt, xgboost

@app.cell
def _(F, T, joblib, json, np, pd, plt, xgboost):
    # الخطوة 13 للحشود على تحقق 2025
    _, va = T.data()
    model = joblib.load("ml_pipeline/runs/xgboost.joblib")
    proba = model.predict_proba(T.F_X(va))
    y = va.level.map(F.LEVELS.index).to_numpy() * 0 + va.y_level.map(F.LEVELS.index).to_numpy()
    s = va.assign(y=y, pred=proba.argmax(1), p_bad=proba[:, 2:].sum(1), hour=va.ts.dt.hour,
                  onset=(y >= 2) & (va.level.map(F.LEVELS.index).to_numpy() < 2))
    on = s[s.onset]
    by_zone = on.assign(hit=on.pred >= 2).groupby("zone_id").hit.agg(["mean", "size"])
    quiet = s[s.y < 2]
    print(by_zone.round(2).to_dict("index"))
    print("onset in ramadan", round(float(on.is_ramadan.mean()), 3), "false alarms", int((quiet.pred >= 2).sum()), "missed bad", int(((s.y >= 2) & (s.pred < 2)).sum()))
    bins = pd.cut(s.p_bad, [0, .1, .3, .5, .7, .9, 1], include_lowest=True)
    cal = s.assign(bad=s.y >= 2).groupby(bins, observed=True)[["p_bad", "bad"]].mean()
    print(cal.round(3).to_string())
    sample = va.sample(4000, random_state=0)
    contrib = model.get_booster().predict(xgboost.DMatrix(T.F_X(sample)), pred_contribs=True)
    imp = pd.Series(np.abs(contrib[:, :, :-1]).mean(axis=(0, 1)), index=F.CROWD).nlargest(10)
    print(imp.round(3).to_dict())
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    by_zone["mean"].plot.bar(ax=axes[0], title="Onset recall by zone")
    axes[1].plot(cal.p_bad, cal.bad, marker="o"); axes[1].plot([0, 1], [0, 1], "--"); axes[1].set_title("Calibration, high or critical")
    imp[::-1].plot.barh(ax=axes[2], title="Mean |SHAP|")
    fig.tight_layout(); fig.savefig("ml_pipeline/figures/13_errors.png", dpi=80); plt.close(fig)
    return

@app.cell
def _(D, F, joblib, json, np):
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
    return

if __name__ == "__main__":
    app.run()
