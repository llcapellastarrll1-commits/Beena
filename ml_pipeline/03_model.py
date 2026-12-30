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
    from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay
    import demand as D
    import features as F
    import train as T
    return ConfusionMatrixDisplay, D, F, PrecisionRecallDisplay, T, joblib, json, np, pd, plt

@app.cell
def _(F, json, pd):
    names = ["persistence", "logistic", "tree", "forest", "xgboost", "catboost"]
    crowd = pd.DataFrame([json.load(open(f"ml_pipeline/runs/{n}.json")) for n in names])
    crowd.to_csv("ml_pipeline/runs/crowd_comparison.csv", index=False)
    print(crowd.to_string(index=False))
    return

@app.cell
def _(ConfusionMatrixDisplay, D, F, PrecisionRecallDisplay, T, joblib, np, plt):
    tr, va = T.data()
    y = va.y_level.map(F.LEVELS.index).to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, (title, pred) in zip(axes, [("persistence", va.level.map(F.LEVELS.index).to_numpy()),
                                        ("xgboost", np.load("ml_pipeline/runs/xgboost_val.npy"))]):
        ConfusionMatrixDisplay.from_predictions(y, pred, ax=ax, display_labels=F.LEVELS, normalize="true",
                                                values_format=".2f", colorbar=False)
        ax.set_title(title)
    fig.tight_layout(); fig.savefig("ml_pipeline/figures/12_confusion.png", dpi=90); plt.close(fig)
    fig2, ax2 = plt.subplots(figsize=(6, 4))
    for name in ["logistic", "forest", "xgboost"]:
        proba = joblib.load(f"ml_pipeline/runs/{name}.joblib").predict_proba(T.F_X(va))
        PrecisionRecallDisplay.from_predictions(y >= 2, proba[:, 2:].sum(axis=1), name=name, ax=ax2)
    ax2.set_title("High or critical, validation 2025")
    fig2.tight_layout(); fig2.savefig("ml_pipeline/figures/12_pr_curve.png", dpi=90); plt.close(fig2)
    _, dv, cols = D.frame(D.data(), "occupancy", "1h")
    err = joblib.load("ml_pipeline/runs/demand_xgboost_1h.joblib").predict(dv[cols]) - dv.y
    fig3, ax3 = plt.subplots(figsize=(7, 3))
    ax3.hist(err.clip(-300, 300), bins=60); ax3.set_title("XGBoost occupancy error, 1 h (persons, clipped)")
    fig3.tight_layout(); fig3.savefig("ml_pipeline/figures/12_residuals.png", dpi=90); plt.close(fig3)
    return

if __name__ == "__main__":
    app.run()
