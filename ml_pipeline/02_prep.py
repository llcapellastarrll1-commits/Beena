import marimo

app = marimo.App()

@app.cell
def _():
    import sys
    sys.path.insert(0, "ml_pipeline")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    import features as F
    return F, pd, plt

@app.cell
def _(F, pd):
    raw, links = F.load()
    data, removed = F.clean(raw)
    full = F.targets(F.features(data, links))
    train, val = F.split(full)
    # اختبار التسرب: حذف المستقبل لا يغير خصائص الماضي
    cut = pd.Timestamp("2025-03-15 22:00")
    past = F.features(data[data.ts <= cut], links)
    pd.testing.assert_frame_equal(past[F.CROWD].reset_index(drop=True),
        full[full.ts <= cut][F.CROWD].reset_index(drop=True), check_dtype=False)
    print("rows", len(raw), "removed", removed, "train", len(train), "val", len(val), "features", len(F.CROWD))
    for name, part in [("train", train), ("val", val)]:
        v = part.y_level.value_counts()
        print(name, v.to_dict(), "changes", int((part.y_level != part.level).sum()),
              "persistence_acc", round(float((part.y_level == part.level).mean()), 4))
    print("nan", int(train[F.CROWD].isna().sum().sum() + val[F.CROWD].isna().sum().sum()), "LEAK_TEST_OK")
    print({n: [len(a) for a in F.split(full, h)] for n, h in F.HORIZONS.items()})
    return train, val

@app.cell
def _(F, pd, plt, train, val):
    fig, ax = plt.subplots(figsize=(8, 3))
    pd.DataFrame({"train 2024": train.y_level.value_counts(), "val 2025": val.y_level.value_counts()}
                 ).reindex(F.LEVELS).plot.bar(ax=ax, logy=True, title="Target classes per split (log)")
    fig.tight_layout(); fig.savefig("ml_pipeline/figures/04_split.png", dpi=90); plt.close(fig)
    fig2, ax2 = plt.subplots(figsize=(8, 3))
    train.boxplot(column="ratio", by="y_level", ax=ax2, showfliers=False)
    fig2.suptitle(""); ax2.set_title("Current occupancy ratio by next level (train)")
    fig2.tight_layout(); fig2.savefig("ml_pipeline/figures/07_ratio_vs_next.png", dpi=90); plt.close(fig2)
    return

if __name__ == "__main__":
    app.run()
