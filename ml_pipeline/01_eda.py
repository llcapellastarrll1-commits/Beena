import marimo

app = marimo.App()

@app.cell
def _():
    import json
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    names = ["crowd_density", "flows", "movements", "resources", "environment", "temporal",
             "events", "anomalies", "historical_demand", "predictions_decisions", "spatial_zones",
             "zone_links", "gates"]
    D = {n: pd.read_csv(f"data/{n}.csv") for n in names}
    return D, json, np, pd, plt

@app.cell
def _(D, json, np, pd):
    # الخطوة 1: فحص البيانات، قراءة فقط
    profile = {n: {"rows": len(d), "columns": list(d.columns), "missing": int(d.isna().sum().sum()),
                   "duplicates": int(d.duplicated().sum())} for n, d in D.items()}
    x = D["crowd_density"].merge(D["flows"].drop(columns=["occupancy", "synthetic"]), on=["ts", "zone_id"])
    x["ts"] = pd.to_datetime(x.ts)
    x = x.sort_values(["zone_id", "ts"], ignore_index=True)
    x["year"] = x.ts.dt.year
    x["ratio"] = x.occupancy / x.effective_capacity
    balance = x.occupancy_start + x.external_in + x.transfer_in - x.transfer_out - x.external_out - x.occupancy
    nxt = x.groupby("zone_id")["level"].shift(-1)
    change = nxt.notna() & (nxt != x.level)
    expected = pd.cut(x.ratio, [-1, .4, .65, .85, 99], labels=["low", "medium", "high", "critical"]).astype(str)
    checks = {
        "flow_balance_errors": int((balance != 0).sum()),
        "level_vs_thresholds_mismatch": int((expected != x.level).sum()),
        "over_capacity_rows": int((x.ratio > 1).sum()),
        "next_level_changes_pct": round(100 * change.sum() / nxt.notna().sum(), 2),
        "level_by_year": x.groupby("year")["level"].value_counts().unstack(fill_value=0).to_dict("index"),
        "scenarios_by_year": D["events"].assign(y=pd.to_datetime(D["events"].start).dt.year)
            .groupby("y").scenario.unique().map(sorted).to_dict(),
        "temp_vs_occupancy_corr": round(float(x.merge(D["environment"].assign(ts=pd.to_datetime(D["environment"].ts)),
            on="ts")[["temperature_c", "occupancy"]].corr().iloc[0, 1]), 3),
    }
    json.dump({"tables": profile, "checks": checks}, open("ml_pipeline/data_profile.json", "w"), indent=1, default=str)
    print(json.dumps({n: [p["rows"], p["missing"], p["duplicates"]] for n, p in profile.items()}))
    print(json.dumps(checks, default=str))
    print(D["anomalies"].head(4).to_string()); print(D["anomalies"].nunique().to_dict())
    for c in ["type", "anomaly_type", "category", "severity"]:
        if c in D["anomalies"]:
            print(D["anomalies"][c].value_counts().to_dict())
    print(D["historical_demand"].assign(y=D["historical_demand"].date.str[:4]).groupby("y")[["domestic", "external"]].sum())
    return (x,)

@app.cell
def _(plt, x):
    # الخطوة 2: الاستكشاف. السنة 2026 (الاختبار) مستبعدة من رسوم العلاقات
    seen = x[x.year < 2026]
    order = ["low", "medium", "high", "critical"]
    def save(name, fig):
        fig.tight_layout(); fig.savefig(f"ml_pipeline/figures/{name}.png", dpi=90); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 3))
    x[["level", "speed_m_s", "density_p_m2", "occupancy"]].isna().mean().plot.bar(ax=ax, title="Missing share"); save("01_missingness", fig)
    fig, ax = plt.subplots(figsize=(8, 3))
    seen.level.value_counts().reindex(order).plot.bar(ax=ax, logy=True, title="Crowd level 2024-2025 (log)"); save("02_target_balance", fig)
    fig, ax = plt.subplots(figsize=(8, 4))
    seen.assign(bad=seen.level.isin(order[2:]), hour=seen.ts.dt.hour).pivot_table(
        index="zone_id", columns="hour", values="bad").pipe(lambda t: ax.imshow(t, aspect="auto"), ) 
    ax.set_yticks(range(seen.zone_id.nunique()), sorted(seen.zone_id.unique())); ax.set_title("Share high+critical by zone and hour")
    fig.colorbar(ax.images[0]); save("02_zone_hour", fig)
    fig, ax = plt.subplots(figsize=(9, 3))
    seen.groupby(seen.ts.dt.date).ratio.mean().plot(ax=ax, title="Daily mean occupancy / capacity"); save("02_temporal_coverage", fig)
    return

if __name__ == "__main__":
    app.run()
