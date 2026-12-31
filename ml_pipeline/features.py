"""الخطوات 4-8: تنظيف وهندسة وتقسيم وخصائص. كل خاصية معروفة وقت التنبؤ t."""
import numpy as np
import pandas as pd

LEVELS = ["low", "medium", "high", "critical"]
# المصدر الوحيد لحدود المستويات (نسبة من السعة، والحد نفسه يتبع المستوى الأدنى). افتراض يحتاج اعتماد مختص.
LEVEL_BOUNDS = [.40, .65, .85]

def level_of(ratio):
    return LEVELS[int(np.searchsorted(LEVEL_BOUNDS, ratio, side="left"))]

HORIZONS = {"30m": 1, "1h": 2, "3h": 6, "24h": 48}  # فترات من 30 دقيقة
BASE = ["occupancy", "ratio", "external_in", "transfer_in", "transfer_out", "external_out",
        "gate_queue_system", "speed_m_s", "density_p_m2", "effective_capacity"]

def load(folder="data"):
    rd = lambda n: pd.read_csv(f"{folder}/{n}.csv", parse_dates=["ts"]).drop(columns="synthetic")
    cal = rd("temporal")[["ts", "slot", "weekday", "hijri_month", "hijri_day", "is_ramadan",
                          "is_last_ten", "is_eid", "is_weekend", "is_school_holiday"]]
    x = (rd("flows").drop(columns="occupancy")
         .merge(rd("crowd_density").drop(columns="scenario"), on=["ts", "zone_id"], validate="1:1")
         .merge(cal, on="ts", validate="m:1").merge(rd("environment"), on="ts", validate="m:1"))
    links = pd.read_csv(f"{folder}/zone_links.csv")
    return x, links[links.to_zone != "OUT"]

def clean(x):
    """قواعد الصلاحية. المخالف يُحذف ويُعد؛ تجاوز السعة حالة صحيحة وتبقى."""
    bad = ((x[["occupancy", "external_in", "transfer_in", "transfer_out", "external_out"]] < 0).any(axis=1)
           | (x.effective_capacity <= 0) | ~x.level.isin(LEVELS) | x.duplicated(["ts", "zone_id"]))
    return x[~bad].sort_values(["zone_id", "ts"], ignore_index=True), int(bad.sum())

def features(x, links):
    x = x.sort_values(["zone_id", "ts"], ignore_index=True).copy()
    x["ratio"] = x.occupancy / x.effective_capacity
    x["zone"] = x.zone_id.astype("category").cat.codes
    x["city_total"] = x.groupby("ts").occupancy.transform("sum")
    occ = x.pivot(index="ts", columns="zone_id", values="ratio")
    for name, src, dst in [("upstream_ratio", "from_zone", "to_zone"), ("downstream_ratio", "to_zone", "from_zone")]:
        near = pd.DataFrame({z: occ[links[links[dst] == z][src]].mean(axis=1) for z in occ.columns})
        x = x.merge(near.rename_axis(index="ts", columns="zone_id").stack().rename(name).reset_index(),
                    on=["ts", "zone_id"], how="left")
    x[["upstream_ratio", "downstream_ratio"]] = x[["upstream_ratio", "downstream_ratio"]].fillna(0)
    # خصائص نسبية إلى السعة: لا تعتمد على حجم المكان
    cap = x.effective_capacity
    for c in ("external_in", "transfer_in", "transfer_out", "external_out"):
        x[f"{c}_rel"] = x[c] / cap
    total_cap = x.groupby("ts").effective_capacity.transform("sum")
    x["queue_rel"], x["city_ratio"] = x.gate_queue_system / total_cap, x.city_total / total_cap
    people = x.pivot(index="ts", columns="zone_id", values="occupancy")
    near = pd.DataFrame({z: people[links[links.to_zone == z].from_zone].sum(axis=1) for z in people.columns})
    x = x.merge(near.rename_axis(index="ts", columns="zone_id").stack().rename("feeding").reset_index(), on=["ts", "zone_id"], how="left")
    x["feeding_rel"] = x.feeding / cap
    x["turnover"] = (x.transfer_out + x.external_out) / (x.occupancy + x.transfer_out + x.external_out + 1)
    g = x.groupby("zone_id")
    for k in (1, 2, 47, 335):
        x[f"ratio_lag{k}"] = g["ratio"].shift(k)
    x["ratio_delta"] = x.ratio - x.ratio_lag1
    x["net_flow"] = x.external_in + x.transfer_in - x.transfer_out - x.external_out
    x["trend_ratio"] = (x.occupancy + x.net_flow) / x.effective_capacity  # المعادلة البسيطة: استمرار التغير الأخير
    x["cap_change"] = x.effective_capacity / g["effective_capacity"].shift(1) - 1
    x["slot_sin"], x["slot_cos"] = np.sin(2 * np.pi * x.slot / 48), np.cos(2 * np.pi * x.slot / 48)
    return x

CROWD = BASE + ["city_total", "upstream_ratio", "downstream_ratio", "ratio_lag1", "ratio_lag2", "ratio_lag47",
                "ratio_lag335", "ratio_delta", "net_flow", "zone", "slot_sin", "slot_cos", "weekday",
                "hijri_month", "hijri_day", "is_ramadan", "is_last_ten", "is_eid", "is_weekend",
                "is_school_holiday", "temperature_c", "humidity_pct"]

REL = ["ratio", "external_in_rel", "transfer_in_rel", "transfer_out_rel", "external_out_rel", "queue_rel", "city_ratio",
       "feeding_rel", "turnover", "upstream_ratio", "downstream_ratio", "ratio_lag1", "ratio_lag2", "ratio_lag47",
       "ratio_lag335", "ratio_delta", "trend_ratio", "cap_change", "zone", "slot_sin", "slot_cos", "weekday",
       "is_ramadan", "is_last_ten", "is_eid", "is_weekend"]

def targets(x):
    x = x.copy()
    x["arrivals"] = x.external_in + x.transfer_in
    g = x.groupby("zone_id")
    x["y_level"] = g["level"].shift(-1)
    for name, h in HORIZONS.items():
        x[f"y_occupancy_{name}"] = g["occupancy"].shift(-h)
        x[f"y_arrivals_{name}"] = g["arrivals"].shift(-h)
    return x

def split(x, h=1):
    """التقسيم حسب وقت الهدف، ولا يعبر صف حدود السنة. 2026 لا يُلمس."""
    end = x.ts + pd.Timedelta(minutes=30 * h)
    ready = x.ratio_lag335.notna()
    return (x[ready & (x.ts.dt.year == 2024) & (end.dt.year == 2024)],
            x[ready & (x.ts.dt.year == 2025) & (end.dt.year == 2025)])
