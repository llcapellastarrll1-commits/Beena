"""Quality, anomaly and distribution reports."""
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
c=pd.read_csv("data/crowd_density.csv",parse_dates=["ts"]); c["ratio"]=c.occupancy/c.effective_capacity
# anomaly: robust z-score against the same zone and half-hour
g=c.groupby(["zone_id",c.ts.dt.hour*2+c.ts.dt.minute//30]).occupancy
med=g.transform("median"); mad=(c.occupancy-med).abs().groupby([c.zone_id,c.ts.dt.hour*2+c.ts.dt.minute//30]).transform("median")
flag=(0.6745*(c.occupancy-med)/(mad+1)).abs()>5
ev=c.scenario.str.contains("surge|closure|capacity|flow"); ram=c.ts.dt.normalize().isin(pd.read_csv("data/temporal.csv",parse_dates=["ts"]).query("is_ramadan==1").ts.dt.normalize())
c.assign(anomaly=flag.astype(int))[flag][["ts","zone_id","occupancy","scenario","anomaly"]].to_csv("data/anomalies.csv",index=False)
tab=lambda d:d.to_markdown() if False else "```\n"+d.to_string()+"\n```"
def plot(s,name):
    plt.figure(figsize=(9,3.5)); s.plot(); plt.title(f"SYNTHETIC - {name}"); plt.tight_layout(); plt.savefig(f"reports/{name}.png",dpi=90); plt.close()
plot(c.groupby(c.ts.dt.date).occupancy.mean(),"daily_mean_occupancy")
plot(c.groupby([c.ts.dt.hour,"zone_id"]).occupancy.mean().unstack(),"hourly_by_zone")
open("reports/quality_report.md","w").write(f"""# Data quality (SYNTHETIC)
Rows: {len(c):,}. Missing values: {int(c.isna().sum().sum())}. Duplicate keys: {int(c.duplicated(['ts','zone_id']).sum())}.
Run `python -m unittest discover -s tests` for the integrity checks.

## Levels
{tab(c.level.value_counts())}
High/critical are rare: check class support before trusting Model A.

## Anomaly detector (robust z > 5)
Flagged {int(flag.sum()):,}. Share inside injected events: {ev[flag].mean():.1%} (base rate {ev.mean():.1%}). Share in Ramadan: {ram[flag].mean():.1%}.
Ramadan is a real seasonal shift in this data, so a plain slot baseline flags it too.
""")
open("reports/distribution_report.md","w").write(f"""# Distributions (SYNTHETIC)
## By zone (occupancy / capacity)
{tab(c.groupby('zone_id').ratio.describe().round(3))}
## By year and month
{tab(c.groupby([c.ts.dt.year,c.ts.dt.month]).agg(mean_occupancy=('occupancy','mean'),not_low=('level',lambda s:(s!='low').mean())).round(3))}
## By scenario (single-tag)
{tab(c[~c.scenario.str.contains('+',regex=False)].groupby('scenario').ratio.agg(['count','mean','max']).round(3))}

![](daily_mean_occupancy.png)
![](hourly_by_zone.png)
""")
