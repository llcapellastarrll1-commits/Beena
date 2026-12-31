"""يدرّب انحداراً موسمياً لوغاريتمياً ويكتب web/index.html. التشغيل: PYTHONPATH=src python tools/build_site.py"""
import json, numpy as np, pandas as pd
from pathlib import Path
from sklearn.linear_model import Ridge
from bayyinah.data.generate import load_settings
import official
from bayyinah.features.build import extend_future
ROOT=Path(__file__).resolve().parents[1]; cfg=load_settings()
df=pd.read_csv(ROOT/"data/processed/features.csv",parse_dates=["date"]).dropna(subset=["demand"])
def X(d):
    c={"g_"+g:d.origin_group==g for g in cfg["groups"]}
    for k in ("domestic","external"):
        cat=d.category==k
        for m in range(1,13): c[f"m_{k}{m}"]=cat&(d.hijri_month==m)
        c["h_"+k]=cat&d.is_school_holiday.astype(bool)
    for w in range(7): c[f"w_{w}"]=d.day_of_week==w
    c["j_hajj"]=(d.category=="external")&d.is_hajj_period.astype(bool)
    x=pd.DataFrame(c,index=d.index).astype(float); x["t_trend"]=(d.date-pd.Timestamp("2021-01-01")).dt.days/365.25
    return x
fit=lambda d:Ridge(alpha=.01).fit(X(d),np.log1p(d.demand))
pred=lambda m,d:np.expm1(m.predict(X(d)))
def score(y):
    tr,te=df[df.date.dt.year<y],df[df.date.dt.year==y]; p=pred(fit(tr),te); e=abs(p-te.demand)
    return {"mae":round(e.mean()),"wape":round(100*e.sum()/te.demand.sum(),1)}
m=fit(df); f=extend_future(df[["date","origin_group","category","demand","is_synthetic","hijri_year","hijri_month","hijri_day","day_of_week","is_ramadan","is_hajj_period","is_school_holiday"]],cfg["school_holiday_months"])
f=f[f.demand.isna()].copy(); x=X(f); f["p"]=pred(m,f)
# أثر كل عامل = نسبته إلى متوسط التاريخ
part=(x-X(df).mean())*m.coef_
for k,pre in (("month","m_"),("week","w_"),("hol","h_"),("trend","t_")):
    f[k]=np.expm1(part[[c for c in x if c.startswith(pre)]].sum(axis=1))*100
dates=sorted(f.date.unique())
groups={g:[[round(r.p),round(r.month,1),round(r.week,1),round(r.hol,1),round(r.trend,1)] for r in s.sort_values("date").itertuples()] for g,s in f.groupby("origin_group")}
ref={}
for g,s in f.groupby("origin_group"):
    h=df[(df.origin_group==g)&(df.date.dt.year==2026)].groupby("hijri_month").demand.mean()
    ref[g]=[round(h[mm]) for mm in s.sort_values("date").hijri_month]
daily=df.groupby(["date","hijri_month"]).demand.sum().groupby("hijri_month").mean()
data={"dates":[str(pd.Timestamp(d).date()) for d in dates],"groups":groups,"ref":ref,"months":[round(v) for v in daily],
 "val":score(2025),"test":score(2026),"per":cfg["pilgrims_per_staff"],"off":official.run(),"mon":json.loads((ROOT/"web/monitor.json").read_text())}
t=(ROOT/"tools/template.html").read_text(encoding="utf-8")
(ROOT/"web/index.html").write_text(t.replace("__DATA__",json.dumps(data)),encoding="utf-8")
print(data["val"],data["test"])
