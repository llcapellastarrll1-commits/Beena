"""أرقام الهيئة العامة للإحصاء (معتمرو الداخل والخارج) واختبار تقدير 2026 من أنماط 2025."""
import pandas as pd
from bayyinah.data.calendar import load_calendar
# 2025 شهرياً من نشرات GASTAT؛ الشهر الأوسط أو المتبقي = مجموع الربع ناقص الشهرين المنشورين
M={"domestic":[683435,970812,7044620,2147704,1063357,907914,1982150,2682934,1982356,1915554,2059838,1614409],
   "external":[2377918,2167249,1978463,832298,197800,294320,1372163,1441629,1508407,1689704,1869569,2142252]}
Q26={"domestic":[9464496,3232545],"external":[5769271,861748]}
def run():
    c=load_calendar(); y=lambda n:c[c.date.dt.year==n].copy()
    out={"m":M,"test":[],"jan":{}}
    a,b,n=y(2025),y(2026),y(2027)
    for k,v in M.items():
        a["r"]=[v[d.month-1]/d.days_in_month for d in a.date]
        rate=a.groupby("hijri_month").r.mean()
        p=b.hijri_month.map(rate).groupby(b.date.dt.quarter).sum()
        for q in (1,2):
            real=Q26[k][q-1]
            out["test"].append([k,q,real,round(p[q]),sum(v[(q-1)*3:q*3])])
        out["jan"][k]=round(n[n.date.dt.month==1].hijri_month.map(rate).sum())
    return out
