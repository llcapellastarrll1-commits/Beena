"""يستخرج ثلاثة أيام من حزمة المحاكاة sim إلى web/monitor.json. التشغيل: python tools/build_monitor.py ../sim"""
import sys,json,pandas as pd
from pathlib import Path
S=Path(sys.argv[1])/"data"; rd=lambda n:pd.read_csv(S/f"{n}.csv",parse_dates=["ts"])
c=rd("crowd_density"); p=rd("predictions_decisions"); z=pd.read_csv(S/"spatial_zones.csv"); l=pd.read_csv(S/"zone_links.csv")
c["day"]=c.ts.dt.strftime("%Y-%m-%d"); c["bad"]=c.level.isin(["high","critical"])
s=c.groupby("day").agg(bad=("bad","sum"),mean=("occupancy","mean"),sc=("scenario",lambda x:"|".join(set(x))))
test=s[s.index>="2026-01-01"]
days=[("يوم عادي",test[test.sc.isin(["normal","weekend","normal|weekend"])]["mean"].sort_values().index[len(test)//4]),
      ("يوم ذروة خارج رمضان",test[(test.index<"2026-02-18")|(test.index>"2026-03-23")].bad.idxmax()),("يوم في رمضان",s.loc["2026-02-18":"2026-03-19"].bad.idxmax())]
L=["low","medium","high","critical"]; p=p.set_index(["ts","zone_id"]); out={"zones":z[["zone_id","x_m","y_m","width_m","height_m","effective_capacity" if "effective_capacity" in z else "safe_capacity"]].values.tolist(),
 "links":l[l.to_zone!="OUT"][["from_zone","to_zone"]].values.tolist(),"days":[]}
for name,d in days:
    frames=[]
    for ts,g in c[c.day==d].groupby("ts"):
        g=g.set_index("zone_id"); row=[]
        for zid in z.zone_id:
            r=g.loc[zid]; k=(ts,zid); q=p.loc[k] if k in p.index else None
            row.append([int(r.occupancy),int(r.effective_capacity),L.index(r.level)]+([L.index(q.model_a_next_level),int(q.recommended_staff),int(q.staff_available)] if q is not None else []))
        frames.append(row)
    out["days"].append({"name":name,"date":d,"f":frames})
(Path(__file__).resolve().parents[1]/"web/monitor.json").write_text(json.dumps(out,separators=(",",":")))
print([(n,d) for n,d in days])
