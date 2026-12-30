"""Three models. Time split: train Jan-Aug, validation Sep-Oct, test Nov-Dec 2025. All inputs known at prediction time."""
import json, numpy as np, pandas as pd, heapq
from sklearn.ensemble import HistGradientBoostingClassifier as C, HistGradientBoostingRegressor as R
from sklearn.metrics import f1_score, recall_score
LEVELS=["low","medium","high","critical"]
def load(d="data"):
    rd=lambda n:pd.read_csv(f"{d}/{n}.csv",parse_dates=["ts"])
    x=rd("flows").merge(rd("crowd_density")[["ts","zone_id","effective_capacity","level","speed_m_s"]],on=["ts","zone_id"])
    x=x.merge(rd("temporal")[["ts","slot","weekday","hijri_month","hijri_day","is_ramadan","is_last_ten","is_eid","is_weekend"]],on="ts")
    return x.sort_values(["zone_id","ts"],ignore_index=True)
CAL=["slot","weekday","hijri_month","hijri_day","is_ramadan","is_last_ten","is_eid","is_weekend","zone"]
def features_a(x):
    x=x.copy(); x["zone"]=x.zone_id.astype("category").cat.codes; x["ratio"]=x.occupancy/x.effective_capacity
    g=x.groupby("zone_id"); f=["occupancy","ratio","external_in","transfer_in","transfer_out","external_out","gate_queue_system","speed_m_s","effective_capacity"]
    x["city_total"]=x.groupby("ts").occupancy.transform("sum"); f.append("city_total")
    for k in (1,2,47): x[f"ratio_lag{k}"]=g.ratio.shift(k); f.append(f"ratio_lag{k}")
    return x,f+CAL
def split(x,col="ts"):
    m=x[col].dt.month; y=x[col].dt.year; last=y!=(x[col]+pd.Timedelta("24h")).dt.year
    return x[(y==2024)&~last], x[(y==2025)&~last], x[y==2026]
def model_a(x):
    x,f=features_a(x); x["y"]=x.groupby("zone_id")["level"].shift(-1); x=x.dropna(subset=["y"])
    tr,va,te=split(x); best=None
    for depth in (4,8):
        m=C(max_depth=depth,max_iter=150,early_stopping=False,random_state=0).fit(tr[f],tr.y)
        s=f1_score(va.y,m.predict(va[f]),average="macro")
        if best is None or s>best[0]: best=(s,m,depth)
    p=best[1].predict(te[f]); hi=lambda s:s.isin(["high","critical"]) if hasattr(s,"isin") else np.isin(s,["high","critical"])
    def m_(pred):
        chg=te.y!=te.level
        return {"macro_f1":round(f1_score(te.y,pred,average="macro"),3),"recall_high_critical":round(recall_score(hi(te.y),hi(pred),zero_division=0),3),"accuracy_when_level_changes":round(float((np.asarray(pred)[chg]==te.y[chg]).mean()),3)}
    out=te[["ts","zone_id","level","y"]].assign(persistence=te.level,model_a_next_level=p)
    sc=te.merge(pd.read_csv("data/crowd_density.csv",parse_dates=["ts"])[["ts","zone_id","scenario"]],on=["ts","zone_id"],how="left").scenario
    unseen=sc.str.contains("gate_closure|compound").values
    f1=lambda q:round(f1_score(te.y[unseen],np.asarray(q)[unseen],average="macro"),3)
    return {"unseen_scenarios":{"rows":int(unseen.sum()),"model_f1":f1(p),"persistence_f1":f1(te.level.values)},"depth":best[2],"test_model":m_(p),"test_persistence":m_(te.level.values),"test_support":te.y.value_counts().to_dict()},out
def model_b(x):
    x=x.copy(); x["zone"]=x.zone_id.astype("category").cat.codes; x["arrivals"]=x.external_in+x.transfer_in
    g=x.groupby("zone_id"); res={}; preds=x[["ts","zone_id"]].copy()
    for target in ("arrivals","occupancy"):
        f=list(CAL)
        for k in (48,96,336): x[f"{target}_lag{k}"]=g[target].shift(k); f.append(f"{target}_lag{k}")  # >= 24 h old
        tr,va,te=split(x.dropna(subset=f))
        m=R(loss="absolute_error",max_iter=200,early_stopping=False,random_state=0).fit(tr[f],tr[target])
        p=np.clip(m.predict(te[f]),0,None)
        if target=="occupancy":
            q=R(loss="quantile",quantile=.9,max_iter=200,early_stopping=False,random_state=0).fit(tr[f],tr[target])
            for part in (va,te): preds.loc[part.index,"occupancy_q90"]=np.clip(q.predict(part[f]),0,None).round()
        preds.loc[va.index,f"pred_{target}"]=np.clip(m.predict(va[f]),0,None).round()
        mae=lambda d,q:round(float(np.abs(d[target]-q).mean()),1)
        res[target]={"val_mae":mae(va,np.clip(m.predict(va[f]),0,None)),"test_mae":mae(te,p),"test_mae_same_slot_last_week":mae(te,te[f"{target}_lag336"])}
        preds.loc[te.index,f"pred_{target}"]=p.round()
    return res,preds.dropna()
def allocate(preds,margin,d="data",ratio=250):
    """Optimisation (not ML): move the SAME staff total between zones, per shift, using Model B forecasts."""
    r=pd.read_csv(f"{d}/resources.csv",parse_dates=["ts"]).merge(preds,on=["ts","zone_id"])
    r["date"]=r.ts.dt.normalize(); rec=[]; 
    for (date,shift),s in r.groupby(["date","shift"]):
        total=int(s.groupby("zone_id").staff_available.first().sum())
        need={z:np.ceil(v.occupancy_q90.values/ratio)+margin for z,v in s.groupby("zone_id")}
        have=dict.fromkeys(need,0); gain=lambda z:int((need[z]>have[z]).sum())
        h=[(-gain(z),have[z],z) for z in need]; heapq.heapify(h)
        for _ in range(total):
            _,_,z=heapq.heappop(h); have[z]+=1; heapq.heappush(h,(-gain(z),have[z],z))
        rec+=[(date,shift,z,n) for z,n in have.items()]
    r=r.merge(pd.DataFrame(rec,columns=["date","shift","zone_id","recommended_staff"]),on=["date","shift","zone_id"])
    un=lambda a:int((r.staff_required-a).clip(lower=0).sum())
    return un(r.staff_available),un(r.recommended_staff),r[["ts","zone_id","pred_occupancy","pred_arrivals","staff_available","recommended_staff"]]
def model_c(preds):
    va=preds[preds.ts.dt.year==2025]; margin=min(range(6),key=lambda k:allocate(va,k)[1])  # tuned on validation only
    static,opt,table=allocate(preds[preds.ts.dt.year==2026],margin)
    return {"margin_chosen_on_validation":margin,"uncovered_staff_slots_static_plan":static,"uncovered_staff_slots_optimised":opt},table
def main():
    x=load(); a,pa=model_a(x); b,pb=model_b(x); c,pc=model_c(pb)
    out=pa.rename(columns={"y":"actual_next_level","level":"level_now"}).merge(pc,on=["ts","zone_id"])
    d=out.recommended_staff-out.staff_available
    out["decision"]=np.select([out.model_a_next_level=="critical",out.model_a_next_level=="high",d>0,d<0],["restrict_inflow_and_escalate","prepare_diversion","add_staff","release_staff"],"monitor")
    out.assign(synthetic=1).to_csv("data/predictions_decisions.csv",index=False)
    res={"note":"SYNTHETIC test results; not real-world accuracy","model_a":a,"model_b":b,"model_c":c}
    open("reports/model_results.json","w").write(json.dumps(res,indent=1,default=int)); print(json.dumps(res,default=int))
if __name__=="__main__": main()
