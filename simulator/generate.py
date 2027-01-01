"""BEENA synthetic environment. Run: python generate.py [--seed 42] [--out data]
All records are SYNTHETIC. Only 2025 monthly Umrah totals (GASTAT) are used for calibration."""
import argparse, sys, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"ml_pipeline"))
from features import LEVELS, LEVEL_BOUNDS
YEARS=[2024,2025,2026]; SUB=6  # six 5-minute substeps per 30-minute slot
OFFICIAL={  # month totals; some months derived as quarter total minus published months
 "domestic":[683435,970812,7044620,2147704,1063357,907914,1982150,2682934,1982356,1915554,2059838,1614409],
 "external":[2377918,2167249,1978463,832298,197800,294320,1372163,1441629,1508407,1689704,1869569,2142252]}
# id, type, x_m, y_m, width_m, height_m, (unused, replaced by AREA x DENSITY below), mean stay (min)
ZONES=[("V-GN","entry",0,400,60,40,4000,8),("V-GS","entry",0,0,60,40,4000,8),("V-GE","entry",0,200,60,40,3500,8),
 ("V-CN","corridor",180,330,160,50,10000,10),("V-CS","corridor",180,70,160,50,10000,10),
 ("V-MT","ritual_circle",420,200,130,130,28000,45),("V-PR","prayer",420,390,150,90,20000,35),
 ("V-SA","ritual_walk",640,200,60,330,32000,50),("V-EW","exit",820,300,70,40,6000,8),("V-ES","exit",820,100,70,40,6000,8)]
EDGES=[("V-GN","V-CN",1),("V-GE","V-CN",.5),("V-GE","V-CS",.5),("V-GS","V-CS",1),
 ("V-CN","V-MT",.8),("V-CN","V-PR",.2),("V-CS","V-MT",.85),("V-CS","V-PR",.15),
 ("V-MT","V-SA",.9),("V-MT","V-PR",.1),("V-PR","V-SA",.35),("V-PR","V-EW",.3),("V-PR","V-ES",.35),
 ("V-SA","V-EW",.55),("V-SA","V-ES",.45),("V-EW","OUT",1),("V-ES","OUT",1)]
ENTRY={"V-GN":.4,"V-GS":.35,"V-GE":.25}
# السعة = المساحة الفعالة × الكثافة عند الامتلاء. المساحات افتراضية وليست مساحات المسجد الحرام، وتحتاج اعتماد مختص.
# الكثافات (شخص/م²): مشي وسعي 3 (الكثافة الحرجة 2-4، gkstill.com MovingDensity)، طواف 4 (ما فوق 4 غير مستقر، stockton.gov.uk)،
# صلاة 1.2 (نحو 0.83 م² للمصلي، al-Habubi 1998). تطبيقها على كل منطقة افتراض.
AREA={"V-GN":1000,"V-GS":1000,"V-GE":875,"V-CN":2500,"V-CS":2500,"V-MT":5250,"V-PR":12500,"V-SA":8000,"V-EW":1500,"V-ES":1500}
DENSITY={**dict.fromkeys(AREA,3),"V-MT":4,"V-PR":1.2}
# x,y,w,h للرسم فقط (مخطط غير مقيس)
ZONES=[(a,b,round(x*1.8),round(y*1.8),round(w*1.8),round(h*1.8),round(AREA[a]*DENSITY[a]),s) for a,b,x,y,w,h,c,s in ZONES]
RATIO=250; SHIFTS=["night","day","evening"]

def calendar():
    h=pd.read_csv("hijri_calendar.csv",parse_dates=["date"])
    t=pd.DataFrame({"ts":pd.date_range(f"{YEARS[0]}-01-01",f"{YEARS[-1]}-12-31 23:30",freq="30min")})
    t["date"]=t.ts.dt.normalize(); t=t.merge(h,on="date",how="left")
    t["slot"]=t.ts.dt.hour*2+t.ts.dt.minute//30; t["weekday"]=t.ts.dt.dayofweek
    t["week"]=t.ts.dt.isocalendar().week.astype(int); t["month"]=t.ts.dt.month
    t["is_weekend"]=t.weekday.isin([4,5]).astype(int); t["is_ramadan"]=(t.hijri_month==9).astype(int)
    t["is_last_ten"]=((t.hijri_month==9)&(t.hijri_day>=21)).astype(int)
    t["is_eid"]=(((t.hijri_month==10)&(t.hijri_day<=3))|((t.hijri_month==12)&t.hijri_day.between(10,13))).astype(int)
    t["is_school_holiday"]=t.month.isin([7,8]).astype(int)  # ASSUMPTION
    t["season"]=np.select([t.is_last_ten==1,t.is_ramadan==1,(t.hijri_month==12)&(t.hijri_day<=13)],["last_ten","ramadan","hajj"],"regular")
    return t

Q2026={"domestic":[9464496,3232545],"external":[5769271,861748]}
def month_totals(d):
    """2025 official months; 2026 Q1-Q2 scaled to official quarters; all else derived from 2025 Hijri-month rates."""
    out={}
    for cat,v in OFFICIAL.items():
        base=d[d.date.dt.year==2025]; rate=pd.Series([v[m-1]/pd.Period(f"2025-{m}").days_in_month for m in base.month],index=base.index).groupby(base.hijri_month).mean()
        est=d.hijri_month.map(rate); tot=est.groupby([d.date.dt.year,d.month]).sum()
        for m in range(1,13): tot[(2025,m)]=v[m-1]
        for q in (0,1):
            keys=[(2026,q*3+i) for i in (1,2,3)]; tot[keys]*=Q2026[cat][q]/tot[keys].sum()
        out[cat]=(tot.round().astype(int),est)
    return out

def time_profile(ramadan):
    h=np.arange(48)/2
    g=lambda c,w,a: a*np.exp(-.5*((np.minimum(abs(h-c),24-abs(h-c)))/w)**2)
    p=.25+(g(22,2,2.2)+g(2,2,1.2)+g(17,1.5,.7) if ramadan else g(5.5,1.5,1.0)+g(16.5,2,.8)+g(20.5,2,1.4))
    return p/p.sum()

def events(rng,dates):
    ev=[]; dates=pd.DatetimeIndex(dates)
    for y in YEARS:
        ds=dates[dates.year==y]
        kinds=[("demand_surge",30,5,2.5),("route_closure",10,6,0),("capacity_drop",10,8,.6),("staff_shortage",12,8,.65),("flow_shift",10,5,2.5)]
        if y==2026: kinds+=[("gate_closure",8,6,0),("compound",8,6,2.0)]
        for kind,n,hours,val in kinds:
            for d in rng.choice(len(ds),n,replace=False):
                start=ds[d]+pd.Timedelta(hours=int(rng.integers(6,20)))
                target={"route_closure":["V-CN>V-MT","V-CS>V-MT","V-SA>V-EW"],"capacity_drop":["V-MT","V-SA","V-PR"],"flow_shift":["V-CN>V-PR","V-CS>V-PR"],
                        "gate_closure":["V-GN","V-GS","V-GE"],"compound":["V-CN>V-MT","V-CS>V-MT"]}.get(kind,["ALL"])
                ev.append((len(ev)+1,kind,start,start+pd.Timedelta(hours=hours),str(rng.choice(target)),val,1))
    return pd.DataFrame(ev,columns=["event_id","scenario","start","end","target","multiplier","synthetic"])

# ASSUMPTION: path widths (m) and gate lanes; 80 persons/min/m, 5-minute substep
WIDTH={"V-CN>V-MT":30,"V-CS>V-MT":30,"V-MT>V-SA":25,"V-SA>V-EW":15,"V-SA>V-ES":15}
GATE_PM={"V-GN":1500,"V-GS":1400,"V-GE":1000}  # persons per minute
def walk_speed(density):
    """سرعة المشي م/ث من الكثافة: معادلة Weidmann 1993 (كما في journals.open.tudelft.nl/ejtir/article/download/4235/4136).
    قيمة معروضة فقط: مدة البقاء في المحاكاة لا تُشتق منها (ASSUMPTION)."""
    return max(1.34*(1-np.exp(-1.913*(1/max(density,.01)-1/5.4))),0.0)
def simulate(seed):
    rng=np.random.default_rng(seed); t=calendar(); days=t.date.unique(); ev=events(rng,days)
    # daily arrivals: weekday/season shape, AR(1) noise, then scaled to official month totals
    d=t.drop_duplicates("date").reset_index(drop=True)
    noise=np.zeros(len(d))
    for i in range(1,len(d)): noise[i]=.6*noise[i-1]+rng.normal(0,.07)
    shape=np.exp(noise)*np.where(d.is_weekend==1,1.18,1)*np.where(d.is_last_ten==1,1.45,1)
    daily={}
    for cat,(tot,est) in month_totals(d).items():
        x=np.zeros(len(d),int)
        for (y,m),n_ in tot.items():
            i=np.where((d.date.dt.year==y)&(d.month==m))[0]; w=shape[i]*est.values[i]; x[i]=rng.multinomial(n_,w/w.sum())
        daily[cat]=x
    total=daily["domestic"]+daily["external"]
    arrivals=np.concatenate([rng.multinomial(total[i],time_profile(d.is_ramadan[i])) for i in range(len(d))])
    ids=[z[0] for z in ZONES]; n=len(ids); ix={z:i for i,z in enumerate(ids)}
    cap=np.array([z[6] for z in ZONES],float); stay=np.array([z[7] for z in ZONES],float)
    area=np.array([AREA[z] for z in ids],float)
    PATHCAP=np.full((n,n+1),10**9)
    for a_,b_,_ in EDGES: PATHCAP[ix[a_],n if b_=="OUT" else ix[b_]]=WIDTH.get(f"{a_}>{b_}",20)*80*5
    GATECAP=np.array([GATE_PM.get(z,0)*5 for z in ids])
    N=np.zeros(n,int); queue=0; rows=[]; moves=[]
    ts=t.ts.values; active=[[] for _ in range(len(t))]
    for e in ev.itertuples():
        for k in np.where((ts>=np.datetime64(e.start))&(ts<np.datetime64(e.end)))[0]: active[k].append(e)
    for k in range(len(t)):
        ceff=cap.copy(); P=np.zeros((n,n+1)); surge=1.0; closed=set(); boost={}; tags=[]; staff_mult=1.0; shut=set()
        for e in active[k]:
            tags.append(e.scenario)
            if e.scenario=="demand_surge": surge=e.multiplier
            if e.scenario=="capacity_drop": ceff[ix[e.target]]*=e.multiplier
            if e.scenario=="route_closure": closed.add(e.target)
            if e.scenario=="flow_shift": boost[e.target]=e.multiplier
            if e.scenario=="staff_shortage": staff_mult=e.multiplier
            if e.scenario=="gate_closure": shut.add(e.target)
            if e.scenario=="compound": surge=e.multiplier; closed.add(e.target)
        for a,b,p in EDGES:
            if f"{a}>{b}" not in closed: P[ix[a],n if b=="OUT" else ix[b]]=p*boost.get(f"{a}>{b}",1)
        P/=P.sum(1,keepdims=True)
        arr=int(round(arrivals[k]*surge))  # surges add demand above the calibrated baseline
        N0=N.copy(); ein=np.zeros(n,int); tin=np.zeros(n,int); tout=np.zeros(n,int); eout=np.zeros(n,int)
        flow=np.zeros((n,n+1),int); pending=rng.multinomial(arr,[1/SUB]*SUB)
        for s in range(SUB):
            queue+=pending[s]
            speedf=np.clip(1-.25*(N/ceff),.7,1)
            want=rng.binomial(N,1-np.exp(-5*speedf/stay))
            F=np.array([rng.multinomial(want[i],P[i]) for i in range(n)])
            F=np.minimum(F,PATHCAP)
            room=np.maximum(ceff*1.3-N,0)
            for j in range(n):  # downstream limit: blocked people stay where they are
                inc=F[:,j].sum()
                if inc>room[j]: F[:,j]=np.floor(F[:,j]*room[j]/inc).astype(int)
            out=F.sum(1); inn=F[:,:n].sum(0); N=N-out+inn
            tout+=F[:,:n].sum(1); eout+=F[:,n]; tin+=inn; flow+=F
            g=np.array([0 if z in shut else ENTRY.get(z,0) for z in ids]); g=g/g.sum(); admit=np.floor(np.minimum(np.minimum(queue*g,GATECAP),np.maximum(ceff*1.3-N,0)*(g>0))).astype(int)
            # ASSUMPTION: تنظيم الدخول = الخارجون الآن + 8% من الفراغ حتى الهدف (85% من سعة الممرات والمطاف والمسعى)
            core=[ix[z] for z in ("V-CN","V-CS","V-MT","V-SA")]
            budget=max(0,F[:,n].sum()+.08*(.85*ceff[core].sum()-N[core].sum()))
            admit=np.floor(admit*min(1,budget/max(admit.sum(),1))).astype(int)
            N+=admit; ein+=admit; queue-=admit.sum()
        sc="+".join(sorted(set(tags))) or ("last_ten" if t.is_last_ten[k] else "ramadan" if t.is_ramadan[k] else "weekend" if t.is_weekend[k] else "normal")
        for i,z in enumerate(ids):
            sf=np.clip(1-.4*(N[i]/ceff[i]),.5,1)
            rows.append((t.ts[k],z,N0[i],ein[i],tin[i],tout[i],eout[i],N[i],round(ceff[i]),round(N[i]/area[i],3),round(walk_speed(N[i]/area[i]),2),round(stay[i]/sf,1),queue if z in ENTRY else 0,staff_mult,sc))
        for i,j in zip(*np.nonzero(flow)): moves.append((t.ts[k],ids[i],"OUT" if j==n else ids[j],flow[i,j]))
    c=pd.DataFrame(rows,columns="ts zone_id occupancy_start external_in transfer_in transfer_out external_out occupancy effective_capacity density_p_m2 speed_m_s dwell_min gate_queue_system staff_multiplier scenario".split())
    r=c.occupancy/c.effective_capacity
    c["level"]=pd.cut(r,[-1,*LEVEL_BOUNDS,99],labels=LEVELS).astype(str)
    mv=pd.DataFrame(moves,columns=["ts","from_zone","to_zone","persons"])
    return t,c,mv,ev,d,daily,rng

def resources(c,t,rng):
    r=c[["ts","zone_id","occupancy","effective_capacity","staff_multiplier"]].copy()
    r["shift"]=np.array(SHIFTS)[r.ts.dt.hour//8]; r["date"]=r.ts.dt.normalize()
    r["slot"]=r.ts.dt.hour*2+r.ts.dt.minute//30
    g=r.groupby(["zone_id","slot"]).occupancy
    # plan uses ONLY previous 7 days (no look-ahead)
    r["expected_occupancy"]=g.transform(lambda s:s.shift(1).rolling(7,min_periods=1).mean()).fillna(0).round()
    plan=r.groupby(["date","shift","zone_id"]).expected_occupancy.transform("max")
    avail=np.ceil(plan/RATIO*1.05)+2
    jitter=r.groupby(["date","shift","zone_id"]).ngroup()
    att=rng.normal(.96,.04,jitter.max()+1).clip(.8,1)[jitter]
    r["staff_available"]=np.floor(avail*att*r.staff_multiplier).astype(int)
    r["staff_required"]=np.ceil(r.occupancy/RATIO).astype(int)
    r["staff_used"]=np.minimum(r.staff_available,r.staff_required)
    r["staff_deficit"]=(r.staff_required-r.staff_available).clip(lower=0)
    r["staff_surplus"]=(r.staff_available-r.staff_required).clip(lower=0)
    r["teams_available"]=r.staff_available//10
    r["capacity_deficit"]=(r.occupancy-r.effective_capacity).clip(lower=0)
    r["capacity_surplus"]=(r.effective_capacity-r.occupancy).clip(lower=0)
    return r.drop(columns=["date","slot","staff_multiplier"])

def environment(t,rng):
    e=t[["ts"]].copy(); m=t.ts.dt.dayofyear; h=t.ts.dt.hour+t.ts.dt.minute/60
    ar=np.zeros(len(t))
    for i in range(1,len(t)): ar[i]=.98*ar[i-1]+rng.normal(0,.2)
    e["temperature_c"]=(31+7*np.sin(2*np.pi*(m-110)/365)+5*np.sin(2*np.pi*(h-9)/24)+ar).round(1)
    e["humidity_pct"]=(45-1.2*(e.temperature_c-31)+rng.normal(0,3,len(t))).clip(5,95).round()
    return e

def main():
    a=argparse.ArgumentParser(); a.add_argument("--seed",type=int,default=42); a.add_argument("--out",default="data"); x=a.parse_args()
    out=Path(x.out); out.mkdir(exist_ok=True)
    def save(df,name): df.assign(synthetic=1).to_csv(out/f"{name}.csv",index=False)
    t,c,mv,ev,d,daily,rng=simulate(x.seed)
    z=pd.DataFrame(ZONES,columns="zone_id zone_type x_m y_m width_m height_m safe_capacity base_stay_min".split())
    z["usable_area_m2"]=z.zone_id.map(AREA); z["design_density_p_m2"]=z.zone_id.map(DENSITY); z["geometry_type"]="virtual_local_grid_not_real_geography"; save(z,"spatial_zones")
    e=pd.DataFrame([(a_,b,p) for a_,b,p in EDGES],columns=["from_zone","to_zone","base_probability"])
    pos=z.set_index("zone_id")
    e["distance_m"]=[None if b=="OUT" else round(np.hypot(pos.x_m[b]-pos.x_m[a_],pos.y_m[b]-pos.y_m[a_])) for a_,b,_ in EDGES]
    e["bearing_deg"]=[None if b=="OUT" else round(np.degrees(np.arctan2(pos.x_m[b]-pos.x_m[a_],pos.y_m[b]-pos.y_m[a_]))%360) for a_,b,_ in EDGES]
    e["width_m"]=[WIDTH.get(f"{a_}>{b}",20) for a_,b in zip(e.from_zone,e.to_zone)]; e["capacity_per_30min"]=e.width_m*80*30; save(e,"zone_links")
    save(pd.DataFrame([(k,v,v*30,ENTRY[k]) for k,v in GATE_PM.items()],columns=["gate_id","persons_per_min","capacity_per_30min","normal_share"]),"gates"); save(t.drop(columns="date").assign(is_peak=c.groupby("ts",sort=True).external_in.sum().pipe(lambda s:(s>=s.quantile(.85)).astype(int)).values),"temporal")
    save(c[["ts","zone_id","occupancy","effective_capacity","density_p_m2","speed_m_s","dwell_min","level","scenario"]],"crowd_density")
    save(c[["ts","zone_id","occupancy_start","external_in","transfer_in","transfer_out","external_out","occupancy","gate_queue_system"]],"flows")
    save(mv,"movements"); save(resources(c,t,rng),"resources"); save(environment(t,rng),"environment"); save(ev,"events")
    h=pd.DataFrame({"date":d.date,"domestic":daily["domestic"],"external":daily["external"]})
    h["calibration"]=np.select([d.date.dt.year==2025,(d.date.dt.year==2026)&(d.month<=6)],["official_month","official_quarter"],"derived_assumption"); save(h,"historical_demand")
if __name__=="__main__": main()
