"""تشغيل: uvicorn api:app --app-dir ml_pipeline"""
import hashlib, json, threading, time
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import Literal
import numpy as np
import pandas as pd
from fastapi import Body, FastAPI, HTTPException, Query, Request, Response
from fastapi.staticfiles import StaticFiles
import agent, anomaly, engine, security
import features as F
import forecast as V
import storage as S

WEB = Path(__file__).resolve().parents[1] / "web"

@asynccontextmanager
async def lifespan(app):
    threading.Thread(target=warm, daemon=True).start()   # يجهز الجداول دون تأخير بدء الخادم
    yield

app = FastAPI(title="BEENA AI ENGINE", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
security.install(app, WEB)

@app.post("/auth/login")
def login(request: Request, response: Response, name: str = Body(max_length=30), password: str = Body(max_length=200)):
    token = security.login(name, password)
    secure = request.url.scheme == "https" or request.headers.get("x-forwarded-proto") == "https"
    response.set_cookie(security.COOKIE, token, max_age=security.HOURS * 3600, httponly=True, samesite="strict", secure=secure)
    return {"ok": True}

@app.post("/auth/logout")
def logout(request: Request, response: Response):
    security.logout(request.cookies.get(security.COOKIE))
    response.delete_cookie(security.COOKIE)
    return {"ok": True}

@app.get("/auth/me")
def me(request: Request):
    return request.state.user

@app.get("/audit")
def audit(limit: int = Query(100, ge=1, le=500)):
    return S.rows("select at, user, action, detail from audit order by id desc limit ?", limit)

@app.get("/models")
def models():
    return json.loads(engine.REGISTRY.read_text(encoding="utf-8"))

@app.get("/predict/{task}")
def predict(task: str, at: str = Query(max_length=40)):
    try:
        return engine.predict(task, at)
    except KeyError:
        raise HTTPException(404, "unknown task")
    except ValueError as e:
        raise HTTPException(422, str(e))

@app.get("/status")
def status():
    c = agent.config()
    items = models()
    return {"models_active": sum(m["status"] == "active" for m in items), "llm_configured": bool(c["key"] and c["model"]),
            "llm_model": c["model"], "now": agent.default_time(), "zones": agent.NAMES, "data": "synthetic"}

@app.post("/tools/{name}")
def tool(name: str, args: dict = Body(default={})):
    try:
        return agent.run_tool(name, args)
    except KeyError:
        raise HTTPException(404, "أداة غير معروفة")
    except (ValueError, TypeError) as e:
        raise HTTPException(422, str(e))

@app.post("/agent/ask")
def ask(request: Request, question: str = Body(..., embed=True, min_length=2, max_length=1000)):
    c = agent.config()
    if not (c["key"] and c["model"]):   # دون مفتاح: إجابات بالقواعد من الأدوات نفسها
        import rules
        return rules.answer(question)
    if c["key"]:
        security.check_daily()
        S.audit(request.state.user["name"], "agent_ask", question)
    try:
        return agent.ask(question)
    except agent.LLMError as e:
        raise HTTPException(503, str(e))

@app.get("/agent/tools")
def agent_tools():
    return [{"name": t["name"], "description": t["description"]} for t in agent.TOOLS]

ACTIONS = {"seen": "تم الاستلام", "dispatched": "أُرسل فريق", "dismissed": "إنذار غير صحيح"}

@app.get("/alerts/acks")
def acks(at: str = Query(max_length=40)):
    return S.rows("select zone_id, action, user, at from acks where slot=? order by id", slot(at))

@app.post("/alerts/ack")
def acknowledge(request: Request, at: str = Body(max_length=40), zone_id: str = Body(max_length=10),
                action: Literal["seen", "dispatched", "dismissed"] = Body()):
    if zone_id not in agent.NAMES:
        raise HTTPException(422, "منطقة غير معروفة")
    user, t = request.state.user["name"], slot(at)
    S.db().execute("insert into acks(slot, zone_id, action, user, at) values(?,?,?,?,?)", (t, zone_id, action, user, time.time()))
    S.audit(user, "alert_" + action, f"{t} {zone_id}")
    return acks(at)

def slot(at):
    try:
        return pd.Timestamp(at).strftime("%Y-%m-%dT%H:%M")
    except ValueError as e:
        raise HTTPException(422, str(e))

@lru_cache(maxsize=1)
def layout():
    zones = pd.read_csv(engine.DATA / "spatial_zones.csv")
    links = pd.read_csv(engine.DATA / "zone_links.csv").query("to_zone != 'OUT'")
    moves = pd.read_csv(engine.DATA / "movements.csv", parse_dates=["ts"]).query("to_zone != 'OUT'").sort_values("ts", kind="stable", ignore_index=True)
    flows = pd.read_csv(engine.DATA / "flows.csv", parse_dates=["ts"]).sort_values(["ts", "zone_id"], ignore_index=True)
    return zones, links, (flows, flows.ts.to_numpy()), (moves, moves.ts.to_numpy())

def rows_at(table, t):
    frame, times = table
    return frame.iloc[np.searchsorted(times, np.datetime64(t)):np.searchsorted(times, np.datetime64(t), side="right")]

@lru_cache(maxsize=1)
def version():
    """يتغير مع النماذج أو البيانات، فتُحسب اللقطات من جديد."""
    data = engine.DATA / "flows.csv"
    return hashlib.sha256(b"".join(p.read_bytes() for p in (engine.REGISTRY, Path(__file__), anomaly.PARAMS, V.RUNS / "intervals_v2.json")) + f"{data.stat().st_size}{data.stat().st_mtime_ns}".encode()).hexdigest()[:16]

_lock = threading.Lock()

@app.get("/map/state")
def map_state(at: str = Query(max_length=40)):
    """يجمع مخرجات المحركات لرسم الخريطة. تُحسب اللقطة مرة واحدة لكل وقت وتُخزن."""
    key = slot(at)
    if pd.Timestamp(at) != pd.Timestamp(key):
        raise HTTPException(422, "الوقت على رأس نصف ساعة")
    found = S.snapshot(key, version())
    if found is None:
        with _lock:
            found = S.snapshot(key, version())
            if found is None:
                found = build_state(key)
                S.save_snapshot(key, version(), found)
    return found

def build_state(at):
    try:
        t = pd.Timestamp(at)
        by = lambda r: {z["zone_id"]: z for z in r["zones"]}
        crowd = by(agent.predict_crowd(at)); occ = by(agent.forecast_occupancy(at))
        odd = by(agent.detect_anomalies(at)); cap = by(agent.get_zone_capacity(at))
        res = by(agent.get_resource_availability(at)); plan = agent.optimize_resource_allocation(at)
    except ValueError as e:
        raise HTTPException(422, str(e))
    zones, links, flows, moves = layout()
    now = rows_at(flows, t).set_index("zone_id")
    proposed = by(plan)
    out = []
    for z in zones.itertuples():
        i, f = z.zone_id, now.loc[z.zone_id]
        out.append({"id": i, "name": agent.NAMES[i], "x": z.x_m, "y": z.y_m, "w": z.width_m, "h": z.height_m,
                    "occupancy": cap[i]["occupancy"], "capacity": cap[i]["effective_capacity"], "ratio": cap[i]["ratio"],
                    "level": F.level_of(cap[i]["occupancy"] / cap[i]["effective_capacity"]),
                    "density": round(cap[i]["occupancy"] / z.usable_area_m2, 2) if hasattr(z, "usable_area_m2") else None,
                    "inflow": int(f.external_in + f.transfer_in), "outflow": int(f.transfer_out + f.external_out),
                    "level_next": crowd[i]["level"], "confidence": crowd[i]["confidence"], "expected": occ[i]["expected"],
                    "anomalous": odd[i]["anomalous"], "anomaly_reason": odd[i]["reason"], "staff_available": res[i]["staff_available"],
                    "staff_required": res[i]["staff_required"], "staff_proposed": proposed[i]["proposed"]})
    return {"at": str(t), "synthetic": True, "zones": out, "level_bounds": F.LEVEL_BOUNDS,
            "links": links[["from_zone", "to_zone"]].values.tolist(),
            "movements": [[r.from_zone, r.to_zone, int(r.persons)] for r in rows_at(moves, t).itertuples()],
            "static_deficit": plan["static_deficit"], "optimized_deficit": plan["optimized_effective_deficit"]}

def warm():
    with _lock:
        engine.table(); agent.anomaly_table(); agent.resources(); layout()

if WEB.exists():  # يجب أن يبقى آخر مسار
    app.mount("/", StaticFiles(directory=WEB, html=True))
