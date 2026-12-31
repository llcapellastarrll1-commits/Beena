"""تشغيل: uvicorn api:app --app-dir ml_pipeline"""
import json
from functools import lru_cache
from pathlib import Path
import pandas as pd
from fastapi import Body, FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
import agent, engine
import features as F

app = FastAPI(title="BEENA AI ENGINE")

@app.get("/models")
def models():
    return json.loads(engine.REGISTRY.read_text())

@app.get("/predict/{task}")
def predict(task: str, at: str):
    try:
        return engine.predict(task, at)
    except KeyError:
        raise HTTPException(404, "unknown task")
    except ValueError as e:
        raise HTTPException(422, str(e))

@app.get("/status")
def status():
    c = agent.config()
    items = json.loads(engine.REGISTRY.read_text())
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
def ask(question: str = Body(..., embed=True, min_length=2, max_length=1000)):
    try:
        return agent.ask(question)
    except agent.LLMError as e:
        raise HTTPException(503, str(e))

@lru_cache(maxsize=1)
def layout():
    zones = pd.read_csv(engine.DATA / "spatial_zones.csv")
    links = pd.read_csv(engine.DATA / "zone_links.csv").query("to_zone != 'OUT'")
    flows = pd.read_csv(engine.DATA / "flows.csv", parse_dates=["ts"])
    moves = pd.read_csv(engine.DATA / "movements.csv", parse_dates=["ts"])
    return zones, links, flows, moves

@app.get("/agent/tools")
def agent_tools():
    return [{"name": t["name"], "description": t["description"]} for t in agent.TOOLS]

@app.get("/map/state")
def map_state(at: str):
    """قراءة فقط: يجمع مخرجات المحركات الحالية وبيانات المحاكاة لرسم الخريطة."""
    try:
        t = pd.Timestamp(at)
        by = lambda r: {z["zone_id"]: z for z in r["zones"]}
        crowd = by(agent.predict_crowd(at)); occ = by(agent.forecast_occupancy(at))
        odd = by(agent.detect_anomalies(at)); cap = by(agent.get_zone_capacity(at))
        res = by(agent.get_resource_availability(at)); plan = agent.optimize_resource_allocation(at)
    except ValueError as e:
        raise HTTPException(422, str(e))
    zones, links, flows, moves = layout()
    now = flows[flows.ts == t].set_index("zone_id")
    proposed = by(plan)
    out = []
    for z in zones.itertuples():
        i, f = z.zone_id, now.loc[z.zone_id]
        out.append({"id": i, "name": agent.NAMES[i], "x": z.x_m, "y": z.y_m, "w": z.width_m, "h": z.height_m,
                    "occupancy": cap[i]["occupancy"], "capacity": cap[i]["effective_capacity"], "ratio": cap[i]["ratio"],
                    "level": F.level_of(cap[i]["occupancy"] / cap[i]["effective_capacity"]),
                    "inflow": int(f.external_in + f.transfer_in), "outflow": int(f.transfer_out + f.external_out),
                    "level_next": crowd[i]["level"], "confidence": crowd[i]["confidence"], "expected": occ[i]["expected"],
                    "anomalous": odd[i]["anomalous"], "staff_available": res[i]["staff_available"],
                    "staff_required": res[i]["staff_required"], "staff_proposed": proposed[i]["proposed"]})
    m = moves[moves.ts == t]
    return {"at": str(t), "synthetic": True, "zones": out, "level_bounds": F.LEVEL_BOUNDS,
            "links": links[["from_zone", "to_zone"]].values.tolist(),
            "movements": [[r.from_zone, r.to_zone, int(r.persons)] for r in m.itertuples() if r.to_zone != "OUT"],
            "static_deficit": plan["static_deficit"], "optimized_deficit": plan["optimized_effective_deficit"]}

web = Path(__file__).resolve().parents[1] / "web"
if web.exists():  # يجب أن يبقى آخر مسار
    app.mount("/", StaticFiles(directory=web, html=True))
