"""تشغيل: uvicorn api:app --app-dir ml_pipeline"""
import json
from pathlib import Path
from fastapi import Body, FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
import agent, engine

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

web = Path(__file__).resolve().parents[1] / "web"
if web.exists():  # يجب أن يبقى آخر مسار
    app.mount("/", StaticFiles(directory=web, html=True))
