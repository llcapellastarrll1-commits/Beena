"""وكيل بَيِّنَة: أدوات فوق المحرك، ومزود LLM من متغيرات البيئة، وحلقة استدعاء أدوات."""
import json, os, re, urllib.request, urllib.error
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
import anomaly, engine, intel
from settings import load_env

load_env()

HERE = Path(__file__).parent
NAMES = {"V-GN": "البوابة الشمالية", "V-GS": "البوابة الجنوبية", "V-GE": "البوابة الشرقية", "V-CN": "الممر الشمالي",
         "V-CS": "الممر الجنوبي", "V-MT": "المطاف", "V-PR": "المصلى", "V-SA": "المسعى", "V-EW": "المخرج الشمالي", "V-ES": "المخرج الجنوبي"}

def default_time():
    return os.getenv("BEENA_NOW", "2026-03-14T22:00")

def only(rows, zone):
    if zone and zone not in NAMES:
        raise ValueError(f"منطقة غير معروفة: {zone}")
    return [r for r in rows if not zone or r["zone_id"] == zone]

@lru_cache(maxsize=1)
def resources():
    r = pd.read_csv(engine.DATA / "resources.csv", parse_dates=["ts"]).sort_values(["ts", "zone_id"], ignore_index=True)
    return r, r.ts.to_numpy()

def at_resources(at):
    r, times = resources()
    t = np.datetime64(pd.Timestamp(at))
    part = r.iloc[np.searchsorted(times, t):np.searchsorted(times, t, side="right")]
    if part.empty:
        raise ValueError("لا توجد بيانات موارد لهذا الوقت")
    return part

def predict_crowd(at, zone_id=None):
    r = engine.predict("crowd_30m", at)
    r["zones"] = only(r["zones"], zone_id)
    return r

def _forecast(target, at, horizon, zone_id):
    r = engine.predict(f"{target}_{horizon}", at)
    r["zones"] = only(r["zones"], zone_id)
    return r

def forecast_occupancy(at, horizon="30m", zone_id=None):
    return _forecast("occupancy", at, horizon, zone_id)

def forecast_arrivals(at, horizon="30m", zone_id=None):
    return _forecast("arrivals", at, horizon, zone_id)

@lru_cache(maxsize=1)
def anomaly_table():
    """نتيجة الكاشف لكل الأوقات. يقارن بالأسبوعين السابقين فقط."""
    h = engine.store()[0].sort_values(["zone_id", "ts"], ignore_index=True)
    value, flag, cap = anomaly.detect(h, json.loads(anomaly.PARAMS.read_text()))
    ratio = h.occupancy / h.effective_capacity
    out = pd.DataFrame({"ts": h.ts, "zone_id": h.zone_id, "score": value, "flag": flag, "cap": cap,
                        "change": ratio - ratio.groupby(h.zone_id).shift(336)}).sort_values(["ts", "zone_id"], ignore_index=True)
    return out, out.ts.to_numpy()

def detect_anomalies(at, zone_id=None):
    engine.at_time(at)  # يتحقق من الوقت ووجود 7 أيام على الأقل
    h, times = anomaly_table()
    t = np.datetime64(pd.Timestamp(at))
    found = [{"zone_id": r.zone_id, "score": round(float(r.score), 2), "anomalous": bool(r.flag), "capacity_changed": bool(r.cap),
              "ratio_change_vs_last_week": round(float(r.change), 3)}
             for r in h.iloc[np.searchsorted(times, t):np.searchsorted(times, t, side="right")].itertuples()]
    return {"input_time": str(pd.Timestamp(at)), "model_id": "anomaly-zone-v2", "zones": only(found, zone_id),
            "warning": "محرك تجريبي: نحو 7 من كل 10 إنذارات كاذبة، راجع inspect_model_performance", "synthetic": True}

def get_zone_capacity(at, zone_id=None):
    r = at_resources(at)
    rows = [{"zone_id": x.zone_id, "occupancy": int(x.occupancy), "effective_capacity": int(x.effective_capacity),
             "ratio": round(x.occupancy / x.effective_capacity, 3)} for x in r.itertuples()]
    return {"input_time": str(at), "source": "data/resources.csv", "zones": only(rows, zone_id), "synthetic": True}

def get_resource_availability(at, zone_id=None):
    rows = [{"zone_id": x.zone_id, "shift": x.shift, "staff_available": int(x.staff_available),
             "staff_required": int(x.staff_required)} for x in at_resources(at).itertuples()]
    return {"input_time": str(at), "source": "data/resources.csv", "zones": only(rows, zone_id), "synthetic": True}

def _allocate(at, demand_pct=0, staff_pct=0):
    f = engine.predict("occupancy_30m", at)
    target = pd.Timestamp(at) + pd.Timedelta("30min")
    staff = at_resources(target)  # جدول المناوبة المخطط
    ids, travel = intel.travel_matrix()
    occ = np.array([z["expected"] for z in f["zones"]]) * (1 + demand_pct / 100)
    req = np.ceil(occ / 250)
    av = np.floor(staff.staff_available.to_numpy() * (1 + staff_pct / 100))
    heads, eff, moves = intel.allocate(req, av, travel)
    return {"target_time": str(target), "model_id": f["model_id"], "source": "resources.csv + توقع الإشغال", "synthetic": True,
            "static_deficit": int(np.maximum(req - av, 0).sum()), "optimized_effective_deficit": round(float(np.maximum(req - eff, 0).sum()), 1),
            "feasible": True, "zones": [{"zone_id": z, "required": int(r), "static": int(a), "proposed": int(h)} for z, r, a, h in zip(ids, req, av, heads)],
            "moves": [{"from": ids[i], "to": ids[j], "staff": v, "travel_min": round(t, 1)} for i, j, v, t in moves],
            "not_modelled": ["الموارد المتخصصة (لا توجد بيانات)", "استمرار النقل بين الفترات", "ازدحام الممرات أثناء التنقل"]}

def optimize_resource_allocation(at):
    return _allocate(at)

def compare_scenarios(at, demand_change_pct=0, staff_change_pct=0):
    return {"note": "ماذا لو: يعدّل أرقام التوقع ولا يعيد تشغيل المحاكاة", "baseline": _allocate(at),
            "scenario": _allocate(at, demand_change_pct, staff_change_pct),
            "assumptions": {"demand_change_pct": demand_change_pct, "staff_change_pct": staff_change_pct}}

def explain_prediction(at, zone_id):
    r = predict_crowd(at, zone_id)
    now = get_zone_capacity(at, zone_id)["zones"][0]
    return {**r, "current": now, "method": "SHAP من XGBoost؛ يشرح النموذج ولا يثبت السبب"}

def inspect_model_performance():
    read = lambda n: json.loads((HERE / "runs" / n).read_text())
    return {"test_2026_new_seeds": read("v3/test.json")["summary"], "anomaly_new_seeds_5001_5003": read("anomaly_check.json"),
            **read("v3/allocation.json"), "synthetic": True}

AT = {"at": {"type": "string", "description": "وقت بصيغة 2026-03-14T22:00 على رأس نصف ساعة"}}
ZONE = {"zone_id": {"type": "string", "enum": list(NAMES), "description": "؛ ".join(f"{k}={v}" for k, v in NAMES.items())}}
HOR = {"horizon": {"type": "string", "enum": ["30m", "1h", "3h", "24h"]}}
PCT = {k: {"type": "number", "minimum": -90, "maximum": 200} for k in ("demand_change_pct", "staff_change_pct")}
SPEC = [  # (الدالة، الوصف، الخصائص، المطلوب)
    (predict_crowd, "مستوى الازدحام بعد 30 دقيقة", {**AT, **ZONE}, ["at"]),
    (forecast_occupancy, "توقع الإشغال مع فترة 80%", {**AT, **HOR, **ZONE}, ["at"]),
    (forecast_arrivals, "توقع الوافدين مع فترة 80%", {**AT, **HOR, **ZONE}, ["at"]),
    (detect_anomalies, "كشف الحركة غير المعتادة", {**AT, **ZONE}, ["at"]),
    (get_zone_capacity, "الإشغال والسعة الحالية", {**AT, **ZONE}, ["at"]),
    (get_resource_availability, "الموظفون المتاحون والمطلوبون", {**AT, **ZONE}, ["at"]),
    (optimize_resource_allocation, "توزيع مقترح للموظفين لنصف الساعة القادمة", AT, ["at"]),
    (compare_scenarios, "مقارنة سيناريو بتغيير الطلب أو الموظفين بالنسبة المئوية", {**AT, **PCT}, ["at"]),
    (explain_prediction, "العوامل المؤثرة في توقع ازدحام منطقة", {**AT, **ZONE}, ["at", "zone_id"]),
    (inspect_model_performance, "أداء النماذج وحدودها", {}, []),
]
FUNCS = {f.__name__: f for f, *_ in SPEC}
TOOLS = [{"name": f.__name__, "description": d, "input_schema": {"type": "object", "properties": p, "required": r,
          "additionalProperties": False}} for f, d, p, r in SPEC]

def run_tool(name, args):
    if name not in FUNCS:
        raise KeyError(name)
    spec = next(t for t in TOOLS if t["name"] == name)["input_schema"]
    bad = set(args) - set(spec["properties"]) | set(spec["required"]) - set(args)
    if bad:
        raise ValueError(f"مدخلات غير صحيحة: {sorted(bad)}")
    for k, v in args.items():
        p = spec["properties"][k]
        if p["type"] == "string" and (not isinstance(v, str) or len(v) > 40 or v not in p.get("enum", [v])):
            raise ValueError(f"قيمة غير مقبولة: {k}")
        if p["type"] == "number" and (isinstance(v, bool) or not isinstance(v, (int, float)) or not p["minimum"] <= v <= p["maximum"]):
            raise ValueError(f"{k} يجب أن يكون رقماً بين {p['minimum']} و{p['maximum']}")
    return FUNCS[name](**args)

class LLMError(RuntimeError):
    pass

def post(url, headers, body):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"content-type": "application/json", **headers})
    try:
        with urllib.request.urlopen(req, timeout=90) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        hint = {401: "المفتاح غير صحيح أو منتهي", 403: "المفتاح لا يملك الصلاحية", 404: "اسم النموذج أو العنوان غير صحيح",
                429: "تجاوزت حد الطلبات أو الرصيد", 529: "الخدمة مزدحمة، أعيدي المحاولة"}.get(e.code, "")
        try:
            detail = json.load(e)["error"]["message"][:200]
        except Exception:
            detail = ""
        raise LLMError(f"مزود النموذج رفض الطلب ({e.code}) {hint} {detail}".strip())
    except (urllib.error.URLError, TimeoutError):
        raise LLMError("تعذر الوصول إلى مزود النموذج")

def config():
    provider = os.getenv("BEENA_LLM_PROVIDER", "anthropic")
    return {"provider": provider, "key": os.getenv("BEENA_LLM_API_KEY"),
            "model": os.getenv("BEENA_LLM_MODEL", "claude-haiku-5-5" if provider == "anthropic" else ""),
            "base": os.getenv("BEENA_LLM_BASE_URL", "https://api.anthropic.com" if provider == "anthropic" else "")}

USAGE = {"input_tokens": 0, "output_tokens": 0}
PRICES = {"claude-haiku-5-5": (0.10, 0.50), "claude-sonnet-5-6": (2, 10)}  # دولار لكل مليون رمز، ديسمبر 2026

def llm(system, messages):
    """يعيد (رسالة المساعد كما هي، النص، [(id, name, args)])."""
    c = config()
    if not c["key"] or not c["model"] or not c["base"]:
        raise LLMError("لم يُضبط مزود النموذج: BEENA_LLM_API_KEY")
    if c["provider"] == "anthropic":
        r = post(c["base"] + "/v1/messages", {"x-api-key": c["key"], "anthropic-version": "2023-06-01"},
                 {"model": c["model"], "max_tokens": int(os.getenv("BEENA_LLM_MAX_TOKENS") or 4000), "system": system, "tools": TOOLS, "messages": messages})
        u = r.get("usage", {})
        USAGE["input_tokens"] += u.get("input_tokens", 0) + u.get("cache_creation_input_tokens", 0) + u.get("cache_read_input_tokens", 0)
        USAGE["output_tokens"] += u.get("output_tokens", 0)
        if r.get("stop_reason") in ("max_tokens", "refusal"):
            raise LLMError("لم يكتمل رد النموذج: " + r["stop_reason"])
        calls = [(b["id"], b["name"], b["input"]) for b in r["content"] if b["type"] == "tool_use"]
        return {"role": "assistant", "content": r["content"]}, "".join(b.get("text", "") for b in r["content"] if b["type"] == "text"), calls
    tools = [{"type": "function", "function": {"name": t["name"], "description": t["description"], "parameters": t["input_schema"]}} for t in TOOLS]
    r = post(c["base"] + "/chat/completions", {"authorization": f"Bearer {c['key']}"},
             {"model": c["model"], "messages": [{"role": "system", "content": system}] + messages, "tools": tools})
    USAGE["input_tokens"] += r.get("usage", {}).get("prompt_tokens", 0)
    USAGE["output_tokens"] += r.get("usage", {}).get("completion_tokens", 0)
    m = r["choices"][0]["message"]
    calls = [(t["id"], t["function"]["name"], json.loads(t["function"]["arguments"] or "{}")) for t in m.get("tool_calls") or []]
    return m, m.get("content") or "", calls

def results_message(results):
    if config()["provider"] == "anthropic":
        return [{"role": "user", "content": [{"type": "tool_result", "tool_use_id": i, "content": c, "is_error": e} for i, c, e in results]}]
    return [{"role": "tool", "tool_call_id": i, "content": c} for i, c, e in results]

def unverified(answer, evidence):
    """أرقام في الجواب لا تظهر في نتائج الأدوات (فحص تقريبي للتنبيه)."""
    nums = lambda s: [float(n) for n in re.findall(r"\d+(?:\.\d+)?", s.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩٫", "0123456789.")).replace(",", ""))]
    seen = nums(evidence)
    known = seen + [v * 100 for v in seen if v <= 1]
    return [n for n in nums(answer) if n > 10 and not any(abs(n - k) <= 0.6 for k in known)]

def ask(question, model=llm, max_turns=8):
    system = (f"أنت وكيل بَيِّنَة للذكاء التشغيلي. الوقت الحالي في المحاكاة {default_time()}. "
              "أجب بالعربية. خذ كل رقم من الأدوات ولا تقدره. اذكر وقت التوقع ومعرف النموذج، وأن البيانات محاكاة. "
              "فرّق بين المقاس والمتوقع. التوصيات اقتراحات يقرها المشغل. إن فشلت أداة فقل ذلك ولا تعوض برقم.")
    messages, trace, evidence = [{"role": "user", "content": question}], [], question + default_time()
    for _ in range(max_turns):
        message, text, calls = model(system, messages)
        messages.append(message)
        if not calls:
            return {"answer": text, "trace": trace, "unverified_numbers": unverified(text, evidence), "synthetic": True}
        results = []
        for call_id, name, args in calls:
            try:
                out, failed = json.dumps(run_tool(name, args), ensure_ascii=False, default=str), False
                evidence += out
            except Exception as e:
                out, failed = f"فشلت الأداة: {e}", True
            trace.append({"tool": name, "args": args, "ok": not failed})
            results.append((call_id, out, failed))
        messages += results_message(results)
    raise LLMError("تجاوز الوكيل الحد الأقصى للخطوات")
