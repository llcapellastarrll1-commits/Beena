"""كاشف الحركة غير المعتادة v3: أربعة فحوص مباشرة، ولكل تنبيه سبب. دون تدريب نموذج.
السعة، والمسار، والبوابة تُقارن بوسيط آخر 14 يوماً. الطلب خارج البوابات يُقارن بأمس والأسبوع الماضي وبآخر 12 ساعة.
لا يكشف نوعاً خارج هذه الأربعة. الضبط على 2025: python ml_pipeline/anomaly.py"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

PARAMS = Path(__file__).parent / "runs/anomaly_v3.json"
REASONS = {"capacity": "تغيرت سعة المنطقة", "path": "تغير توزيع الحركة بين المسارات", "gate": "تغيرت حصة البوابة من الداخلين", "surge": "ارتفاع مفاجئ في الطلب"}
DAY, WINDOW, MIN_PEOPLE = 48, 14 * 48, 60   # فترات نصف ساعة، وأقل عدد لحساب الحصص

def load_moves(folder):
    return pd.read_csv(Path(folder) / "movements.csv", usecols=["ts", "from_zone", "to_zone", "persons"], parse_dates=["ts"])

def usual(s):
    """الوسيط المتحرك للماضي فقط."""
    return s.shift(1).rolling(WINDOW, min_periods=DAY).median()

def scaled(diff, floor, k):
    """الانحراف ÷ حده. الحد = الأكبر من حد أدنى ثابت وk × التذبذب المعتاد في آخر 14 يوماً، فيتسع تلقائياً مع ضجيج العد.
    ويُؤخذ الأصغر من الفترة الحالية ومتوسطها مع السابقة، ليسقط الارتفاع العابر."""
    now = diff.abs() / np.maximum(floor, k * 1.4826 * usual(diff.abs()))
    pair = diff.rolling(2, min_periods=1).mean().abs() / np.maximum(floor, k * 1.4826 * usual(diff.abs()))
    return np.minimum(now, pair * 1.25)

def signals(x, moves, p):
    """درجة كل فحص لكل وقت ومنطقة (فوق 1 تنبيه). كل مقارنة بالماضي."""
    table = lambda c: x.pivot(index="ts", columns="zone_id", values=c)
    cap, ein = table("effective_capacity"), table("external_in")
    k = p["noise"]
    out = {"capacity": scaled(cap / usual(cap) - 1, p["capacity"], k)}
    gates = [z for z in ein if ein[z].any()]
    entering = ein[gates].sum(axis=1)
    share = ein[gates].div(entering.where(entering >= MIN_PEOPLE), axis=0)
    out["gate"] = scaled(share - usual(share), p["gate"], k).reindex(columns=cap.columns)
    flow = moves.pivot_table(index="ts", columns=["from_zone", "to_zone"], values="persons", fill_value=0).reindex(cap.index, fill_value=0)
    path = pd.DataFrame(0.0, index=cap.index, columns=cap.columns)
    for origin in flow.columns.get_level_values(0).unique():
        part = flow[origin]
        if part.shape[1] < 2:
            continue
        total = part.sum(axis=1)
        s = part.div(total.where(total >= MIN_PEOPLE), axis=0)
        normal = usual(s)
        diff, closed = s - normal, (s < .02) & (normal > .1)
        size = scaled(diff, p["path"], k).max(axis=1).fillna(0)
        path[origin] = np.maximum(path[origin], size)
        for dest in [d for d in part if d in path]:   # المسار المغلق إن وُجد، وإلا المسار الذي زادت حصته
            hit = np.where(closed.any(axis=1), closed[dest], diff[dest] == diff.max(axis=1))
            path[dest] = np.maximum(path[dest], np.where(hit, size, 0))
    out["path"] = path
    waiting = x.groupby("ts").gate_queue_system.max()
    outside = entering + waiting.diff().fillna(0)          # الواصلون إلى خارج البوابات
    ratio = pd.concat([outside / (outside.shift(DAY) + 50), outside / (outside.shift(7 * DAY) + 50)], axis=1).min(axis=1, skipna=False)
    surge = np.minimum(ratio, ratio / ratio.shift(1).rolling(DAY // 2, min_periods=12).median()).clip(lower=.01)
    logs = np.log(surge)
    surge = (logs / np.maximum(np.log(p["surge"]), k * 1.4826 * usual(logs.abs()))).clip(lower=0)
    out["surge"] = pd.DataFrame({z: surge for z in cap}, index=cap.index)
    return {k: v.fillna(0) for k, v in out.items()}

def detect(x, moves, p):
    """صف لكل صف في x وبترتيبه: anomalous وreason (أقوى سبب) وscore (الدرجة ÷ الحد)."""
    s = signals(x, moves, p)
    names = list(REASONS)
    where = pd.MultiIndex.from_arrays([x.ts, x.zone_id])
    z = np.column_stack([s[k].stack().reindex(where).to_numpy() for k in names])
    best = z.argmax(1)
    score = z[np.arange(len(z)), best]
    return pd.DataFrame({"score": score, "anomalous": score > 1, "reason": np.where(score > 1, np.array(names)[best], "")}, index=x.index)

def params():
    return json.loads(PARAMS.read_text())["thresholds"]

def prepared(folder):
    import features as F
    return F.load(folder)[0].sort_values(["zone_id", "ts"], ignore_index=True)

def drift(r, shape, sd, keep=.8):
    e = r.normal(0, sd * np.sqrt(1 - keep ** 2), shape)
    for i in range(1, shape[0]):
        e[i] += keep * e[i - 1]
    return np.exp(e)

def noisy(x, moves, seed, sd=.15):
    """خطأ عدّ مستقل لكل بوابة ومسار (±15%، مترابط زمنياً) و±3% في السعة المبلغة."""
    r, x, moves = np.random.default_rng(seed), x.copy(), moves.copy()
    ts, zones = pd.Index(x.ts.unique()), pd.Index(x.zone_id.unique())
    i, j = ts.get_indexer(x.ts), zones.get_indexer(x.zone_id)
    x["external_in"] = (x.external_in * drift(r, (len(ts), len(zones)), sd)[i, j]).round()
    x["effective_capacity"] = (x.effective_capacity * r.normal(1, .2 * sd, len(x)).clip(.9, 1.1)).round()
    links = moves.from_zone + ">" + moves.to_zone
    names = pd.Index(links.unique())
    moves["persons"] = (moves.persons * drift(r, (len(ts), len(names)), sd)[ts.get_indexer(moves.ts), names.get_indexer(links)]).round()
    return x, moves

def main():
    """يضبط الحدود على 2025 بمتوسط F1 للبيانات النظيفة والمشوشة، إحداثياً."""
    import intel
    x, moves = prepared("data"), load_moves("data")
    recent = x.ts >= "2024-11-15"
    x, moves = x[recent & (x.ts < "2026-01-01")].reset_index(drop=True), moves[(moves.ts >= "2024-11-15") & (moves.ts < "2026-01-01")]
    sets = {"clean": (x, moves), "noisy": noisy(x, moves, 1)}
    def evaluate(p):
        return {n: intel.anomaly_metrics(a, detect(a, b, p).anomalous.astype(float), .5, "data", 2025) for n, (a, b) in sets.items()}
    p = {"capacity": .1, "gate": .1, "path": .15, "surge": 1.8, "noise": 4}
    grid = {"noise": [2, 2.5, 3, 3.5, 4], "path": [.12, .15, .18], "surge": [1.5, 1.6, 1.7, 1.8, 2.0], "capacity": [.1, .15], "gate": [.1]}   # لا أحداث بوابات في 2025
    for name, values in grid.items():
        scores = {v: np.mean([m["f1"] for m in evaluate({**p, name: v}).values()]) for v in values}
        p[name] = max(scores, key=scores.get)
        print(name, {k: round(float(v), 3) for k, v in scores.items()}, flush=True)
    m = evaluate(p)
    PARAMS.write_text(json.dumps({"thresholds": p, "validation_2025": m}, indent=1)); print(p, m)

if __name__ == "__main__":
    main()
