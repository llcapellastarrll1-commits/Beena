"""يبني عوالم محاكاة بسعات ومدد بقاء وطلب مختلفة، ويحفظ خصائصها في ذاكرة مؤقتة خارج المستودع."""
import os, sys, tempfile
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "ml_pipeline"), str(ROOT / "simulator")]
import features as F
import generate as G

CACHE = Path(os.getenv("BEENA_WORLDS", ROOT / "data_worlds"))
BASE = list(G.ZONES)

def generate(folder, seed, cap=1.0, stay=1.0, demand=1.0):
    """cap وstay: رقم واحد أو رقم لكل منطقة. demand: مضاعف كل الطلب."""
    n, base = len(BASE), G.month_totals
    cap, stay = np.broadcast_to(cap, n), np.broadcast_to(stay, n)
    G.ZONES = [(*z[:6], int(round(z[6] * c)), z[7] * s) for z, c, s in zip(BASE, cap, stay)]
    G.month_totals = lambda d: {k: ((t * demand).round().astype(int), e) for k, (t, e) in base(d).items()}
    argv, sys.argv = sys.argv, ["generate.py", "--seed", str(seed), "--out", str(folder)]
    try:
        G.main()
    finally:
        sys.argv, G.ZONES, G.month_totals = argv, BASE, base

def world(name, year, **kw):
    """خصائص وأهداف سنة واحدة (مع أسبوعين قبلها للتاريخ)."""
    path = CACHE / f"{name}_{year}.pkl"
    if path.exists():
        return pd.read_pickle(path)
    CACHE.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as folder:
        generate(folder, **kw)
        raw, links = F.load(folder)
    raw = raw[(raw.ts >= f"{year - 1}-12-15") & (raw.ts < f"{year + 1}-01-01")]
    x = F.targets(F.features(F.clean(raw)[0], links))
    x["world"] = name
    num = x.select_dtypes("float64").columns
    x[num] = x[num].astype("float32")
    x.to_pickle(path)
    return x

def random_world(seed):
    r = np.random.default_rng(seed)
    n = len(BASE)
    return dict(seed=seed, cap=(r.uniform(.75, 1.3) * r.uniform(.88, 1.14, n)).round(3),
                stay=(r.uniform(.8, 1.4) * r.uniform(.9, 1.1, n)).round(3), demand=round(float(r.uniform(.9, 1.15)), 3))

TRAIN = {"base42": dict(seed=42), **{f"tr{s}": random_world(s) for s in range(9001, 9011)}}
VALID = {"va8001": dict(seed=8001), "va8002": dict(seed=8002, cap=.8), "va8003": dict(seed=8003, cap=1.2),
         **{f"va{s}": random_world(s) for s in (8004, 8005, 8006)}}
TEST = {f"te{s}_{tag}": dict(seed=s, cap=c) for s in range(7001, 7006) for tag, c in (("base", 1.0), ("minus20", .8), ("plus20", 1.2))}
SETS = {"train": (TRAIN, 2024), "valid": (VALID, 2025), "test": (TEST, 2026)}

if __name__ == "__main__":
    worlds, year = SETS[sys.argv[1]]
    part, parts = (int(v) for v in sys.argv[2].split("/")) if len(sys.argv) > 2 else (0, 1)
    for i, (name, kw) in enumerate(worlds.items()):
        if i % parts == part:
            x = world(name, year, **kw)
            y = x[x.ts.dt.year == year]
            print(name, len(y), "high+critical", round(float(y.level.isin(F.LEVELS[2:]).mean()), 4), flush=True)
