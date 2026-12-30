"""الخطوات 9-11 للحشود: أساس ثم نماذج وضبط. التشغيل: python ml_pipeline/train.py logistic"""
import json, sys, time
from pathlib import Path
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

sys.path.insert(0, "ml_pipeline")
import features as F
import models_io

def data():
    raw, links = F.load()
    return F.split(F.targets(F.features(F.clean(raw)[0], links)))

def score(part, pred):
    y = part.y_level.map(F.LEVELS.index).to_numpy()
    now = part.level.map(F.LEVELS.index).to_numpy()
    hi, change, onset = y >= 2, y != now, (y >= 2) & (now < 2)
    return {"macro_f1": round(float(f1_score(y, pred, average="macro")), 4),
            "recall_high_crit": round(float((pred[hi] >= 2).mean()), 4),
            "precision_high_crit": round(float((y[pred >= 2] >= 2).mean()), 4),
            "onset_recall": round(float((pred[onset] >= 2).mean()), 4),
            "change_acc": round(float((pred[change] == y[change]).mean()), 4)}

def configs(name):
    if name == "logistic":
        return {f"C={c} w={w}": (lambda c=c, w=w: make_pipeline(StandardScaler(),
                LogisticRegression(C=c, class_weight=w, max_iter=200))) for c, w in [(1, "balanced"), (1, None)]}
    if name == "tree":
        return {f"depth={d} w={w}": (lambda d=d, w=w: DecisionTreeClassifier(max_depth=d, min_samples_leaf=20,
                class_weight=w, random_state=0)) for d in (6, 10, 14) for w in (None, "balanced")}
    if name == "forest":
        return {f"leaf={l} w={w}": (lambda l=l, w=w: RandomForestClassifier(n_estimators=80, min_samples_leaf=l,
                class_weight=w, n_jobs=-1, random_state=0)) for l, w in [(2, None), (20, "balanced_subsample")]}
    if name == "xgboost":
        from xgboost import XGBClassifier
        return {f"depth={d} weighted={w}": (lambda d=d: XGBClassifier(n_estimators=200, max_depth=d,
                learning_rate=.08, n_jobs=-1, random_state=0), w) for d in (4, 6) for w in (False, True)}
    from catboost import CatBoostClassifier
    return {f"depth=6 w={w}": (lambda w=w: CatBoostClassifier(iterations=300, depth=6, learning_rate=.1,
            auto_class_weights=w, verbose=0, random_seed=0, allow_writing_files=False)) for w in (None, "SqrtBalanced")}

def main(name):
    tr, va = data()
    y = tr.y_level.map(F.LEVELS.index).to_numpy()
    out = Path("ml_pipeline/runs"); out.mkdir(exist_ok=True)
    if name == "logistic":
        base = va.level.map(F.LEVELS.index).to_numpy()
        (out / "persistence.json").write_text(json.dumps({"model": "persistence", "config": "-", **score(va, base)}))
    runs = []
    for label, make in configs(name).items():
        weighted = False
        if isinstance(make, tuple):
            make, weighted = make
        start = time.time()
        m = make().fit(F_X(tr), y, **({"sample_weight": compute_sample_weight("balanced", y)} if weighted else {}))
        pred = np.asarray(m.predict(F_X(va))).ravel().astype(int)
        run = {"model": name, "config": label, **score(va, pred), "seconds": round(time.time() - start)}
        runs.append((run, m, pred))
        print(run, flush=True)
    # الاختيار على التحقق فقط: متوسط Macro F1 واسترجاع العالي والحرج
    run, model, pred = max(runs, key=lambda r: r[0]["macro_f1"] + r[0]["recall_high_crit"])
    (out / f"{name}.json").write_text(json.dumps(run))
    (out / f"{name}_all.json").write_text(json.dumps([r[0] for r in runs]))
    models_io.save(model, out / f"{name}.joblib")
    np.save(out / f"{name}_val.npy", pred)

def F_X(part):
    return part[F.CROWD].to_numpy(dtype=float)

if __name__ == "__main__":
    main(sys.argv[1])
