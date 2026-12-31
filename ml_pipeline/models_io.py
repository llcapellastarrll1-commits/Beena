"""حفظ وتحميل النماذج. نماذج XGBoost تُحفظ أيضاً بصيغة UBJ المحمولة بين الأنظمة،
لأن pickle/joblib لقطة ذاكرة قد لا تُقرأ على نظام آخر."""
from pathlib import Path
import joblib

def save(model, path):
    joblib.dump(model, path, compress=3)
    if hasattr(model, "get_booster"):
        model.save_model(Path(path).with_suffix(".ubj"))

def load(path):
    portable = Path(path).with_suffix(".ubj")
    if not portable.exists():
        return joblib.load(path)
    import xgboost
    cls = xgboost.XGBClassifier if portable.stem == "xgboost" else xgboost.XGBRegressor
    model = cls()
    model.load_model(portable)
    return model


SCALE = 100  # ثابت المقياس في النطاق النسبي (runs/intervals_rel.json)

def bounds(pred, q):
    """حدّا نطاق 80% من التوقع وكميتي الخطأ النسبي."""
    return pred + q[0] * (pred + SCALE), pred + q[1] * (pred + SCALE)


def confidence(level, raw):
    """الثقة المعايرة للمستوى المتوقع (runs/confidence.json). لا تتجاوز 99%."""
    import json
    import numpy as np
    maps = json.loads((Path(__file__).parent / "runs/confidence.json").read_text())
    m = maps["high_critical" if level >= 2 else "low_medium"]
    return float(min(np.interp(raw, m["x"], m["y"]), 0.99))
