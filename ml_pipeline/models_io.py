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
