"""المرحلة 3 (الجزء 2): معايرة ثقة المستوى المعروض من تحقق 2025. المستوى نفسه لا يتغير.
خريطة isotonic لمجموعتين (منخفض/متوسط، عالي/حرج). التشغيل: python ml_pipeline/calibrate_confidence.py"""
import json, sys
sys.path.insert(0, "ml_pipeline")
import numpy as np
from sklearn.isotonic import IsotonicRegression
import models_io
import train as T
import features as F

_, va = T.data()
proba = models_io.load("ml_pipeline/runs/xgboost.joblib").predict_proba(T.F_X(va))
pred, conf = proba.argmax(1), proba.max(1)
ok = (pred == va.y_level.map(F.LEVELS.index).to_numpy()).astype(float)
out = {}
for name, m in (("low_medium", pred < 2), ("high_critical", pred >= 2)):
    iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(conf[m], ok[m])
    out[name] = {"x": iso.X_thresholds_.tolist(), "y": iso.y_thresholds_.tolist()}
json.dump(out, open("ml_pipeline/runs/confidence.json", "w"))
print("confidence saved")
