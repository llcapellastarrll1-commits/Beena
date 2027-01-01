# BEENA AI ENGINE (بيانات محاكاة)
```mermaid
flowchart LR
 data[data/*.csv حتى وقت الطلب] --> feat[features.py]
 feat --> crowd[محرك الحشود XGBoost]
 feat --> demand[محرك الطلب XGBoost]
 reg[registry.json] --> crowd & demand
 crowd --> api[api.py]
 demand --> api
```
الشذوذ والتوزيع في ops.py، ونتائجهما في runs/ops.json. صفحة العرض: python ml_pipeline/site.py <web>
نتائج الإصدار الأول (الأحدث في README): الشذوذ ضعيف (دقة 16%، استرجاع 35% على 2026). التوزيع خفض العجز 18% دون حساب زمن التنقل.

## التشغيل
    pip install scipy pandas scikit-learn xgboost joblib fastapi uvicorn httpx
    uvicorn api:app --app-dir ml_pipeline
    http://127.0.0.1:8000/predict/crowd_30m?at=2025-03-15T22:00
    python -m unittest tests/test_engine.py

## المراقبة وإعادة التدريب (الخطوة 16، حدود مقترحة)
- مراقبة توزيع ratio وتوزيع المستويات المتوقعة أسبوعياً مقارنة بـ2024.
- إعادة التدريب إذا نزل استرجاع العالي والحرج عن 0.95، أو التقاط بداية الزحمة عن 0.70، أو زاد MAE الساعة 25% عن 49.
- إعادة التدريب تبدأ من فحص البيانات بنفس الخطوات، وتُضاف إصداراً جديداً في السجل.

## الحدود
الاختبار على نفس المولد ببذرة مختلفة، ولا يمثل الواقع. احتمالات الحشود المتوسطة أعلى من الحقيقة (0.6 تقابل 0.4 تقريباً).
