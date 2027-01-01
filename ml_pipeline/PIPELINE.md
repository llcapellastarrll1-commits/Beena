# BEENA ML pipeline
- [x] 1 Data inspection: 13 tables, 0 missing, 0 duplicates, flow balance errors 0 (data_profile.json)
- [x] 2 EDA: high+critical 2.3%, next level changes 1.17%, about 90% of high+critical (2024-2025) in Ramadan
- [x] 3 Problem definition (approved)
- Gate A: approved 2026-12-30
- [x] 4 Cleaning: 526,080 rows, 0 removed; over-capacity kept
- [x] 5 Engineering: one row per zone and 30 min; flows, crowd, calendar, environment
- [x] 6 Split by target time: train 172,320 (2024), val 175,190 (2025), 2026 untouched
- [x] 7 Features: 32 crowd features; truncation leak test passed (02_prep.py)
- [x] 8 Preprocessing: none for trees; scaler inside the pipeline for logistic regression
- Gate B: approved 2026-12-30
- [x] 9 Baselines: persistence and logistic (runs/)
- [x] 10 Training: tree, forest, XGBoost, CatBoost; demand RF, XGBoost, LightGBM, SARIMAX
- [x] 11 Tuning on validation 2025 only (crowd: *_all.json; demand tuned on 1 h occupancy)
- [x] 12 Evaluation: XGBoost recommended for crowd (macro F1 0.947, recall 0.985, onset 0.803) and demand (1 h MAE 48)
- Gate C: approved 2026-12-30
- Frozen before test: crowd XGBoost depth=6 weighted; demand XGBoost, trained on 2024 only
- Note: guard library path was not provided; the one-time test lock is in 05_final.py
- [x] 13 Error analysis (validation): 63 missed high+critical, 112 false alarms; onset recall lowest at V-GN 0.64
- [x] 14 Final test on fresh seed 2027, run once
- [x] 15 Deployment: registry.json, engine.py, api.py, tests (3 passed)
- [x] 16 Monitoring and retraining plan (ENGINE.md)
- Gate D: wrap-up report delivered 2026-12-30

## Figures
- Figure 01_missingness.png: no missing values in the key columns.
- Figure 02_target_balance.png: LOW dominates, so accuracy would mislead.
- Figure 02_zone_hour.png: crowding concentrates late night; V-SA and V-MT lead, exits never crowd.
- Figure 02_temporal_coverage.png: strong seasonal peaks in 2024-2025.

## Contract (approved)
- Crowd: level of each zone at t+30 min, using only data known at t. Baseline: persistence.
  Metrics: recall of high+critical, macro F1, accuracy when the level changes.
- Demand: arrivals and occupancy at 30 min, 1 h, 3 h, 24 h. Metrics: MAE, WAPE.
- Split: train 2024, validation 2025, test 2026 regenerated with a new seed after models are frozen.
- Never features: scenario, is_peak, predictions_decisions columns, future events.
- Anomaly truth: events.csv windows (anomalies.csv is a detector output, not truth).
- Thresholds 0.4 / 0.65 / 0.85 are assumptions, not operational standards.
- Figure 04_split.png: train and validation have similar class shares.
- Figure 07_ratio_vs_next.png: current occupancy separates next levels strongly, so persistence is hard to beat.

Model rationale:
- traits: 4 ordered classes, 172,320 train rows, high class 0.47%, time series, 10 repeated zones
- baseline: persistence + logistic regression (class_weight=balanced)
- candidates: decision tree; random forest; XGBoost; CatBoost (crowd). RF, XGBoost, LightGBM regressors and hourly per-zone SARIMAX (demand)
- ruled out: random split (temporal); neural nets (not requested, trees suit tabular data); oversampling before split (leakage)
- metric: recall of high+critical and macro F1 primary, accuracy on level changes secondary
- Figure 12_confusion.png: XGBoost against persistence, per true class.
- Figure 12_pr_curve.png: precision against recall for high or critical.
- Figure 12_residuals.png: 1 h occupancy errors centre near zero.
- Step 14 final test: crowd macro F1 0.941, recall high+critical 0.984, onset recall 0.822; occupancy 1 h MAE 49.4; 80% interval coverage 0.79-0.80
- Figure 13_errors.png: onset recall by zone, calibration and SHAP importance; current ratio dominates.
- Override: Gate A - user approved completing the remaining engines 2026-12-30 - reason: asked to finish everything and see the site ready
- Override: Gate B - user approved completing the remaining engines 2026-12-30 - reason: same request

## الإصدار 2 من المحاكي (2026-12-31، بموافقة المستخدمة)
- التغيير: تنظيم دخول البوابات، تباطؤ أخف في الزحام، وسعة المسعى المفترضة 16,500 ← 24,000.
- أعيد تدريب logistic وtree وforest وxgboost ونماذج الطلب XGBoost. لم يُعد CatBoost وRF/LightGBM للطلب وSARIMAX.
- اختيار نموذج الازدحام على تحقق 2025 بنفس القاعدة: XGBoost depth=4 weighted.
- الاختبار النهائي (بذرة 2027) شُغل مرتين: الأولى فشل قبلها سكربت الفترات فاستخدمت نماذج وافدين قديمة. لم يتغير أي إعداد بين المرتين.
- نتائج الإصدار 1 محفوظة في سجل Git (commit: Phase 1). الإصداران على بيانات مختلفة فلا تُقارن أرقامهما مباشرة.
- 04_eval.py يقارن أيضاً CatBoost: أعيدي تدريبه (requirements-train.txt) قبل تشغيله.

## المرحلة 3 — الجزء 1: ثبات النماذج المجمدة (robustness.py، runs/robustness.json)
- 5 بذور جديدة (3001-3005) وبذرة ضغط 3006 (طلب 2026 ×1.25). لا تدريب ولا ضبط.
- الحشود: recall عالي/حرج 0.963 [0.949-0.976] مقابل 0.882 للاستمرارية؛ بداية الزحام 0.806 [0.787-0.853].
- أرقام بذرة 2027 (0.976 / 0.853) في أعلى المدى: يُذكر المتوسط والمدى.
- تحت الضغط: تغطية فترة 80% تنخفض إلى 0.72-0.74 (مدخل للجزء 2).
- البوابات V-GE وV-EW وV-ES: حالات عالية قليلة جداً والاسترجاع ضعيف (للجزء 3).
- أحداث لم تُر في التدريب (إغلاق بوابة، حدث مركب): الحالات قليلة والنتائج متذبذبة، لا حكم.

## المرحلة 3 — الجزء 2: المعايرة (بموافقة المستخدمة على المتابعة)
- اكتشاف: نطاق 80% القديم يغطي 35-44% فقط في أوقات الزحام (أعلى 10% توقعاً لكل منطقة)، مع أن المتوسط العام 80%.
- الحل: نطاق نسبي (intervals_rel.json، calibrate_intervals.py). اختير بتحقق متقاطع (أسابيع فردية/زوجية) على 2025.
- فحص على بذور جديدة 4001-4003 وضغط 4006 (interval_check.json): الزحام 0.68-0.85، وتحت الضغط 0.61-0.82. الفترات الأطول ما زالت دون 0.80.
- intervals.json القديم باقٍ لهامش التوزيع في ops.py (يُراجع في المرحلة 4).
- ثقة التصنيف: عُويرت بـisotonic على 2025 (confidence.json، بإذن المستخدمة). المستوى المتوقع لم يتغير. على بذور 4001-4003: عالي/حرج "0.80" يقابله 0.82 فعلياً (قبل: 0.815 مقابل 0.54). الحد الأعلى المعروض 0.99.

## المرحلة 3 — الجزء 3: نتائج كل منطقة (zone_report.py، runs/zone_report.json)
- المسعى والمطاف: recall 0.99+. البوابة الشمالية 0.89، الجنوبية 0.78. الشرقية والمخرجان 0.19-0.46 على 21-28 حالة فقط.
- المرحلة 3 منتهية. README محدث.

## المرحلة 4: الكاشف والتوزيع (بموافقة المستخدمة على المتابعة)
- كاشف جديد إحصائي دون تدريب (anomaly.py، anomaly_v2.json)، ضبط على 2025 فقط. اختبار مرة واحدة على 5001-5003 (anomaly_check.json):
  دقة 0.176 → 0.287، recall 0.373 → 0.607، أحداث ملتقطة 0.623 → 0.974.
- التوزيع: محرك واحد (intel.allocate) للموقع والوكيل، بتوقع النقطة. هامش الحد الأعلى على 2025 فرقه أقل من 1% فلم يُعتمد.
- ملفات النسخة القديمة (anomaly.joblib، ops.json) باقية للسجل.

## خطة 70 — البند 1: توحيد مستويات الازدحام
- الحدود في مكان واحد: features.LEVEL_BOUNDS (المحاكي والخادم). الواجهة تقرأ المستوى من /map/state ولا تحسبه.
- قبل: 60% من الحالات الحرجة تظهر أخف. بعد: تطابق 100% على 526,080 صفاً، و3 اختبارات جديدة (المجموع 15).
- البند 2 (الكثافة) ينتظر موافقة المستخدمة على جدول المساحات.

## خطة 70 — البند 2: واقعية الكثافة (بموافقة المستخدمة على جدول المساحات الافتراضية)
- السعة = المساحة الفعالة × الكثافة (simulator/generate.py: AREA وDENSITY). السعات نفسها، وflows.csv مطابق للسابق تماماً.
- الكثافة عند "حرج": المطاف وسيط 4.10، المسعى 2.90، البوابة الشمالية 2.56 شخص/م² (قبل: نحو 0.4).
- المساحات افتراضية. السرعة المسجلة ما زالت دالة خطية في الإشغال وليست من منحنى سرعة-كثافة موثق.

## خطة 70 — البند 3: تعميم النموذج v3 (وافقت المستخدمة على إعادة التدريب ضمن نص الخطة)
- نماذج v2 محفوظة: وسم git models-v2 وملفات runs/ القديمة.
- التدريب: سنة 2024 من عالم الأساس (42) و10 عوالم عشوائية (سعة ومدة بقاء وطلب).
- الضبط والمعايرة: سنة 2025 من عوالم تحقق منفصلة (8001-8006).
- الاختبار: سنة 2026، بذور 7001-7005، عند السعة الأصلية و+20% و-20%، مرة واحدة بعد تثبيت كل الإعدادات.
- النتيجة (runs/v3/test.json): الإنذار المبكر عند السعة الأصلية recall 0.846 وprecision 0.823 (المعادلة 0.773 و0.655)،
  وعند -20%: 0.803 و0.814 (0.698 و0.565)، وعند +20%: 0.858 و0.787 (0.841 و0.650). Macro F1 0.951-0.955.
- كاشف الحركة: flows.csv لم يتغير، فإعادة الضبط تعطي الإعدادات نفسها. لم يُعد اختباره.
- التوزيع بتوقع v3 على بذرة 7101: العجز 26,021 إلى 21,664.
- البنود 4 و5: README والموقع والملف التعريفي.

## خطة 70 — المرحلة ب (بموافقة المستخدمة)
- الأمان: security.py وusers.py. دخول وثلاثة أدوار، حدود طلبات ومدخلات، CSP ببصمات، إغلاق ‎/docs، ملفات البناء في tools/.
- الأداء: الخصائص تُحسب مرة لكل البيانات (تطابق حساب الماضي وحده باختبار)، واللقطات في SQLite. 20 وقتاً جديداً متزامناً: من نحو 10 ث إلى 1.27 ث كحد أقصى، والمخزنة 0.03 ث. الذاكرة 1.2 إلى 0.8 جيجابايت.
- استلام التنبيهات مسجل بالاسم والوقت. الاختبارات 30، منها 4 في متصفح حقيقي. pyarrow حُذف.

## إضافات 1 يناير 2027 (بطلب المستخدمة): الوكيل دون مفتاح، ونقاط ضعف النماذج
- rules.py: إجابات بالقواعد من الأدوات نفسها. tests/test_rules.py: 35 سؤالاً صحيحاً و11 مرفوضاً. الأسئلة كتبها المطور، فلا تقيس فهم مستخدمين حقيقيين.
- الكاشف v3: 74% من إنذارات v2 الكاذبة كانت خارج أي حدث، وأغلبها عند تغير التقويم (رمضان والعيد).
  محاولة أولى بحدود ثابتة: 0.90 نظيفة و0.16 مع ضجيج (بذور 5101-5103، استُهلكت). بعد حدود تتسع مع الضجيج وضبط على 2025:
  اختبار مرة واحدة على 5201-5205: دقة 0.899 نظيفة، 0.773 عند ±15%، 0.456 عند ±25%. أحداث ملتقطة 0.92-0.94. أنواع لم تُر في الضبط (بوابة، مركب): كلها التُقطت.
- نطاق 80% (intervals_v2.json): شرائح نسبة إلى المعتاد في كل منطقة. وقت الزحام من 0.65-0.77 إلى 0.75-0.81 بالعرض نفسه.
- السرعة المعروضة من معادلة Weidmann 1993. flows.csv لم يتغير، والنماذج لا تستخدم السرعة.
