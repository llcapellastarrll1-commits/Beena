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
