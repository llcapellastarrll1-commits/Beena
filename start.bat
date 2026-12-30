@echo off
cd /d "%~dp0"
python3.13 -m pip install xgboost scikit-learn pandas numpy scipy joblib pyarrow fastapi uvicorn
start "" cmd /c "timeout /t 8 >nul & start http://127.0.0.1:8000/index.html"
python3.13 -m uvicorn api:app --app-dir ml_pipeline
pause
