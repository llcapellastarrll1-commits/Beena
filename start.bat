@echo off
cd /d "%~dp0"
python3.13 -m pip install -r requirements.txt
python3.13 make_data.py
start "" cmd /c "timeout /t 8 >nul & start http://127.0.0.1:8000/index.html"
python3.13 -m uvicorn api:app --app-dir ml_pipeline
pause
