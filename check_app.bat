@echo off
setlocal
set PYTHONUTF8=1
set PY=C:\Users\sutha\Desktop\fraud-anomaly-detection\venv\Scripts\python.exe
set ROOT=C:\Users\sutha\Desktop\fraud-anomaly-detection
set LOG=%ROOT%\app_check.log

echo Checking app.py syntax... > "%LOG%"
"%PY%" -m py_compile "%ROOT%\app.py" >> "%LOG%" 2>&1
if %ERRORLEVEL% neq 0 (echo APP_SYNTAX_FAILED >> "%LOG%" & goto :end)
echo app.py syntax OK >> "%LOG%"

echo Checking src modules... >> "%LOG%"
"%PY%" -c "import sys; sys.path.insert(0,'%ROOT%\src'); from stats_models import zscore_detector; from dsa_streaming import StreamingFraudMonitor; print('MODULES_OK')" >> "%LOG%" 2>&1
if %ERRORLEVEL% neq 0 (echo MODULES_FAILED >> "%LOG%" & goto :end)

echo Checking data files... >> "%LOG%"
"%PY%" -c "import os; files=['data/clean_transactions.csv','data/fraud_detection.db']; root='%ROOT%'; [print(f+'  OK') for f in files if os.path.exists(os.path.join(root,f))]; missing=[f for f in files if not os.path.exists(os.path.join(root,f))]; print('MISSING:',missing) if missing else print('ALL_DATA_OK')" >> "%LOG%" 2>&1

echo ALL_CHECKS_COMPLETE >> "%LOG%"
:end
endlocal
