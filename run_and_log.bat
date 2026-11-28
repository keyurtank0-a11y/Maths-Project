@echo off
setlocal
set PYTHONUTF8=1
set PY=C:\Users\sutha\Desktop\fraud-anomaly-detection\venv\Scripts\python.exe
set ROOT=C:\Users\sutha\Desktop\fraud-anomaly-detection
set LOG=%ROOT%\pipeline.log

echo [1/4] Import check... > "%LOG%"
"%PY%" -c "import pandas, numpy, scipy, sklearn, streamlit, plotly, nbformat; print('ALL_IMPORTS_OK')" >> "%LOG%" 2>&1
if %ERRORLEVEL% neq 0 (echo IMPORT_FAILED >> "%LOG%" & goto :end)

echo [2/4] Generating data... >> "%LOG%"
"%PY%" "%ROOT%\src\generate_data.py" >> "%LOG%" 2>&1
if %ERRORLEVEL% neq 0 (echo DATA_GEN_FAILED >> "%LOG%" & goto :end)

echo [3/4] DB setup... >> "%LOG%"
"%PY%" "%ROOT%\src\db_setup.py" >> "%LOG%" 2>&1
if %ERRORLEVEL% neq 0 (echo DB_SETUP_FAILED >> "%LOG%" & goto :end)

echo [4/4] Stats pipeline... >> "%LOG%"
"%PY%" "%ROOT%\src\run_all.py" >> "%LOG%" 2>&1
if %ERRORLEVEL% neq 0 (echo STATS_FAILED >> "%LOG%" & goto :end)

echo PIPELINE_COMPLETE >> "%LOG%"
:end
endlocal
