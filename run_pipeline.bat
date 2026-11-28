@echo off
set PY=C:\Users\sutha\Desktop\fraud-anomaly-detection\venv\Scripts\python.exe
set ROOT=C:\Users\sutha\Desktop\fraud-anomaly-detection

echo [1/4] Verifying imports...
"%PY%" -c "import pandas, numpy, scipy, sklearn, streamlit, plotly, nbformat; print('ALL_IMPORTS_OK')"
if %ERRORLEVEL% neq 0 goto :error

echo [2/4] Generating data...
"%PY%" "%ROOT%\src\generate_data.py"
if %ERRORLEVEL% neq 0 goto :error

echo [3/4] Setting up DB...
"%PY%" "%ROOT%\src\db_setup.py"
if %ERRORLEVEL% neq 0 goto :error

echo [4/4] Running stats pipeline...
"%PY%" "%ROOT%\src\run_all.py"
if %ERRORLEVEL% neq 0 goto :error

echo.
echo PIPELINE_COMPLETE
goto :end

:error
echo PIPELINE_FAILED with exit %ERRORLEVEL%
:end
