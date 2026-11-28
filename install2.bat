@echo off
echo Installing remaining packages...
"C:\Users\sutha\Desktop\fraud-anomaly-detection\venv\Scripts\python.exe" -m pip install --no-warn-script-location matplotlib seaborn streamlit nbformat > "C:\Users\sutha\Desktop\fraud-anomaly-detection\pip_install3.log" 2>&1
echo Exit: %ERRORLEVEL% >> "C:\Users\sutha\Desktop\fraud-anomaly-detection\pip_install3.log"
echo Done.
