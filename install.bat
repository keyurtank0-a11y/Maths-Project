@echo off
echo Installing packages...
"C:\Users\sutha\Desktop\fraud-anomaly-detection\venv\Scripts\python.exe" -m pip install pandas numpy scipy matplotlib seaborn scikit-learn streamlit plotly nbformat > "C:\Users\sutha\Desktop\fraud-anomaly-detection\pip_install2.log" 2>&1
echo Exit code: %ERRORLEVEL%
echo Done.
