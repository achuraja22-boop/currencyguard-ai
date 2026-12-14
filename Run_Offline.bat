@echo off
title CurrencyGuard AI - 100% Offline Banknote Detection Suite
color 0b

echo =====================================================================
echo           CurrencyGuard AI - Offline Currency Detection Suite
echo =====================================================================
echo   Status: 100%% Local / Zero Internet Connection Required
echo   Models: 5 ML Ensembles (RF, SVM, XGB, MLP, LR) + MobileNetV3
echo   Data:   7,436 Indian Banknotes (₹10 - ₹2000 All Denominations)
echo   RAG:    Hybrid TF-IDF + N-Gram Statutory Grounded Intelligence
echo =====================================================================
echo.

:: Check Python installation
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python is not installed or not in system PATH!
    echo Please install Python 3.8+ and add it to PATH.
    pause
    exit /b 1
)

echo Select Mode to Launch:
echo   [1] Cyber Forensic Web Dashboard (Flask - http://127.0.0.1:5000) [DEFAULT]
echo   [2] Multi-Agent Forensic Agent (Streamlit - http://localhost:8501)
echo   [3] Launch Both Systems Concurrently
echo.

choice /C 123 /D 1 /T 5 /M "Choose an option (Auto-selecting 1 in 5s)"
if errorlevel 3 goto BOTH
if errorlevel 2 goto STREAMLIT
if errorlevel 1 goto FLASK

:FLASK
echo.
echo [1/2] Opening http://127.0.0.1:5000 in your browser...
start "" http://127.0.0.1:5000
echo [2/2] Running Flask Server on http://127.0.0.1:5000 (Ctrl+C to stop)...
echo.
python flask_app.py
goto END

:STREAMLIT
echo.
echo [1/2] Opening http://localhost:8501 in your browser...
start "" http://localhost:8501
echo [2/2] Running Streamlit Forensic Agent on http://localhost:8501 (Ctrl+C to stop)...
echo.
streamlit run app.py
goto END

:BOTH
echo.
echo Launching Both Forensic Systems...
start "" http://127.0.0.1:5000
start "" http://localhost:8501
start "CurrencyGuard - Streamlit Agent" cmd /c "streamlit run app.py"
echo Running Flask Web Dashboard on http://127.0.0.1:5000...
python flask_app.py
goto END

:END
pause
