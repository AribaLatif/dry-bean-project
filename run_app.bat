@echo off
REM Double-click this file (Windows) to set up and start the Dry Bean app.
cd /d "%~dp0"
if not exist .venv (
    python -m venv .venv
)
call .venv\Scripts\activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
pause
