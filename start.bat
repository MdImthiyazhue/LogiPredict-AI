@echo off
rem Installs what is missing, then starts the backend and the frontend.
setlocal
cd /d "%~dp0"

if not exist .venv\Scripts\python.exe (
    echo Creating the Python environment. This takes a few minutes the first time.
    py -3.11 -m venv .venv || goto :failed
)
.venv\Scripts\python -c "import langgraph, fastembed, uvicorn" 2>nul
if errorlevel 1 (
    .venv\Scripts\python -m pip install -r backend\requirements.txt || goto :failed
)
if not exist frontend\node_modules\react-markdown (
    call npm --prefix frontend install || goto :failed
)

start "LogiPredict backend" cmd /k .venv\Scripts\python -m uvicorn backend.app.main:app --port 8000
start "LogiPredict frontend" cmd /k npm --prefix frontend run dev -- --open
echo.
echo LogiPredict AI is starting at http://127.0.0.1:5173
echo Close the backend and frontend windows to stop it.
exit /b 0

:failed
echo.
echo Setup failed. Python 3.11 and Node.js 20.19 or newer are required.
pause
exit /b 1
