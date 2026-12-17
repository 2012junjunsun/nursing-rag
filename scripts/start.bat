@echo off
setlocal
cd /d "%~dp0.."

if not exist ".venv\Scripts\python.exe" (
  echo [ERROR] Virtual environment not found: .venv\Scripts\python.exe
  echo Create it first: python -m venv .venv
  echo Then install:    .venv\Scripts\pip.exe install -r requirements.txt
  pause
  exit /b 1
)

echo.
echo [Nursing RAG] Starting local service.
echo Default = STUB mode (no cloud API call, zero cost).
echo For real model: run "start.bat --real" after setting DEEPSEEK_API_KEY and AUTH_SECRET in config/.env.
echo Open http://127.0.0.1:8000/ after startup. Press Ctrl+C to stop.
echo.

if /i "%~1"=="--real" (
  .venv\Scripts\python.exe -m src.api.server
) else (
  .venv\Scripts\python.exe -m src.api.server --stub
)

echo.
echo [Nursing RAG] Service stopped.
pause
