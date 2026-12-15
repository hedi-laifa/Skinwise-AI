@echo off
REM SkinWise AI - start the app, the monitoring and Prefect in Docker, then open the pages
cd /d "%~dp0"
docker info >nul 2>&1
if errorlevel 1 (
  echo Docker is not running. Start Docker Desktop, then run this file again.
  pause
  exit /b 1
)
docker compose -f docker-compose.yml -f docker-compose.monitoring.yml up -d --build --wait
if errorlevel 1 goto failed
docker compose -f docker-compose.prefect.yml up -d --build
if errorlevel 1 goto failed
timeout /t 20 /nobreak >nul
start "" http://localhost:5173
start "" http://localhost:8000/docs
start "" http://localhost:3000
start "" http://localhost:9090/alerts
start "" http://localhost:4200/deployments
echo Everything is running. Stop it with stop_mlops.bat
pause
exit /b 0

:failed
echo Docker compose failed, see the messages above.
pause
exit /b 1
