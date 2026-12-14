@echo off
REM SkinWise AI - start the Prefect orchestration stack in Docker and open the UI
cd /d "%~dp0"
docker info >nul 2>&1
if errorlevel 1 (
  echo Starting Docker Desktop...
  if exist "%LOCALAPPDATA%\Programs\DockerDesktop\Docker Desktop.exe" (start "" "%LOCALAPPDATA%\Programs\DockerDesktop\Docker Desktop.exe") else (start "" "C:\Program Files\Docker\Docker\Docker Desktop.exe")
  :waitdocker
  timeout /t 5 /nobreak >nul
  docker info >nul 2>&1
  if errorlevel 1 goto waitdocker
)
echo Building and starting Prefect (the first build takes several minutes)...
docker compose -f docker-compose.prefect.yml up -d --build
if errorlevel 1 (
  echo.
  echo Docker compose failed, see the messages above.
  pause
  exit /b 1
)
echo Waiting for the Prefect UI...
timeout /t 20 /nobreak >nul
start "" http://127.0.0.1:4200/deployments
docker compose -f docker-compose.prefect.yml ps
echo.
echo Prefect is running. Stop it with stop_prefect.bat
pause
