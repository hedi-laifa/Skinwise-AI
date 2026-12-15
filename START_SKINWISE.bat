@echo off
REM ==========================================================================
REM SkinWise AI - the only file to run. Double-click it.
REM Starts the app, the API, Grafana, Prometheus, MLflow and Prefect in Docker,
REM opens their pages, then shows a menu for the demo and to stop everything.
REM ==========================================================================
cd /d "%~dp0"
title SkinWise AI
set "SKINWISE=docker compose --profile mlops"
set "MODEL_URL=https://github.com/hedi-laifa/Skinwise-AI/releases/download/model/best_model.onnx"

docker info >nul 2>&1
if not errorlevel 1 goto docker_ready
echo Starting Docker Desktop...
if exist "%LOCALAPPDATA%\Programs\DockerDesktop\Docker Desktop.exe" start "" "%LOCALAPPDATA%\Programs\DockerDesktop\Docker Desktop.exe"
if exist "C:\Program Files\Docker\Docker\Docker Desktop.exe" start "" "C:\Program Files\Docker\Docker\Docker Desktop.exe"
set /a tries=0
:wait_docker
set /a tries+=1
if %tries% GTR 60 goto no_docker
timeout /t 5 /nobreak >nul
docker info >nul 2>&1
if errorlevel 1 goto wait_docker
:docker_ready

if exist "backend\app\best_model.onnx" goto model_ready
echo Downloading the model...
curl -fL "%MODEL_URL%" -o "backend\app\best_model.onnx"
if errorlevel 1 goto failed
:model_ready

echo.
echo Starting everything (the first time takes several minutes)...
%SKINWISE% up -d --build --wait --remove-orphans
if errorlevel 1 goto failed

echo.
echo Opening the pages...
timeout /t 10 /nobreak >nul
call :open_pages

:menu
echo.
echo ==========================================================
echo   SkinWise AI is running
echo ----------------------------------------------------------
echo   App          http://localhost:5173
echo   API docs     http://localhost:8000/docs
echo   Grafana      http://localhost:3000/d/skinwise
echo   Alerts       http://localhost:9090/alerts
echo   MLflow       http://localhost:5000
echo   Prefect      http://localhost:4200/deployments
echo ----------------------------------------------------------
echo   1  Open the pages again
echo   2  Demo: send 200 normal photos  (all green)
echo   3  Demo: send 200 blurred photos (triggers the alerts), then back to normal
echo   4  STOP everything
echo ==========================================================
choice /c 1234 /n /m "Your choice (1-4): "
if errorlevel 4 goto stop
if errorlevel 3 goto blurred
if errorlevel 2 goto normal
call :open_pages
goto menu

:normal
call :send normal
goto menu

:blurred
call :send blurred
echo.
echo The alerts turn red in Grafana and Prometheus within 30 seconds.
echo When you have shown them, press a key to send normal photos again.
pause >nul
call :send normal
goto menu

:send
%SKINWISE% exec prefect-flows python -m src.monitoring.demo_traffic %1 --url http://backend:8000
exit /b 0

:stop
echo Stopping everything...
%SKINWISE% down
echo Stopped.
pause
exit /b 0

:open_pages
start "" http://localhost:5173
start "" http://localhost:8000/docs
start "" http://localhost:3000/d/skinwise
start "" http://localhost:9090/alerts
start "" http://localhost:5000
start "" http://localhost:4200/deployments
exit /b 0

:no_docker
echo Docker Desktop did not start. Install or open it, then run this file again.
pause
exit /b 1

:failed
echo.
echo Something failed, see the messages above.
pause
exit /b 1
