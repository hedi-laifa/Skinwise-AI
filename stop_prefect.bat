@echo off
cd /d "%~dp0"
docker compose -f docker-compose.prefect.yml down
pause
