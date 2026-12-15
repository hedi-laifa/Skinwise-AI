@echo off
cd /d "%~dp0"
docker compose -f docker-compose.prefect.yml down
docker compose -f docker-compose.yml -f docker-compose.monitoring.yml down
pause
