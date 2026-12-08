@echo off
echo Starting Fantasy Basketball Update
cd /d %~dp0
python legacy_sql_pipeline/daily_update.py
echo Update completed
pause 