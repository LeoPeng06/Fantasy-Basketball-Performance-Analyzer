@echo off
echo Starting Fantasy Basketball Update
cd /d %~dp0
python src/data/daily_update.py
echo Update completed
pause 