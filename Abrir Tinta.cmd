@echo off
cd /d "%~dp0"
start "" http://127.0.0.1:8765
py -m http.server 8765 --bind 127.0.0.1 --directory web
pause
