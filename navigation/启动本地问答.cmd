@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo 启动 CO2RR 本地文献问答，请用 Edge 打开 http://127.0.0.1:7865
echo 按 Ctrl+C 停止服务。
"..\.venv\Scripts\python.exe" -X utf8 webapp.py --port 7865 --open
pause
