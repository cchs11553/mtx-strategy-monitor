@echo off
chcp 65001 >nul
set PYTHONUTF8=1
cd /d %~dp0
title MTX Realtime
:loop
python live_realtime.py
echo 程式結束，30 秒後自動重新啟動（關閉此視窗即可停止）
timeout /t 30
goto loop
