@echo off
setlocal
rem MTX realtime runner - one-click setup for Windows (double-click to run)
rem 1) check Python/Git  2) clone repo  3) pip install  4) test GitHub push  5) autostart + start
set REPO=https://github.com/cchs11553/mtx-strategy-monitor
set DEST=%USERPROFILE%\mtx-strategy-monitor

where python >nul 2>nul
if errorlevel 1 goto :need_python
where git >nul 2>nul
if errorlevel 1 goto :need_git
echo [1/5] Python and Git found

if exist "%DEST%\.git" goto :update
echo [2/5] Cloning into %DEST%
git clone %REPO% "%DEST%"
if errorlevel 1 goto :fail
goto :deps
:update
echo [2/5] Repo exists, pulling latest
git -C "%DEST%" pull --rebase

:deps
cd /d "%DEST%"
echo [3/5] Installing Python packages
python -m pip install -q -r requirements.txt
if errorlevel 1 goto :fail
git config user.name "cchs11553"
git config user.email "cchs11553@users.noreply.github.com"

echo [4/5] Testing GitHub push (a GitHub sign-in window may open)
git push --dry-run
if errorlevel 1 goto :pushfail

echo [5/5] Creating autostart shortcut and starting
powershell -NoProfile -Command "$s=(New-Object -ComObject WScript.Shell).CreateShortcut([Environment]::GetFolderPath('Startup')+'\MTX Realtime.lnk'); $s.TargetPath='%DEST%\start_realtime.bat'; $s.WorkingDirectory='%DEST%'; $s.WindowStyle=7; $s.Save()"
start "MTX Realtime" /min "%DEST%\start_realtime.bat"
echo.
echo Done. The minimized "MTX Realtime" window is the realtime runner; close it to stop.
echo Set this PC's sleep to Never. To disable autostart: Win+R, shell:startup, delete "MTX Realtime.lnk".
pause
exit /b 0

:need_python
echo Installing Python 3.12 ... re-run this file afterwards.
winget install --id Python.Python.3.12 -e --silent --accept-package-agreements --accept-source-agreements
pause
exit /b 1
:need_git
echo Installing Git ... re-run this file afterwards.
winget install --id Git.Git -e --silent --accept-package-agreements --accept-source-agreements
pause
exit /b 1
:pushfail
echo GitHub push test failed: sign in with an account that can push to cchs11553/mtx-strategy-monitor, then re-run.
pause
exit /b 1
:fail
echo Setup failed, see messages above.
pause
exit /b 1
