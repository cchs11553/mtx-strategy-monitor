@echo off
chcp 65001 >nul
setlocal
rem ============================================================
rem  小台 10 策略盤中即時程式：一鍵安裝（在新電腦上雙擊執行）
rem  1. 檢查 / 安裝 Python 與 Git
rem  2. 下載專案到 %USERPROFILE%\mtx-strategy-monitor
rem  3. 安裝套件、設定 git 作者（不使用個人信箱）
rem  4. 測試 GitHub 推送權限（第一次會跳出 GitHub 登入視窗）
rem  5. 建立「登入 Windows 自動執行」捷徑並立即啟動
rem ============================================================
set REPO=https://github.com/cchs11553/mtx-strategy-monitor
set DEST=%USERPROFILE%\mtx-strategy-monitor

where python >nul 2>nul || (
  echo [1/5] 安裝 Python 3.12...
  winget install --id Python.Python.3.12 -e --silent --accept-package-agreements --accept-source-agreements
  echo 安裝完成後請關閉此視窗、重新雙擊本檔案，讓新的 PATH 生效。
  pause & exit /b
)
where git >nul 2>nul || (
  echo [1/5] 安裝 Git...
  winget install --id Git.Git -e --silent --accept-package-agreements --accept-source-agreements
  echo 安裝完成後請關閉此視窗、重新雙擊本檔案，讓新的 PATH 生效。
  pause & exit /b
)
echo [1/5] Python 與 Git 已安裝

if exist "%DEST%\.git" (
  echo [2/5] 專案已存在，更新到最新版
  git -C "%DEST%" pull --rebase
) else (
  echo [2/5] 下載專案到 %DEST%
  git clone %REPO% "%DEST%" || (echo 下載失敗 & pause & exit /b 1)
)
cd /d "%DEST%"

echo [3/5] 安裝 Python 套件
python -m pip install -q -r requirements.txt || (echo 套件安裝失敗 & pause & exit /b 1)
git config user.name "cchs11553"
git config user.email "cchs11553@users.noreply.github.com"

echo [4/5] 測試 GitHub 推送權限（若跳出登入視窗，請登入 cchs11553 帳號）
git push --dry-run || (echo 推送權限測試失敗：請確認已登入有權限的 GitHub 帳號 & pause & exit /b 1)

echo [5/5] 建立開機自動執行捷徑並啟動
powershell -NoProfile -Command "$s=(New-Object -ComObject WScript.Shell).CreateShortcut([Environment]::GetFolderPath('Startup')+'\MTX Realtime.lnk'); $s.TargetPath='%DEST%\start_realtime.bat'; $s.WorkingDirectory='%DEST%'; $s.WindowStyle=7; $s.Save()"
start "MTX Realtime" /min "%DEST%\start_realtime.bat"

echo.
echo 完成！縮小的「MTX Realtime」視窗就是即時程式，關掉它即停止。
echo 請把這台電腦的睡眠設定改成「永不」，否則盤中會中斷。
echo 取消開機自動執行：Win+R 輸入 shell:startup，刪除 MTX Realtime.lnk。
pause
