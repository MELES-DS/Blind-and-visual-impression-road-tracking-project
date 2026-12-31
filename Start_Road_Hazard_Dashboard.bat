@echo off
setlocal
set "APP_DIR=%~dp0"

rem ---- Which app file to run -------------------------------------------------
rem Drag a .py file onto this launcher to run it. Otherwise the fixed file is used.
set "APP_FILE=%~1"
if not defined APP_FILE set "APP_FILE=%APP_DIR%road_hazard_assistant_fixed.py"
rem Also accept the misspelled name "assistance" if that is how the file was saved.
if not exist "%APP_FILE%" if exist "%APP_DIR%road_hazard_assistance_fixed.py" set "APP_FILE=%APP_DIR%road_hazard_assistance_fixed.py"

set "PYTHON_EXE=C:\Users\TechNest Computer#\AppData\Local\Programs\Python\Python313\python.exe"
set "LOG_FILE=%TEMP%\road_hazard_dashboard_startup.log"
set "CHECK_LOG=%TEMP%\road_hazard_dashboard_check.log"
set "LOCK=%TEMP%\road_hazard_launcher.lock"
set "LAST=%TEMP%\road_hazard_last_ok.txt"
set "PORT=8501"

rem ---- Optional extras (remove "rem " to enable) ------------------------------
rem Faster detection on Intel CPUs. Needs once: python -m pip install openvino
rem set "ROAD_HAZARD_OPENVINO=1"
rem Also mask objects outside the 17 trained classes (needs internet the first time,
rem and roughly doubles detection time).
rem set "ROAD_HAZARD_GENERAL_MODEL=yolov8n-seg.pt"

rem The detector endpoint stays on this computer only.
set "ROAD_HAZARD_API_HOST=127.0.0.1"
set "PYTHONUTF8=1"

if not exist "%APP_FILE%" (
    echo.
    echo The fixed dashboard file was NOT found:
    echo   "%APP_FILE%"
    echo Copy road_hazard_assistant_fixed.py into the same folder as this launcher.
    echo ^(The old road_hazard_dashboard.py is not started on purpose: it does not have the fixes.^)
    pause
    exit /b 1
)
if not exist "%PYTHON_EXE%" set "PYTHON_EXE=python"

rem A file saved with "Save page as" from a browser is a web page, not Python code.
findstr /c:"saved from url" /c:"<!DOCTYPE html" /c:"<html" "%APP_FILE%" >nul 2>&1
if not errorlevel 1 (
    echo.
    echo This file is a saved WEB PAGE, not the Python program:
    echo   "%APP_FILE%"
    echo Do not use "Save page as". Click the file card's download button instead,
    echo or open the file, select all the code, and paste it into a new .py file.
    pause
    exit /b 1
)

echo Starting dashboard file: "%APP_FILE%"
echo Using Python: "%PYTHON_EXE%"

rem ---- Only one launcher at a time (several launchers can be clicked together) ----
set /a WAITED=0
:acquire
mkdir "%LOCK%" >nul 2>&1
if not errorlevel 1 goto have_lock
rem The lock is leftover (stale) when no other launcher window is running any more,
rem or when it is older than 4 minutes. Stale locks are removed at once.
powershell -NoProfile -Command "$n=@(Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'cmd.exe' -and $_.CommandLine -match 'start_road_hazard' }).Count; if($n -le 1 -or ((Get-Item '%LOCK%').LastWriteTime -lt (Get-Date).AddMinutes(-4))){ Remove-Item '%LOCK%' -Recurse -Force }" >nul 2>&1
if not exist "%LOCK%" goto acquire
set /a WAITED+=1
if %WAITED% GTR 100 (
    rmdir "%LOCK%" >nul 2>&1
    goto acquire
)
if %WAITED%==1 echo Another launcher window is starting the dashboard. Waiting for it...
timeout /t 2 /nobreak >nul
goto acquire

:have_lock
call :run
set "RESULT=%ERRORLEVEL%"
rmdir "%LOCK%" >nul 2>&1
endlocal & exit /b %RESULT%

:run
rem ---- If a launcher JUST started a healthy dashboard (under 90 seconds ago), reuse it ----
set "REUSE="
for /f "usebackq delims=" %%p in (`powershell -NoProfile -Command "try{ $f='%LAST%'; if((Test-Path $f) -and ((Get-Item $f).LastWriteTime -gt (Get-Date).AddSeconds(-90))){ $n=(Get-Content $f -TotalCount 1).Trim(); $r=Invoke-WebRequest -UseBasicParsing -Uri ('http://127.0.0.1:'+$n+'/_stcore/health') -TimeoutSec 2; if($r.StatusCode -eq 200){$n} } }catch{}"`) do set "REUSE=%%p"
if defined REUSE (
    echo A dashboard was just started by another launcher. Opening it: http://localhost:%REUSE%
    start "" "http://localhost:%REUSE%"
    exit /b 0
)

rem ---- Close every older dashboard: by program AND by the port it holds ----------
echo Closing older dashboards, if any...
set /a TRIES=0
:clean
powershell -NoProfile -Command "$ErrorActionPreference='SilentlyContinue'; Get-NetTCPConnection -State Listen | Where-Object { $_.LocalPort -ge 8501 -and $_.LocalPort -le 8520 } | ForEach-Object { $p=Get-CimInstance Win32_Process -Filter ('ProcessId='+$_.OwningProcess); if($p -and ($p.Name -match 'python|streamlit')){ Stop-Process -Id $p.ProcessId -Force } }; Get-CimInstance Win32_Process | Where-Object { $_.ProcessId -ne $PID -and $_.CommandLine -match '-m\s+streamlit\s+run' -and $_.CommandLine -match 'road_hazard' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }" >nul 2>&1
timeout /t 2 /nobreak >nul
powershell -NoProfile -Command "$c=New-Object System.Net.Sockets.TcpClient; try { $c.Connect('127.0.0.1',8501); exit 1 } catch { exit 0 } finally { $c.Dispose() }" >nul 2>&1
if not errorlevel 1 goto cleaned
set /a TRIES+=1
if %TRIES% LSS 4 goto clean
echo Port 8501 is still used by another program. A different port will be used.
:cleaned

rem ---- Check the required packages before starting ----------------------------
"%PYTHON_EXE%" -c "import streamlit, torch, cv2, ultralytics; import streamlit.components.v2" > "%CHECK_LOG%" 2>&1
if errorlevel 1 goto check_failed

:find_port
powershell -NoProfile -Command "$client=New-Object System.Net.Sockets.TcpClient; try { $client.Connect('127.0.0.1',%PORT%); exit 1 } catch { exit 0 } finally { $client.Dispose() }" >nul 2>&1
if errorlevel 1 goto next_port
goto port_found

:next_port
set /a PORT=%PORT%+1
if %PORT% LEQ 8520 goto find_port
echo No free dashboard port was found between 8501 and 8520.
echo Close other dashboard windows or restart the computer.
pause
exit /b 1

:port_found
echo Dashboard URL: http://localhost:%PORT%
del "%LAST%" >nul 2>&1
rem fileWatcherType none keeps start-up fast. Restart this launcher after editing the .py file.
start "Road Hazard Dashboard" /min cmd /c ""%PYTHON_EXE%" -m streamlit run "%APP_FILE%" --server.port %PORT% --server.headless true --server.fileWatcherType none --browser.gatherUsageStats false > "%LOG_FILE%" 2>&1"

echo Loading the models. The first start can take a minute or two...
rem Wait until the server answers (up to 3 minutes), then open the page on localhost
rem (not an IP address) so the browser allows camera access.
powershell -NoProfile -Command "$uri='http://127.0.0.1:%PORT%/_stcore/health'; $until=(Get-Date).AddSeconds(180); do { try { $response=Invoke-WebRequest -UseBasicParsing -Uri $uri -TimeoutSec 2; if ($response.StatusCode -eq 200) { Start-Process 'http://localhost:%PORT%'; exit 0 } } catch {}; Start-Sleep -Milliseconds 750 } while ((Get-Date) -lt $until); exit 1"
if errorlevel 1 goto not_ready
>"%LAST%" echo %PORT%
echo.
echo The dashboard is open in your browser. Wait until the page finishes loading,
echo then press Allow when the browser asks for the camera.
echo If the page looks wrong, press Ctrl+F5 in the browser.
exit /b 0

:not_ready
echo Dashboard did not become ready. Startup log: %LOG_FILE%
echo ---- last lines of the log ----
powershell -NoProfile -Command "Get-Content -Path '%LOG_FILE%' -Tail 25"
echo -------------------------------
start "Dashboard startup log" notepad.exe "%LOG_FILE%"
pause
exit /b 1

:check_failed
echo.
echo A required package is missing or too old. Details:
type "%CHECK_LOG%"
echo.
echo Install or update everything with this command, then run the launcher again:
echo "%PYTHON_EXE%" -m pip install -U streamlit ultralytics opencv-python torch
pause
exit /b 1