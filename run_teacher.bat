@echo off
setlocal EnableExtensions
REM Start the Zerg teacher bot vs the built-in computer.
REM
REM Usage:
REM   run_teacher.bat
REM   run_teacher.bat --fast
REM   run_teacher.bat --fast --difficulty Hard --enemy-race Protoss
REM   run_teacher.bat --enemy-race Protoss --difficulty Hard --ai-build Timing
REM   run_teacher.bat --ai-build Rush
REM   run_teacher.bat --no-realtime --save-replay
REM   run_teacher.bat --save-replay replays\teacher\my_game.SC2Replay
REM   run_teacher.bat --max-steps 100
REM   run_teacher.bat --force-wall
REM   run_teacher.bat --strategy roach_transition --enemy-race Terran
REM
REM --ai-build = Blizzard AI personality:
REM   RandomBuild | Rush | Timing | Power | Macro | Air
REM --fast = Schnelldurchlauf (no-realtime) + Replay unter replays\teacher\
REM If the SC2 window closes but this script keeps running: press Ctrl+C.
REM python-sc2 may wait up to ~2 minutes for a websocket that never opens.

cd /d "%~dp0"

if not defined SC2PATH (
  if exist "C:\Program Files (x86)\StarCraft II\Versions" (
    set "SC2PATH=C:\Program Files (x86)\StarCraft II"
  ) else if exist "C:\Program Files\StarCraft II\Versions" (
    set "SC2PATH=C:\Program Files\StarCraft II"
  ) else (
    echo SC2PATH is not set and StarCraft II was not found under Program Files.
    echo Install StarCraft II or: set SC2PATH=C:\path\to\StarCraft II
    exit /b 1
  )
)

if not exist "%SC2PATH%\Versions" (
  echo No Versions folder under "%SC2PATH%" — is the install finished?
  exit /b 1
)

set "PYTHON="
if exist "%USERPROFILE%\anaconda3\envs\sc2_agent_repro\python.exe" (
  set "PYTHON=%USERPROFILE%\anaconda3\envs\sc2_agent_repro\python.exe"
) else if exist "%USERPROFILE%\miniconda3\envs\sc2_agent_repro\python.exe" (
  set "PYTHON=%USERPROFILE%\miniconda3\envs\sc2_agent_repro\python.exe"
) else if exist "%~dp0.venv\Scripts\python.exe" (
  set "PYTHON=%~dp0.venv\Scripts\python.exe"
) else (
  where python >nul 2>&1 && set "PYTHON=python"
)
if not defined PYTHON (
  echo No Python found. Create conda env sc2_agent_repro, .venv, or install Python.
  exit /b 1
)

echo SC2PATH=%SC2PATH%
echo Python=%PYTHON%
echo Hint: first launch may open Battle.net. If you quit SC2, press Ctrl+C here.
echo.

"%PYTHON%" "%~dp0run_teacher.py" %*
set "EXITCODE=%ERRORLEVEL%"
if %EXITCODE% neq 0 pause
exit /b %EXITCODE%
