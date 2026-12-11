@echo off
setlocal EnableExtensions
REM Combat-focused analysis of TeacherBot loss replays (incl. Teacher chat intent).
REM
REM Usage:
REM   analyze_teacher_replay.bat
REM   analyze_teacher_replay.bat replays\teacher_matrix
REM   analyze_teacher_replay.bat replays\teacher_matrix\ling_rush__Hard__Protoss__Timing__AbyssalReefAIE__r01.SC2Replay
REM   After a heavy army loss, re-run with --combat --from-report <previous.json>
REM   See tools\TEACHER_REPLAY_ANALYZER.md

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
echo.

"%PYTHON%" "%~dp0tools\analyze_teacher_replay.py" %*
set "EXITCODE=%ERRORLEVEL%"
if %EXITCODE% neq 0 pause
exit /b %EXITCODE%
