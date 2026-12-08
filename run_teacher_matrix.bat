@echo off
setlocal EnableExtensions
REM TeacherBot ladder matrix vs built-in computer (no Docker).
REM
REM Usage:
REM   run_teacher_matrix.bat
REM   run_teacher_matrix.bat --difficulty Hard --workers 2
REM   run_teacher_matrix.bat --maps AbyssalReefAIE --strategies ling_rush --max-steps 50
REM   run_teacher_matrix.bat --dry-run
REM
REM Default: ling_rush x all AI builds x T/Z/P x AI Arena season maps (~105);
REM   --maps all for every local ladder file; bane/roach YAMLs are in-game
REM   transitions — use --strategies all to drill them;
REM   Random race/strategy/RandomBuild excluded; abort when losses > 10.
REM Loss replays: {strategy}__{diff}__{race}__{ai_build}__{map}__r01.SC2Replay
REM Resume: re-run the same command; finished job_ids in results.jsonl are skipped.
REM Loss replays in replays\teacher_matrix are KEPT by default for manual review.
REM New clean suite (wipes results + loss replays): run_teacher_matrix.bat --fresh ...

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
echo Hint: uses --no-realtime style launches; re-run to resume. Ctrl+C stops the orchestrator.
echo.

"%PYTHON%" "%~dp0tools\run_teacher_matrix.py" %*
set "EXITCODE=%ERRORLEVEL%"
if %EXITCODE% neq 0 pause
exit /b %EXITCODE%
