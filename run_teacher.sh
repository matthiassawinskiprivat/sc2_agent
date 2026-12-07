#!/usr/bin/env bash
# Start the Zerg teacher bot vs the built-in computer.
#
# Usage:
#   ./run_teacher.sh
#   ./run_teacher.sh --fast
#   ./run_teacher.sh --fast --difficulty Hard --enemy-race Protoss
#   ./run_teacher.sh --enemy-race Protoss --difficulty Hard --ai-build Timing
#   ./run_teacher.sh --ai-build Rush
#   ./run_teacher.sh --no-realtime --save-replay
#   ./run_teacher.sh --max-steps 100
#   ./run_teacher.sh --force-wall
#   ./run_teacher.sh --strategy roach_transition --enemy-race Terran
#
# --ai-build = Blizzard AI personality:
#   RandomBuild | Rush | Timing | Power | Macro | Air
# --fast = max speed + replay under replays/teacher/
# If the SC2 window closes but this script keeps running: press Ctrl+C.
# python-sc2 may wait up to ~2 minutes for a websocket that never opens.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

CHILD_PID=""

cleanup() {
  local code=$?
  if [[ -n "${CHILD_PID}" ]] && kill -0 "${CHILD_PID}" 2>/dev/null; then
    echo "" >&2
    echo "Stopping teacher (pid ${CHILD_PID})..." >&2
    kill "${CHILD_PID}" 2>/dev/null || true
    sleep 1
    kill -9 "${CHILD_PID}" 2>/dev/null || true
  fi
  # Orphaned API launches sometimes leave Switcher / SC2 without a window.
  pkill -f 'SC2Switcher.*-listen' 2>/dev/null || true
  exit "${code}"
}

trap cleanup INT TERM EXIT

# Mac default install path (override with SC2PATH=... ./run_teacher.sh)
if [[ -z "${SC2PATH:-}" ]]; then
  if [[ -d "/Applications/StarCraft II" ]]; then
    export SC2PATH="/Applications/StarCraft II"
  else
    echo "SC2PATH is not set and /Applications/StarCraft II was not found." >&2
    echo "Install StarCraft II or: SC2PATH=/path/to/StarCraft\\ II ./run_teacher.sh" >&2
    exit 1
  fi
fi

if ! compgen -G "$SC2PATH/Versions/Base*/SC2.app/Contents/MacOS/SC2" > /dev/null; then
  echo "No SC2 binary under $SC2PATH/Versions/Base*/SC2.app — is the install finished?" >&2
  exit 1
fi

if [[ -x "$ROOT/.venv/bin/python" ]]; then
  PYTHON="$ROOT/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON="$(command -v python3)"
else
  echo "No Python found. Create .venv or install python3." >&2
  exit 1
fi

echo "SC2PATH=$SC2PATH"
echo "Python=$PYTHON"
echo "Hint: first launch may open Battle.net. If you quit SC2, press Ctrl+C here."
echo ""

"$PYTHON" "$ROOT/run_teacher.py" "$@" &
CHILD_PID=$!
wait "${CHILD_PID}"
CHILD_PID=""
