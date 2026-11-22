#!/usr/bin/env python3
"""Launch the Zerg teacher bot vs the built-in computer."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from sc2 import maps
from sc2.data import Difficulty, Race
from sc2.main import run_game
from sc2.player import Bot, Computer

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.teacher.bot import TeacherBot


def _default_map() -> Path:
    return ROOT / "train" / "maps" / "ladder" / "build_agent" / "AbyssalReefAIE.SC2Map"


def main() -> int:
    parser = argparse.ArgumentParser(description="Run teacher bot vs computer")
    parser.add_argument(
        "--map",
        type=Path,
        default=_default_map(),
        help="Path to .SC2Map",
    )
    parser.add_argument(
        "--strategy",
        default="ling_rush",
        help="Initial strategy YAML name (ling_rush | roach_transition)",
    )
    parser.add_argument(
        "--enemy-race",
        default="Terran",
        choices=["Terran", "Zerg", "Protoss", "Random"],
    )
    parser.add_argument(
        "--difficulty",
        default="Easy",
        choices=["VeryEasy", "Easy", "Medium", "Hard", "VeryHard", "CheatVision", "CheatMoney", "CheatInsane"],
    )
    parser.add_argument(
        "--realtime",
        action="store_true",
        help="Run in realtime (default: as-fast-as-possible)",
    )
    parser.add_argument(
        "--force-wall",
        action="store_true",
        help="Force scout.enemy_walled (debug strategy switch)",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Leave the game after N bot steps (smoke / CI)",
    )
    parser.add_argument(
        "--sc2path",
        default=os.environ.get("SC2PATH"),
        help="StarCraft II install dir (sets SC2PATH)",
    )
    args = parser.parse_args()

    if args.sc2path:
        os.environ["SC2PATH"] = str(args.sc2path)
    elif Path("/Applications/StarCraft II").exists():
        os.environ.setdefault("SC2PATH", "/Applications/StarCraft II")

    map_path = args.map
    if not map_path.exists():
        print(f"Map not found: {map_path}", file=sys.stderr)
        return 1

    race = Race[args.enemy_race]
    difficulty = Difficulty[args.difficulty]
    bot = TeacherBot(
        strategy=args.strategy,
        force_enemy_walled=True if args.force_wall else None,
        max_steps=args.max_steps,
    )

    print(
        f"TeacherBot strategy={args.strategy} vs Computer({args.enemy_race}, {args.difficulty}) "
        f"map={map_path.name}"
    )
    print(
        "Connecting to the SC2 bot API (can take up to ~2 min). "
        "If the game window closes, press Ctrl+C — this process will not stop by itself.",
        flush=True,
    )
    try:
        run_game(
            maps.Map(map_path),
            [Bot(Race.Zerg, bot), Computer(race, difficulty)],
            realtime=bool(args.realtime),
        )
    except TimeoutError:
        print(
            "Timed out waiting for the SC2 websocket.\n"
            "Typical causes on Mac: Battle.net login/download still running, "
            "or the game window was closed before the bot API was ready.\n"
            "Fix: finish install, stay logged into Battle.net, leave the SC2 "
            "window open until the match starts, then retry.",
            file=sys.stderr,
        )
        return 1
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
