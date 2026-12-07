#!/usr/bin/env python3
"""Launch the Zerg teacher bot vs the built-in computer."""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional, Union

from sc2 import maps
from sc2.data import AIBuild, Difficulty, Race, Result
from sc2.main import run_game
from sc2.player import Bot, Computer

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.teacher.bot import TeacherBot

DEFAULT_REPLAY_DIR = ROOT / "replays" / "teacher"

# Blizzard built-in AI personalities (not named ladder BOs).
AI_BUILD_CHOICES = tuple(b.name for b in AIBuild)


def _default_map() -> Path:
    # Use the stock ladder melee map (has MeleeInit → workers/townhalls).
    # train/maps/ladder/build_agent/* is SoftReset-only for build training and
    # spawns an empty map if used with Bot vs Computer.
    return ROOT / "train" / "maps" / "ladder" / "AbyssalReefAIE.SC2Map"


def default_replay_path(
    *,
    strategy: str,
    enemy_race: str,
    map_path: Path,
    difficulty: str = "Easy",
    ai_build: str = "RandomBuild",
    replay_dir: Path = DEFAULT_REPLAY_DIR,
) -> Path:
    """``replays/teacher/<strategy>__<diff>__<race>__<build>__<map>__<stamp>.SC2Replay``."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    build = str(ai_build or "RandomBuild")
    name = (
        f"{strategy}__{difficulty}__{enemy_race}__{build}__"
        f"{map_path.stem}__{stamp}.SC2Replay"
    )
    return Path(replay_dir) / name


def resolve_ai_build(name: str) -> AIBuild:
    """Map a CLI name to ``AIBuild`` (case-insensitive)."""
    key = str(name or "RandomBuild").strip()
    try:
        return AIBuild[key]
    except KeyError:
        lowered = {b.name.lower(): b for b in AIBuild}
        hit = lowered.get(key.lower())
        if hit is not None:
            return hit
        raise ValueError(
            f"Unknown ai_build={name!r}; choose one of {', '.join(AI_BUILD_CHOICES)}"
        ) from None


def configure_sc2path(sc2path: Optional[Union[str, Path]] = None) -> None:
    """Set ``SC2PATH`` from argument, env, or common install locations."""
    if sc2path:
        os.environ["SC2PATH"] = str(sc2path)
        return
    if os.environ.get("SC2PATH"):
        return
    if Path("/Applications/StarCraft II").exists():
        os.environ["SC2PATH"] = "/Applications/StarCraft II"


def run_one_game(
    *,
    map_path: Path,
    strategy: str = "ling_rush",
    enemy_race: str = "Terran",
    difficulty: str = "Easy",
    ai_build: str = "RandomBuild",
    realtime: bool = True,
    disable_fog: bool = False,
    force_wall: Optional[bool] = None,
    max_steps: Optional[int] = None,
    save_replay_as: Optional[Union[str, Path]] = None,
    fullscreen: bool = False,
    sc2path: Optional[Union[str, Path]] = None,
) -> Result:
    """
    Run one TeacherBot vs Computer match and return the sc2 ``Result``.

    Shared by ``run_teacher.py`` CLI and the matrix suite.
    ``ai_build`` is a Blizzard AI personality (Rush / Timing / Macro / …),
    not a named ladder build order.
    """
    configure_sc2path(sc2path)
    map_path = Path(map_path)
    if not map_path.exists():
        raise FileNotFoundError(f"Map not found: {map_path}")

    race = Race[enemy_race]
    diff = Difficulty[difficulty]
    build = resolve_ai_build(ai_build)
    bot = TeacherBot(
        strategy=strategy,
        force_enemy_walled=True if force_wall else None,
        max_steps=max_steps,
    )
    replay = str(save_replay_as) if save_replay_as is not None else None
    result = run_game(
        maps.Map(map_path),
        [
            Bot(Race.Zerg, bot, fullscreen=fullscreen),
            Computer(race, diff, ai_build=build),
        ],
        realtime=bool(realtime),
        disable_fog=bool(disable_fog),
        save_replay_as=replay,
    )
    if isinstance(result, list):
        # Bot vs Computer should be a single Result; keep first if list slips through.
        return result[0] if result and result[0] is not None else Result.Undecided
    return result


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
        help="Initial strategy YAML name (ling_rush | roach_transition | roach_timing | bane_transition)",
    )
    parser.add_argument(
        "--enemy-race",
        default="Terran",
        choices=["Terran", "Zerg", "Protoss", "Random"],
    )
    parser.add_argument(
        "--difficulty",
        default="Easy",
        choices=[
            "VeryEasy",
            "Easy",
            "Medium",
            "Hard",
            "VeryHard",
            "CheatVision",
            "CheatMoney",
            "CheatInsane",
        ],
    )
    parser.add_argument(
        "--ai-build",
        dest="ai_build",
        default="RandomBuild",
        choices=list(AI_BUILD_CHOICES),
        help=(
            "Built-in computer AI personality "
            "(RandomBuild | Rush | Timing | Power | Macro | Air). "
            "Not a specific ladder BO."
        ),
    )
    parser.add_argument(
        "--realtime",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Watchable realtime (default). Use --no-realtime for max speed.",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help=(
            "Schnelldurchlauf: --no-realtime and save a replay under "
            "replays/teacher/ (unless --save-replay sets another path)."
        ),
    )
    parser.add_argument(
        "--save-replay",
        nargs="?",
        const="",
        default=None,
        metavar="PATH",
        help=(
            "Save .SC2Replay. Flag alone → auto path under replays/teacher/. "
            "Optional PATH overrides the file location."
        ),
    )
    parser.add_argument(
        "--disable-fog",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Disable fog of war (default: FoW on so you watch with agent vision).",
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

    realtime = bool(args.realtime) and not bool(args.fast)
    replay_arg = args.save_replay
    if args.fast and replay_arg is None:
        replay_arg = ""
    save_replay_as: Optional[Path] = None
    if replay_arg is not None:
        if str(replay_arg).strip():
            save_replay_as = Path(replay_arg)
        else:
            save_replay_as = default_replay_path(
                strategy=args.strategy,
                enemy_race=args.enemy_race,
                map_path=Path(args.map),
                difficulty=args.difficulty,
                ai_build=args.ai_build,
            )
        save_replay_as.parent.mkdir(parents=True, exist_ok=True)

    print(
        f"TeacherBot strategy={args.strategy} vs "
        f"Computer({args.enemy_race}, {args.difficulty}, {args.ai_build}) "
        f"map={args.map.name} realtime={realtime}"
    )
    if save_replay_as is not None:
        print(f"Replay → {save_replay_as}", flush=True)
    print(
        "Connecting to the SC2 bot API (can take up to ~2 min). "
        "If the game window closes, press Ctrl+C — this process will not stop by itself.",
        flush=True,
    )
    try:
        result = run_one_game(
            map_path=args.map,
            strategy=args.strategy,
            enemy_race=args.enemy_race,
            difficulty=args.difficulty,
            ai_build=args.ai_build,
            realtime=realtime,
            disable_fog=bool(args.disable_fog),
            force_wall=True if args.force_wall else None,
            max_steps=args.max_steps,
            save_replay_as=save_replay_as,
            fullscreen=False,
            sc2path=args.sc2path,
        )
        print(f"Result: {result}", flush=True)
        if save_replay_as is not None:
            print(f"Saved replay: {save_replay_as}", flush=True)
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 1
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
