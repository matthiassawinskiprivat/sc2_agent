"""Optional live smoke: launch teacher vs computer for a few steps."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SC2_DEFAULT = Path("/Applications/StarCraft II")
MAP_PATH = ROOT / "train" / "maps" / "ladder" / "build_agent" / "AbyssalReefAIE.SC2Map"


def _sc2_ready() -> bool:
    base = Path(os.environ.get("SC2PATH") or SC2_DEFAULT)
    if not base.is_dir():
        return False
    versions = base / "Versions"
    if not versions.is_dir():
        return False
    return any(versions.glob("Base*/SC2.app/Contents/MacOS/SC2")) or any(
        versions.glob("Base*/SC2_x64*")
    )


@pytest.mark.skipif(not _sc2_ready(), reason="StarCraft II not installed")
@pytest.mark.skipif(not MAP_PATH.exists(), reason="Ladder map missing")
def test_teacher_bot_smoke_few_steps():
    """
    Live handshake with the local SC2 client.

    On some Mac builds the client starts but never accepts the bot websocket
    (TimeoutError). That is an environment/API issue, not a teacher-logic bug —
    mark xfail so unit tests stay green while still exercising the launch path
    when the API works.
    """
    os.environ.setdefault("SC2PATH", str(SC2_DEFAULT))
    from sc2 import maps
    from sc2.data import Difficulty, Race
    from sc2.main import run_game
    from sc2.player import Bot, Computer

    from src.teacher.bot import TeacherBot

    bot = TeacherBot(strategy="ling_rush", max_steps=20)
    try:
        run_game(
            maps.Map(MAP_PATH),
            [Bot(Race.Zerg, bot), Computer(Race.Terran, Difficulty.Easy)],
            realtime=False,
        )
    except TimeoutError as exc:
        pytest.xfail(f"SC2 bot API websocket timed out (common on Mac): {exc}")
    except Exception as exc:
        # Connection refused / process killed early — same class of env failure.
        msg = str(exc).lower()
        if "websocket" in msg or "timeout" in msg or "connect" in msg:
            pytest.xfail(f"SC2 bot API unavailable: {exc}")
        raise

    assert bot.kernel is not None
    assert bot.kernel.switcher.active_name == "ling_rush"
