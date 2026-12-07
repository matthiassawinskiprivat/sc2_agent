"""TeacherBot centers the camera; default map must be real melee (not SoftReset-only)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, PropertyMock, patch

import pytest

from src.teacher.bot import TeacherBot


@pytest.mark.asyncio
async def test_on_start_centers_camera_without_revealing_map():
    bot = TeacherBot(strategy="ling_rush")
    bot.client = MagicMock()
    bot.client.debug_show_map = AsyncMock()
    bot.client.move_camera = AsyncMock()
    bot.game_info = SimpleNamespace(map_name="AbyssalReefAIE")
    start = SimpleNamespace(x=32.5, y=40.0)

    with patch.object(TeacherBot, "start_location", new_callable=PropertyMock) as start_prop:
        start_prop.return_value = start
        await bot.on_start()

    bot.client.debug_show_map.assert_not_awaited()
    bot.client.move_camera.assert_awaited_once_with(start)
    assert bot.kernel is not None


@pytest.mark.asyncio
async def test_on_start_skips_camera_without_start_location():
    bot = TeacherBot(strategy="ling_rush")
    bot.client = MagicMock()
    bot.client.debug_show_map = AsyncMock()
    bot.client.move_camera = AsyncMock()
    bot.game_info = SimpleNamespace(map_name="test")

    with patch.object(TeacherBot, "start_location", new_callable=PropertyMock) as start_prop:
        start_prop.return_value = None
        await bot.on_start()

    bot.client.debug_show_map.assert_not_awaited()
    bot.client.move_camera.assert_not_awaited()


def test_default_teacher_map_keeps_melee_init():
    """build_agent maps strip MeleeInit → empty Bot-vs-Computer games."""
    from run_teacher import _default_map

    path: Path = _default_map()
    assert path.exists(), path
    assert "build_agent" not in path.parts
    from tools.inject_soft_reset_maps import _read_archive_text

    script = _read_archive_text(path, "MapScript.galaxy") or ""
    assert "gt_MeleeInitialization" in script
