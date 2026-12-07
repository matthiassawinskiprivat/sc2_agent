"""Nest/warren placement rings around the Spawning Pool on creep."""

import asyncio
from unittest.mock import AsyncMock, MagicMock

from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2

from src.teacher.executor import TeacherExecutor


def test_nest_placement_uses_pool_can_place_ring():
    async def _run():
        bot = MagicMock()
        bot.workers = [MagicMock(tag=1, is_idle=True, is_carrying_vespene=False)]
        bot.workers[0].build = MagicMock(return_value="build_cmd")
        bot.townhalls = MagicMock()
        bot.townhalls.first.position = Point2((20.0, 20.0))
        bot.can_afford = MagicMock(return_value=True)
        bot.tech_requirement_progress = MagicMock(return_value=1.0)
        bot.do = MagicMock()
        bot.can_place_single = AsyncMock(side_effect=[False, False, True])
        bot.find_placement = AsyncMock(return_value=None)

        pool = MagicMock()
        pool.position = Point2((22.0, 20.0))
        ready = MagicMock()
        ready.__iter__ = lambda self: iter([pool])
        group = MagicMock()
        group.ready = ready
        bot.structures = MagicMock(return_value=group)

        ex = TeacherExecutor()
        ex._placement_near_point = MagicMock(return_value=Point2((21.0, 20.0)))
        ex._pick_builder = MagicMock(return_value=bot.workers[0])
        ex._should_skip_once_structure = MagicMock(return_value=False)

        await ex._build(bot, UnitTypeId.BANELINGNEST)
        assert bot.can_place_single.await_count == 3
        bot.do.assert_called()
        # Pool path must not use the old multi-radius find_placement spam.
        bot.find_placement.assert_not_awaited()

    asyncio.run(_run())


def test_pool_still_uses_find_placement():
    async def _run():
        bot = MagicMock()
        bot.workers = [MagicMock(tag=1, is_idle=True, is_carrying_vespene=False)]
        bot.workers[0].build = MagicMock(return_value="build_cmd")
        bot.townhalls = MagicMock()
        bot.townhalls.first.position = Point2((20.0, 20.0))
        bot.can_afford = MagicMock(return_value=True)
        bot.tech_requirement_progress = MagicMock(return_value=1.0)
        bot.do = MagicMock()
        bot.can_place_single = AsyncMock()
        bot.find_placement = AsyncMock(return_value=Point2((18.0, 22.0)))
        bot.enemy_start_locations = []

        ex = TeacherExecutor()
        ex._placement_near_point = MagicMock(return_value=Point2((19.0, 20.0)))
        ex._home_gas_target = MagicMock(return_value=None)
        ex._pick_builder = MagicMock(return_value=bot.workers[0])
        ex._should_skip_once_structure = MagicMock(return_value=False)

        await ex._build(bot, UnitTypeId.SPAWNINGPOOL)
        bot.find_placement.assert_awaited()
        bot.can_place_single.assert_not_awaited()
        bot.do.assert_called()

    asyncio.run(_run())
