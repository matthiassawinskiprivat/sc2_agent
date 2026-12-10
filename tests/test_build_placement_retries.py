"""Nest/warren placement: creep ring + mineral-path rejection."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2

from src.teacher.executor import TeacherExecutor


def _mineral(x: float, y: float):
    return SimpleNamespace(position=Point2((x, y)), x=x, y=y)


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
        # Perimeter candidates tried first; then pool ring. Accept the first
        # can_place that is off the (empty) mineral path.
        bot.can_place_single = AsyncMock(side_effect=[False, False, True])
        bot.find_placement = AsyncMock(return_value=None)
        bot.mineral_field = []

        pool = MagicMock()
        pool.position = Point2((22.0, 20.0))
        ready = MagicMock()
        ready.__iter__ = lambda self: iter([pool])
        group = MagicMock()
        group.ready = ready
        bot.structures = MagicMock(return_value=group)

        ex = TeacherExecutor()
        # Perimeter away from hatch so it is distinct from pool ring.
        ex._placement_near_point = MagicMock(return_value=Point2((28.0, 14.0)))
        ex._pick_builder = MagicMock(return_value=bot.workers[0])
        ex._should_skip_once_structure = MagicMock(return_value=False)

        await ex._build(bot, UnitTypeId.BANELINGNEST)
        assert bot.can_place_single.await_count == 3
        bot.do.assert_called()
        # Accepted a can_place cell — no find_placement fallback.
        bot.find_placement.assert_not_awaited()

    asyncio.run(_run())


def test_roach_warren_skips_mineral_corridor_pool_offsets():
    """Pool-ring cells between hatch and minerals must never be chosen."""

    async def _run():
        hatch = Point2((20.0, 20.0))
        # Minerals north — pool east (gas corridor). Offset (0,+5) from pool
        # at (26,20) → (26,25) is still off-corridor; offset toward minerals
        # from a pool near the line is what we reject.
        # Put pool at (22, 22) so (0, 4) → (22, 26) sits on hatch↔mineral path.
        pool_pos = Point2((22.0, 22.0))
        minerals = [_mineral(20.0, 30.0), _mineral(22.0, 30.0)]
        perimeter = Point2((28.0, 14.0))  # south-east, off mineral path

        bot = MagicMock()
        bot.workers = [MagicMock(tag=1, is_idle=True, is_carrying_vespene=False)]
        bot.workers[0].build = MagicMock(return_value="build_cmd")
        bot.townhalls = MagicMock()
        bot.townhalls.first.position = hatch
        bot.can_afford = MagicMock(return_value=True)
        bot.tech_requirement_progress = MagicMock(return_value=1.0)
        bot.do = MagicMock()
        bot.mineral_field = minerals
        bot.find_placement = AsyncMock(return_value=None)

        # can_place: True for every cell — mineral filter must still skip
        # corridor hits and land on the perimeter candidate.
        async def _can_place(_stype, cand):
            return True

        bot.can_place_single = AsyncMock(side_effect=_can_place)

        pool = MagicMock()
        pool.position = pool_pos
        ready = MagicMock()
        ready.__iter__ = lambda self: iter([pool])
        group = MagicMock()
        group.ready = ready
        bot.structures = MagicMock(return_value=group)

        ex = TeacherExecutor()
        ex._placement_near_point = MagicMock(return_value=perimeter)
        ex._pick_builder = MagicMock(return_value=bot.workers[0])
        ex._should_skip_once_structure = MagicMock(return_value=False)

        await ex._build(bot, UnitTypeId.ROACHWARREN)
        bot.do.assert_called()
        build_cmd = bot.workers[0].build.call_args
        assert build_cmd[0][0] == UnitTypeId.ROACHWARREN
        placed = build_cmd[0][1]
        assert isinstance(placed, Point2)
        # Must be the perimeter (or its ring), never a north-of-hatch corridor cell.
        assert placed.y <= hatch.y + 1.0 or placed.distance_to(perimeter) <= 5.0
        from src.teacher.executor import blocks_base_worker_paths

        assert not blocks_base_worker_paths(
            placed, hatch=hatch, minerals=minerals, gas=None
        )

        # Corridor cell itself would have been placeable but must not be used.
        corridor = Point2((22.0, 26.0))
        assert blocks_base_worker_paths(
            corridor, hatch=hatch, minerals=minerals, gas=None
        )

    asyncio.run(_run())


def test_baneling_nest_never_between_hatch_and_minerals():
    """Baneling Nest must not sit on the Hatch↔mineral drone corridor."""

    async def _run():
        hatch = Point2((20.0, 20.0))
        minerals = [_mineral(20.0, 30.0), _mineral(22.0, 30.0)]
        corridor = Point2((21.0, 25.0))  # between hatch and minerals
        safe = Point2((14.0, 14.0))  # SW, off mineral line
        pool_pos = Point2((22.0, 22.0))  # near corridor — pool offsets may hit it

        bot = MagicMock()
        bot.workers = [MagicMock(tag=1, is_idle=True, is_carrying_vespene=False)]
        bot.workers[0].build = MagicMock(return_value="build_cmd")
        bot.townhalls = MagicMock()
        bot.townhalls.first.position = hatch
        bot.can_afford = MagicMock(return_value=True)
        bot.tech_requirement_progress = MagicMock(return_value=1.0)
        bot.do = MagicMock()
        bot.mineral_field = minerals
        # Engine keeps offering the mineral-corridor cell — must keep rejecting.
        bot.find_placement = AsyncMock(return_value=corridor)

        async def _can_place(_stype, cand):
            # Only corridor + safe are "placeable"; filter must pick safe.
            return cand.distance_to(corridor) < 0.5 or cand.distance_to(safe) < 0.5

        bot.can_place_single = AsyncMock(side_effect=_can_place)

        pool = MagicMock()
        pool.position = pool_pos
        ready = MagicMock()
        ready.__iter__ = lambda self: iter([pool])
        group = MagicMock()
        group.ready = ready
        bot.structures = MagicMock(return_value=group)

        ex = TeacherExecutor()
        ex._placement_near_point = MagicMock(return_value=safe)
        ex._pick_builder = MagicMock(return_value=bot.workers[0])
        ex._should_skip_once_structure = MagicMock(return_value=False)
        ex._home_gas_target = MagicMock(return_value=None)

        await ex._build(bot, UnitTypeId.BANELINGNEST)
        bot.do.assert_called()
        placed = bot.workers[0].build.call_args[0][1]
        assert isinstance(placed, Point2)
        from src.teacher.executor import blocks_base_worker_paths

        assert not blocks_base_worker_paths(
            placed, hatch=hatch, minerals=minerals, gas=None
        )
        assert placed.distance_to(corridor) > 2.0
        assert blocks_base_worker_paths(
            corridor, hatch=hatch, minerals=minerals, gas=None
        )

    asyncio.run(_run())


def test_baneling_nest_find_placement_rejects_mineral_corridor():
    """When can_place finds nothing, find_placement corridor hits are skipped."""

    async def _run():
        hatch = Point2((20.0, 20.0))
        minerals = [_mineral(20.0, 30.0), _mineral(22.0, 30.0)]
        bad = Point2((20.5, 25.0))
        good = Point2((14.0, 14.0))
        pool_pos = Point2((18.0, 18.0))

        bot = MagicMock()
        bot.workers = [MagicMock(tag=1, is_idle=True, is_carrying_vespene=False)]
        bot.workers[0].build = MagicMock(return_value="build_cmd")
        bot.townhalls = MagicMock()
        bot.townhalls.first.position = hatch
        bot.can_afford = MagicMock(return_value=True)
        bot.tech_requirement_progress = MagicMock(return_value=1.0)
        bot.do = MagicMock()
        bot.mineral_field = minerals
        bot.can_place_single = AsyncMock(return_value=False)
        bot.find_placement = AsyncMock(side_effect=[bad, bad, good])

        pool = MagicMock()
        pool.position = pool_pos
        ready = MagicMock()
        ready.__iter__ = lambda self: iter([pool])
        group = MagicMock()
        group.ready = ready
        bot.structures = MagicMock(return_value=group)

        ex = TeacherExecutor()
        ex._placement_near_point = MagicMock(return_value=Point2((14.0, 14.0)))
        ex._pick_builder = MagicMock(return_value=bot.workers[0])
        ex._should_skip_once_structure = MagicMock(return_value=False)
        ex._home_gas_target = MagicMock(return_value=None)

        await ex._build(bot, UnitTypeId.BANELINGNEST)
        bot.do.assert_called()
        placed = bot.workers[0].build.call_args[0][1]
        assert placed == good
        from src.teacher.executor import blocks_mineral_worker_path

        assert not blocks_mineral_worker_path(
            placed, hatch=hatch, minerals=minerals
        )

    asyncio.run(_run())


def test_pool_find_placement_rejects_mineral_path_result():
    """Spawning Pool find_placement must not accept a mineral-corridor cell."""

    async def _run():
        hatch = Point2((20.0, 20.0))
        minerals = [_mineral(20.0, 30.0), _mineral(22.0, 30.0)]
        bad = Point2((20.5, 25.0))  # between hatch and minerals
        good = Point2((14.0, 14.0))  # SW, off mineral + gas

        bot = MagicMock()
        bot.workers = [MagicMock(tag=1, is_idle=True, is_carrying_vespene=False)]
        bot.workers[0].build = MagicMock(return_value="build_cmd")
        bot.townhalls = MagicMock()
        bot.townhalls.first.position = hatch
        bot.can_afford = MagicMock(return_value=True)
        bot.tech_requirement_progress = MagicMock(return_value=1.0)
        bot.do = MagicMock()
        bot.can_place_single = AsyncMock()
        bot.mineral_field = minerals
        bot.enemy_start_locations = []
        # First anchor returns corridor cell; later attempt returns good cell.
        bot.find_placement = AsyncMock(side_effect=[bad, good])

        ex = TeacherExecutor()
        ex._placement_near_point = MagicMock(return_value=Point2((14.0, 14.0)))
        ex._home_gas_target = MagicMock(return_value=None)
        ex._pick_builder = MagicMock(return_value=bot.workers[0])
        ex._should_skip_once_structure = MagicMock(return_value=False)

        await ex._build(bot, UnitTypeId.SPAWNINGPOOL)
        bot.do.assert_called()
        placed = bot.workers[0].build.call_args[0][1]
        assert placed == good
        from src.teacher.executor import blocks_mineral_worker_path

        assert not blocks_mineral_worker_path(
            placed, hatch=hatch, minerals=minerals
        )

    asyncio.run(_run())


def test_pool_find_placement_rejects_gas_path_result():
    """Spawning Pool must not accept a hatch↔geyser corridor cell."""

    async def _run():
        hatch = Point2((20.0, 20.0))
        gas = _mineral(32.0, 20.0)
        minerals = [_mineral(20.0, 30.0)]
        bad = Point2((26.0, 20.0))  # between hatch and gas
        good = Point2((14.0, 14.0))

        bot = MagicMock()
        bot.workers = [MagicMock(tag=1, is_idle=True, is_carrying_vespene=False)]
        bot.workers[0].build = MagicMock(return_value="build_cmd")
        bot.townhalls = MagicMock()
        bot.townhalls.first.position = hatch
        bot.can_afford = MagicMock(return_value=True)
        bot.tech_requirement_progress = MagicMock(return_value=1.0)
        bot.do = MagicMock()
        bot.can_place_single = AsyncMock()
        bot.mineral_field = minerals
        bot.enemy_start_locations = []
        bot.find_placement = AsyncMock(side_effect=[bad, good])

        ex = TeacherExecutor()
        ex._placement_near_point = MagicMock(return_value=Point2((14.0, 14.0)))
        ex._home_gas_target = MagicMock(return_value=gas)
        ex._pick_builder = MagicMock(return_value=bot.workers[0])
        ex._should_skip_once_structure = MagicMock(return_value=False)

        await ex._build(bot, UnitTypeId.SPAWNINGPOOL)
        bot.do.assert_called()
        placed = bot.workers[0].build.call_args[0][1]
        assert placed == good
        from src.teacher.executor import blocks_base_worker_paths

        assert not blocks_base_worker_paths(
            placed, hatch=hatch, minerals=minerals, gas=gas
        )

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
        bot.find_placement = AsyncMock(return_value=Point2((14.0, 14.0)))
        bot.enemy_start_locations = []
        bot.mineral_field = [_mineral(20.0, 30.0)]

        ex = TeacherExecutor()
        ex._placement_near_point = MagicMock(return_value=Point2((14.0, 14.0)))
        ex._home_gas_target = MagicMock(return_value=None)
        ex._pick_builder = MagicMock(return_value=bot.workers[0])
        ex._should_skip_once_structure = MagicMock(return_value=False)

        await ex._build(bot, UnitTypeId.SPAWNINGPOOL)
        bot.find_placement.assert_awaited()
        bot.can_place_single.assert_not_awaited()
        bot.do.assert_called()

    asyncio.run(_run())
