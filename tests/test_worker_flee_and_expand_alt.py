"""Drones flee hostiles; expand tries the next site when one is contested."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2

from src.runtime.mining_controller import (
    NoOpMiningController,
    evacuate_workers_from_enemies,
    worker_under_threat,
)
from src.runtime.speed_mining_controller import SpeedMiningController
from src.teacher.executor import TeacherExecutor, ranked_expand_locations


def _drone(*, tag: int, x: float, y: float):
    u = MagicMock()
    u.tag = tag
    u.type_id = UnitTypeId.DRONE
    u.is_structure = False
    u.is_worker = True
    u.is_idle = True
    u.is_gathering = False
    u.is_carrying_minerals = False
    u.is_carrying_vespene = False
    u.is_constructing = False
    u.orders = []
    u.position = Point2((x, y))
    u.move = MagicMock(return_value="move")
    u.gather = MagicMock(return_value="gather")
    u.build = MagicMock(return_value="build")
    u.distance_to = lambda other, _p=Point2((x, y)): _p.distance_to(
        other if isinstance(other, Point2) else other.position
    )
    return u


def _marine(*, tag: int, x: float, y: float):
    u = MagicMock()
    u.tag = tag
    u.type_id = UnitTypeId.MARINE
    u.is_structure = False
    u.is_worker = False
    u.position = Point2((x, y))
    u.health = 45.0
    u.distance_to = lambda other, _p=Point2((x, y)): _p.distance_to(
        other if isinstance(other, Point2) else other.position
    )
    return u


def test_worker_under_threat_within_flee_radius():
    drone = _drone(tag=1, x=10.0, y=50.0)
    marine = _marine(tag=9, x=15.0, y=50.0)
    assert worker_under_threat(drone, [marine], radius=10.0) is True
    assert worker_under_threat(drone, [marine], radius=4.0) is False


def test_evacuate_moves_drone_away_from_raid():
    home = Point2((10.0, 50.0))
    safe = Point2((40.0, 50.0))
    drone = _drone(tag=1, x=12.0, y=50.0)
    marine = _marine(tag=9, x=14.0, y=50.0)
    th_home = SimpleNamespace(position=home, tag=100)
    th_safe = SimpleNamespace(position=safe, tag=101)
    bot = SimpleNamespace(
        workers=[drone],
        enemy_units=[marine],
        enemy_structures=[],
        townhalls=[th_home, th_safe],
        start_location=home,
        do=MagicMock(),
        mineral_field=[],
        vespene_geyser=[],
    )
    fled = evacuate_workers_from_enemies(bot, [drone])
    assert fled == {1}
    bot.do.assert_called()
    dest = drone.move.call_args[0][0] if drone.move.called else bot.do.call_args[0][0]
    # Flee toward the hatch farther from the marine (safe natural).
    assert float(Point2((dest.x, dest.y)).distance_to(safe)) < 1.0


def test_speed_mining_skips_gather_for_fled_drones():
    async def _run():
        home = Point2((10.0, 50.0))
        drone = _drone(tag=1, x=12.0, y=50.0)
        marine = _marine(tag=9, x=14.0, y=50.0)
        mineral = MagicMock()
        mineral.tag = 50
        mineral.position = Point2((15.0, 50.0))
        mineral.mineral_contents = 1500
        mineral.distance_to = lambda other, _p=Point2((15.0, 50.0)): _p.distance_to(
            other if isinstance(other, Point2) else other.position
        )
        th = SimpleNamespace(position=home, tag=100)
        bot = MagicMock()
        bot.workers = [drone]
        bot.enemy_units = [marine]
        bot.enemy_structures = []
        bot.townhalls = [th]
        bot.start_location = home
        bot.mineral_field = [mineral]
        bot.vespene_geyser = []
        bot.structures = MagicMock(return_value=MagicMock(ready=MagicMock(exists=False)))
        bot.do = MagicMock()
        bot._mine_anchor_pos = home

        ctrl = SpeedMiningController()
        await ctrl.step(bot, {1})
        # Flee issued; no sticky gather assignment while threatened.
        assert 1 not in ctrl._worker_to_patch
        assert drone.move.called or bot.do.called

    asyncio.run(_run())


def test_ranked_expand_lists_alternates_after_natural():
    main = Point2((20.0, 20.0))
    natural = Point2((40.0, 20.0))
    third = Point2((55.0, 25.0))
    ramp = SimpleNamespace(
        top_center=Point2((30.0, 20.0)),
        bottom_center=Point2((35.0, 20.0)),
    )
    bot = SimpleNamespace(
        start_location=main,
        townhalls=[SimpleNamespace(position=main)],
        expansion_locations_list=[main, natural, third],
        main_base_ramp=ramp,
    )
    ranked = ranked_expand_locations(bot)
    assert ranked[0] == natural
    assert third in ranked


def test_build_expand_skips_contested_natural_for_next_site():
    async def _run():
        main = Point2((20.0, 20.0))
        natural = Point2((40.0, 20.0))
        third = Point2((55.0, 25.0))
        worker = _drone(tag=1, x=22.0, y=20.0)
        workers = MagicMock()
        workers.__bool__.return_value = True
        workers.__iter__ = lambda self: iter([worker])
        workers.idle = MagicMock()
        workers.idle.__bool__.return_value = True
        workers.idle.first = worker
        workers.closest_to = MagicMock(return_value=worker)

        marine = _marine(tag=9, x=40.0, y=20.0)  # sits on the natural
        bot = SimpleNamespace(
            workers=workers,
            townhalls=MagicMock(),
            start_location=main,
            can_afford=MagicMock(return_value=True),
            do=MagicMock(),
            find_placement=AsyncMock(side_effect=lambda *a, **k: k.get("near") or a[1]),
            already_pending=MagicMock(return_value=0),
            get_next_expansion=AsyncMock(return_value=natural),
            state=SimpleNamespace(game_loop=10),
            expansion_locations_list=[main, natural, third],
            mineral_field=[],
            vespene_geyser=[],
            gas_buildings=[],
            structures=MagicMock(return_value=SimpleNamespace(amount=1)),
            main_base_ramp=SimpleNamespace(
                top_center=Point2((30.0, 20.0)),
                bottom_center=Point2((35.0, 20.0)),
            ),
            enemy_units=[marine],
            enemy_structures=[],
            enemy_start_locations=[Point2((100.0, 100.0))],
        )
        bot.townhalls.__bool__.return_value = True
        bot.townhalls.first = SimpleNamespace(position=main)
        bot.townhalls.__iter__ = lambda self: iter([bot.townhalls.first])
        bot.townhalls.exists = True

        ex = TeacherExecutor(mining=NoOpMiningController())
        await ex._build(bot, UnitTypeId.HATCHERY)

        worker.build.assert_called()
        built_at = worker.build.call_args[0][1]
        assert float(Point2((built_at.x, built_at.y)).distance_to(third)) < 1.0
        assert float(Point2((built_at.x, built_at.y)).distance_to(natural)) > 5.0

    asyncio.run(_run())
