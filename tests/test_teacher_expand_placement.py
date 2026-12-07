"""Natural hatchery expand placement for the teacher executor."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2

from src.runtime.mining_controller import NoOpMiningController
from src.teacher.executor import (
    TeacherExecutor,
    expansion_map_occupancy,
    select_expand_location,
)
from src.teacher.goals import Goal, GoalType, gaps_from_strategy
from src.teacher.world_state import WorldState


def test_select_expand_picks_nearest_free_to_main():
    main = Point2((20.0, 20.0))
    natural = Point2((40.0, 20.0))
    third = Point2((80.0, 80.0))
    bot = SimpleNamespace(
        start_location=main,
        townhalls=[SimpleNamespace(position=main)],
        expansion_locations_list=[main, natural, third],
        main_base_ramp=None,
    )
    assert select_expand_location(bot) == natural


def test_select_expand_prefers_ramp_side_natural_over_closer_pocket():
    """
    Euclidean-nearest-to-main can be a pocket; the human natural sits past
    the main ramp bottom.
    """
    main = Point2((20.0, 20.0))
    # Geometrically closer to main, but on the wrong side of the ramp.
    pocket = Point2((28.0, 8.0))
    # True natural: just outside the ramp exit.
    natural = Point2((45.0, 22.0))
    third = Point2((90.0, 90.0))
    ramp = SimpleNamespace(
        top_center=Point2((30.0, 20.0)),
        bottom_center=Point2((38.0, 20.0)),
    )
    bot = SimpleNamespace(
        start_location=main,
        townhalls=[SimpleNamespace(position=main)],
        expansion_locations_list=[main, pocket, natural, third],
        main_base_ramp=ramp,
    )
    assert select_expand_location(bot) == natural


def test_select_expand_skips_occupied_spots():
    main = Point2((20.0, 20.0))
    natural = Point2((40.0, 20.0))
    third = Point2((55.0, 25.0))
    ramp = SimpleNamespace(
        top_center=Point2((30.0, 20.0)),
        bottom_center=Point2((35.0, 20.0)),
    )
    bot = SimpleNamespace(
        start_location=main,
        townhalls=[
            SimpleNamespace(position=main),
            SimpleNamespace(position=natural),
        ],
        expansion_locations_list=[main, natural, third],
        main_base_ramp=ramp,
        enemy_start_locations=[Point2((100.0, 100.0))],
    )
    assert select_expand_location(bot) == third


def test_third_base_prefers_near_natural_far_from_enemy():
    main = Point2((20.0, 20.0))
    natural = Point2((40.0, 20.0))
    # Close to natural, away from enemy.
    safe_third = Point2((55.0, 30.0))
    # Also somewhat near natural but closer to the enemy.
    greedy_third = Point2((70.0, 70.0))
    enemy = Point2((100.0, 100.0))
    bot = SimpleNamespace(
        start_location=main,
        townhalls=[
            SimpleNamespace(position=main),
            SimpleNamespace(position=natural),
        ],
        expansion_locations_list=[main, natural, safe_third, greedy_third],
        main_base_ramp=None,
        enemy_start_locations=[enemy],
    )
    assert select_expand_location(bot) == safe_third


@pytest.mark.asyncio
async def test_build_expand_uses_get_next_expansion_when_available():
    main = Point2((20.0, 20.0))
    natural = Point2((40.0, 20.0))
    worker = MagicMock()
    worker.tag = 1
    worker.is_idle = True
    worker.is_carrying_vespene = False
    worker.distance_to = MagicMock(return_value=1.0)
    worker.build = MagicMock(return_value="build_hatch")

    workers = MagicMock()
    workers.__bool__.return_value = True
    workers.__iter__ = lambda self: iter([worker])
    workers.idle = MagicMock()
    workers.idle.__bool__.return_value = True
    workers.idle.first = worker
    workers.closest_to = MagicMock(return_value=worker)

    bot = SimpleNamespace(
        workers=workers,
        townhalls=MagicMock(),
        start_location=main,
        can_afford=MagicMock(return_value=True),
        do=MagicMock(),
        find_placement=AsyncMock(return_value=natural),
        already_pending=MagicMock(return_value=0),
        get_next_expansion=AsyncMock(return_value=natural),
        state=SimpleNamespace(game_loop=10),
        expansion_locations_list=[main, natural],
        mineral_field=[],
        vespene_geyser=[],
        gas_buildings=[],
        structures=MagicMock(return_value=SimpleNamespace(amount=1)),
        main_base_ramp=None,
    )
    bot.townhalls.__bool__.return_value = True
    bot.townhalls.first = SimpleNamespace(position=main)
    bot.townhalls.__iter__ = lambda self: iter([bot.townhalls.first])

    ex = TeacherExecutor(mining=NoOpMiningController())
    await ex._build(bot, UnitTypeId.HATCHERY)

    bot.get_next_expansion.assert_awaited()
    bot.find_placement.assert_awaited()
    near = bot.find_placement.await_args.kwargs.get("near") or bot.find_placement.await_args.args[1]
    assert near == natural
    worker.build.assert_called_with(UnitTypeId.HATCHERY, natural)


def test_expand_map_gap_while_free_slots_remain():
    goals = [
        Goal(id="expand_map", type=GoalType.EXPAND_MAP, priority=17),
    ]
    world = WorldState(
        minerals=400,
        townhall_count=2,
        expansion_slots=8,
        enemy_expansion_slots=2,
        structure_counts={"HATCHERY": 2},
    )
    gaps = gaps_from_strategy(world, goals)
    assert len(gaps) == 1
    assert gaps[0].kind == "EXPAND"
    assert gaps[0].deficit == 4  # 8 - 2 own - 2 enemy


def test_expand_map_gap_stops_when_map_full():
    goals = [
        Goal(id="expand_map", type=GoalType.EXPAND_MAP, priority=17),
    ]
    world = WorldState(
        minerals=400,
        townhall_count=5,
        expansion_slots=8,
        enemy_expansion_slots=3,
        structure_counts={"HATCHERY": 5},
    )
    assert world.free_expansion_slots == 0
    assert gaps_from_strategy(world, goals) == []


def test_expansion_map_occupancy_counts_enemy_nexus():
    main = Point2((20.0, 20.0))
    natural = Point2((40.0, 20.0))
    third = Point2((55.0, 25.0))
    enemy_nexus = SimpleNamespace(
        type_id=UnitTypeId.NEXUS,
        position=natural,
        is_townhall=True,
    )
    bot = SimpleNamespace(
        expansion_locations_list=[main, natural, third],
        enemy_structures=[enemy_nexus],
        enemy_units=[],
        townhalls=[SimpleNamespace(position=main)],
    )
    slots, enemy = expansion_map_occupancy(bot)
    assert slots == 3
    assert enemy == 1
    assert select_expand_location(bot) == third
