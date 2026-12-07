"""Terran ramp-wall scout heuristic — no SC2 process."""

from types import SimpleNamespace
from unittest.mock import MagicMock

from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2

from src.teacher.kernel import TeacherKernel
from src.teacher.scout import (
    ScoutBlackboard,
    _terrane_wall_heuristic,
    update_scout_from_bot,
)
from src.teacher.strategy import make_switcher
from src.teacher.world_state import WorldState


def _struct(type_id, x: float, y: float):
    return SimpleNamespace(type_id=type_id, position=Point2((x, y)))


def _bot(*, structures, enemy_start=(100.0, 100.0), ramp_top=(95.0, 100.0)):
    ramp = SimpleNamespace(
        top_center=Point2(ramp_top),
        bottom_center=Point2((ramp_top[0] - 5.0, ramp_top[1])),
        barracks_in_middle=Point2(ramp_top),
    )
    game_info = SimpleNamespace(map_ramps=[ramp])
    return SimpleNamespace(
        enemy_race=None,
        enemy_start_locations=[Point2(enemy_start)],
        enemy_structures=structures,
        game_info=game_info,
    )


def test_depot_and_rax_on_ramp_is_wall():
    structs = [
        _struct(UnitTypeId.SUPPLYDEPOT, 96.0, 100.0),
        _struct(UnitTypeId.BARRACKS, 94.0, 101.0),
        _struct(UnitTypeId.COMMANDCENTER, 100.0, 100.0),
    ]
    bot = _bot(structures=structs)
    visible = {s.type_id.name for s in structs}
    assert _terrane_wall_heuristic(bot, visible) is True


def test_bunker_and_depot_on_ramp_is_wall():
    structs = [
        _struct(UnitTypeId.SUPPLYDEPOTLOWERED, 96.0, 100.0),
        _struct(UnitTypeId.BUNKER, 94.0, 100.0),
    ]
    bot = _bot(structures=structs)
    visible = {s.type_id.name for s in structs}
    assert _terrane_wall_heuristic(bot, visible) is True


def test_depot_and_rax_deep_in_main_is_not_wall():
    """Tech in the main (far from ramp) must not flip the strategy."""
    structs = [
        _struct(UnitTypeId.SUPPLYDEPOT, 100.0, 100.0),
        _struct(UnitTypeId.BARRACKS, 102.0, 98.0),
        _struct(UnitTypeId.COMMANDCENTER, 100.0, 100.0),
    ]
    # Ramp sits well away from the CC / tech.
    bot = _bot(structures=structs, ramp_top=(70.0, 100.0))
    visible = {s.type_id.name for s in structs}
    assert _terrane_wall_heuristic(bot, visible) is False


def test_update_latches_wall_when_vision_drops():
    scout = ScoutBlackboard(enemy_race="Terran")
    structs = [
        _struct(UnitTypeId.SUPPLYDEPOT, 96.0, 100.0),
        _struct(UnitTypeId.BARRACKS, 94.0, 101.0),
    ]
    bot = _bot(structures=structs)
    # Fake Race.Terran without importing if already set.
    bot.enemy_race = MagicMock()
    # Force race via blackboard; update should still see structures.
    scout.enemy_race = "Terran"
    update_scout_from_bot(scout, bot)
    assert scout.enemy_walled is True

    # Vision lost — latch keeps the flag so strategy stays on bane_transition.
    bot.enemy_structures = []
    update_scout_from_bot(scout, bot)
    assert scout.enemy_walled is True


def test_depot_and_rax_with_large_gap_is_not_wall():
    """Pieces both near the ramp but far apart leave a ling-sized hole."""
    structs = [
        _struct(UnitTypeId.SUPPLYDEPOT, 96.0, 106.0),
        _struct(UnitTypeId.BARRACKS, 94.0, 94.0),
    ]
    bot = _bot(structures=structs, ramp_top=(95.0, 100.0))
    visible = {s.type_id.name for s in structs}
    assert _terrane_wall_heuristic(bot, visible) is False


def test_pathing_gap_rejects_incomplete_wall():
    """Open pathing cells across the ramp ⇒ not sealed."""
    structs = [
        _struct(UnitTypeId.SUPPLYDEPOT, 96.0, 100.0),
        _struct(UnitTypeId.BARRACKS, 94.0, 101.0),
    ]
    bot = _bot(structures=structs)
    # Everything pathable and nothing blocks → gap.
    bot.in_pathing_grid = lambda p: True
    visible = {s.type_id.name for s in structs}
    assert _terrane_wall_heuristic(bot, visible) is False


def test_no_strategy_switch_without_wall():
    switcher = make_switcher("ling_rush")
    scout = ScoutBlackboard(enemy_walled=False)
    kernel = TeacherKernel(switcher=switcher, scout=scout)
    world = WorldState(
        minerals=200,
        supply_left=8,
        unit_counts={"DRONE": 16},
        structure_counts={"HATCHERY": 1, "SPAWNINGPOOL": 1},
        game_loop=1000,
    )
    result = kernel.step(world)
    assert result.switched_to is None
    assert result.strategy == "ling_rush"


def test_wall_flag_switches_to_bane():
    switcher = make_switcher("ling_rush")
    scout = ScoutBlackboard(enemy_walled=True, enemy_race="Terran")
    kernel = TeacherKernel(switcher=switcher, scout=scout)
    world = WorldState(
        minerals=200,
        supply_left=8,
        unit_counts={"DRONE": 16},
        structure_counts={"HATCHERY": 1, "SPAWNINGPOOL": 1},
        game_loop=1000,
    )
    result = kernel.step(world)
    assert result.switched_to == "bane_transition"
    assert result.strategy == "bane_transition"
