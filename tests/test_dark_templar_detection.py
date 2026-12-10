"""L43: cloak/burrow latch → Overseers (1/5) with army + Overlord speed."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

from sc2.ids.ability_id import AbilityId
from sc2.ids.unit_typeid import UnitTypeId
from sc2.ids.upgrade_id import UpgradeId
from sc2.position import Point2

from src.teacher.composition import overseer_target_vs_cloak
from src.teacher.goals import gaps_from_strategy
from src.teacher.scout import (
    ScoutBlackboard,
    _enemy_has_dark_templar_presence,
    update_scout_from_bot,
)
from src.teacher.strategy import load_strategies
from src.teacher.world_state import WorldState
from tools.analyze_teacher_replay import parse_teacher_intent_event_chat


def test_scout_latches_dark_templar_from_unit_and_shrine():
    assert _enemy_has_dark_templar_presence(
        set(), {"DARKTEMPLAR": 1}
    )
    assert _enemy_has_dark_templar_presence({"DARKSHRINE"}, {})
    assert not _enemy_has_dark_templar_presence(set(), {"ZEALOT": 2})

    scout = ScoutBlackboard()
    dt = MagicMock()
    dt.type_id = UnitTypeId.DARKTEMPLAR
    dt.is_structure = False
    dt.is_flying = False
    dt.is_burrowed = False
    dt.is_cloaked = False
    dt.tag = 1
    bot = SimpleNamespace(
        enemy_race=None,
        enemy_structures=[],
        enemy_units=[dt],
        units=[],
        start_location=Point2((10.0, 10.0)),
        enemy_start_locations=[Point2((100.0, 100.0))],
    )
    update_scout_from_bot(scout, bot)
    assert scout.enemy_dark_templar is True
    assert scout.enemy_cloak is True
    assert int(scout.enemy_cloaked_count) >= 1


def test_scout_latches_cloak_from_burrowed_and_lurker_den():
    scout = ScoutBlackboard()
    burrowed = MagicMock()
    burrowed.type_id = UnitTypeId.ROACHBURROWED
    burrowed.is_structure = False
    burrowed.is_flying = False
    burrowed.is_burrowed = True
    burrowed.is_cloaked = False
    burrowed.tag = 11
    bot = SimpleNamespace(
        enemy_race=None,
        enemy_structures=[],
        enemy_units=[burrowed],
        units=[],
        start_location=Point2((10.0, 10.0)),
        enemy_start_locations=[Point2((100.0, 100.0))],
    )
    update_scout_from_bot(scout, bot)
    assert scout.enemy_cloak is True
    assert scout.enemy_dark_templar is False
    assert int(scout.enemy_cloaked_count) >= 1

    scout2 = ScoutBlackboard()
    den = MagicMock()
    den.type_id = UnitTypeId.LURKERDENMP
    den.is_structure = True
    bot2 = SimpleNamespace(
        enemy_race=None,
        enemy_structures=[den],
        enemy_units=[],
        units=[],
        start_location=Point2((10.0, 10.0)),
        enemy_start_locations=[Point2((100.0, 100.0))],
    )
    update_scout_from_bot(scout2, bot2)
    assert scout2.enemy_cloak is True
    assert int(scout2.enemy_cloaked_count) >= 1


def test_overseer_scales_one_per_five_cloaked():
    assert overseer_target_vs_cloak(0, enemy_cloak=True) == 1
    assert overseer_target_vs_cloak(1, enemy_cloak=True) == 1
    assert overseer_target_vs_cloak(5, enemy_cloak=True) == 1
    assert overseer_target_vs_cloak(6, enemy_cloak=True) == 2
    assert overseer_target_vs_cloak(10, enemy_cloak=True) == 2
    assert overseer_target_vs_cloak(11, enemy_cloak=True) == 3
    assert overseer_target_vs_cloak(0, enemy_cloak=False) == 0

    goals = load_strategies()["roach_transition"].goals
    world = WorldState(
        minerals=400,
        vespene=400,
        larva=4,
        supply_left=30,
        unit_counts={"DRONE": 20, "OVERLORD": 6, "ROACH": 12},
        structure_counts={
            "HATCHERY": 1,
            "LAIR": 1,
            "SPAWNINGPOOL": 1,
            "ROACHWARREN": 1,
            "EXTRACTOR": 2,
        },
        townhall_count=2,
        enemy_cloak=True,
        enemy_cloaked_count=11,
    )
    gaps = gaps_from_strategy(world, goals)
    overs = [
        g
        for g in gaps
        if g.kind == "MORPH" and g.unit == "OVERSEER"
    ]
    assert overs, "expected OVERSEER morph gap when cloak latched"
    assert overs[0].deficit >= 3


def test_overseer_gap_when_dt_latched():
    goals = load_strategies()["roach_transition"].goals
    world = WorldState(
        minerals=200,
        vespene=100,
        larva=2,
        supply_left=20,
        unit_counts={"DRONE": 20, "OVERLORD": 3, "ROACH": 12},
        structure_counts={
            "HATCHERY": 1,
            "LAIR": 1,
            "SPAWNINGPOOL": 1,
            "ROACHWARREN": 1,
            "EXTRACTOR": 2,
        },
        townhall_count=2,
        enemy_dark_templar=True,
        enemy_cloak=True,
        enemy_cloaked_count=1,
    )
    gaps = gaps_from_strategy(world, goals)
    overs = [
        g
        for g in gaps
        if g.kind == "MORPH" and g.unit == "OVERSEER"
    ]
    assert overs, "expected OVERSEER morph gap when DT latched"
    assert overs[0].deficit >= 1


def test_overseer_gap_skipped_without_dt():
    goals = load_strategies()["roach_transition"].goals
    world = WorldState(
        minerals=200,
        vespene=100,
        larva=2,
        supply_left=20,
        unit_counts={"DRONE": 20, "OVERLORD": 3, "ROACH": 12},
        structure_counts={
            "HATCHERY": 1,
            "LAIR": 1,
            "SPAWNINGPOOL": 1,
            "ROACHWARREN": 1,
            "EXTRACTOR": 2,
        },
        townhall_count=2,
        enemy_dark_templar=False,
        enemy_cloak=False,
    )
    gaps = gaps_from_strategy(world, goals)
    assert not any(g.unit == "OVERSEER" for g in gaps)


def test_overlord_speed_gap_after_lair():
    goals = load_strategies()["roach_transition"].goals
    world = WorldState(
        minerals=200,
        vespene=100,
        larva=2,
        supply_left=20,
        unit_counts={"DRONE": 20, "ROACH": 20},
        structure_counts={
            "HATCHERY": 1,
            "LAIR": 1,
            "SPAWNINGPOOL": 1,
            "ROACHWARREN": 1,
            "EXTRACTOR": 2,
        },
        townhall_count=2,
    )
    gaps = gaps_from_strategy(world, goals)
    research = [
        g
        for g in gaps
        if g.kind == "RESEARCH" and g.upgrade == "OVERLORDSPEED"
    ]
    assert research, "expected OVERLORDSPEED research gap after Lair"


class _UnitsStub:
    """Callable + iterable stand-in for ``bot.units`` / ``bot.units(Type)``."""

    def __init__(self, units):
        self._units = list(units)

    def __iter__(self):
        return iter(self._units)

    def __call__(self, tid):
        return [u for u in self._units if getattr(u, "type_id", None) == tid]


def test_morph_overseer_from_overlord():
    import asyncio

    from src.teacher.executor import TeacherExecutor

    ol = MagicMock()
    ol.tag = 7
    ol.type_id = UnitTypeId.OVERLORD
    ol.position = Point2((12.0, 12.0))
    ol.configure_mock(**{"return_value": "morph"})
    # Unit.__call__(AbilityId) path used by the executor.
    ol.side_effect = None

    def _ol_call(ability):
        return ("morph", ability)

    ol.side_effect = _ol_call

    lair = SimpleNamespace(type_id=UnitTypeId.LAIR, is_ready=True)

    bot = SimpleNamespace(
        minerals=100,
        vespene=100,
        units=_UnitsStub([ol]),
        structures=[lair],
        do=MagicMock(),
    )

    ex = TeacherExecutor()
    asyncio.run(ex._morph_overseers(bot, 1))
    bot.do.assert_called()
    issued = bot.do.call_args[0][0]
    assert issued[0] == "morph"
    assert issued[1] == AbilityId.MORPH_OVERSEER


def test_keep_overseers_with_army_centroid():
    from src.teacher.executor import TeacherExecutor

    ov = MagicMock()
    ov.tag = 9
    ov.type_id = UnitTypeId.OVERSEER
    ov.position = Point2((10.0, 10.0))
    ov.move = MagicMock(return_value="move")
    ov.distance_to = lambda other: 50.0

    roach = MagicMock()
    roach.tag = 1
    roach.type_id = UnitTypeId.ROACH
    roach.is_structure = False
    roach.is_worker = False
    roach.position = Point2((60.0, 60.0))

    bot = SimpleNamespace(
        units=_UnitsStub([ov, roach]),
        enemy_units=[],
        enemy_structures=[],
        start_location=Point2((10.0, 10.0)),
        enemy_start_locations=[Point2((100.0, 100.0))],
        townhalls=[SimpleNamespace(position=Point2((10.0, 10.0)))],
        game_info=SimpleNamespace(map_ramps=[]),
        do=MagicMock(),
    )

    ex = TeacherExecutor()
    ex._keep_overseers_with_army(bot)
    bot.do.assert_called()
    dest = ov.move.call_args[0][0]
    # Slightly behind army toward home — still near the pack.
    assert float(Point2((dest.x, dest.y)).distance_to(Point2((60.0, 60.0)))) <= 5.0


def test_overseer_follow_stays_outside_aa():
    """L43: follow point clears Marine AA while staying near the army."""
    from src.teacher.scout import overseer_army_follow_point

    army = Point2((50.0, 50.0))
    home = Point2((10.0, 10.0))
    marine = MagicMock()
    marine.position = Point2((52.0, 50.0))  # on the army
    marine.air_range = 5.0
    marine.air_dps = 6.0
    marine.is_flying = False
    marine.is_structure = False
    marine.type_id = UnitTypeId.MARINE

    dest = overseer_army_follow_point(
        army, home=home, hostiles=[marine], margin=2.5
    )
    # Outside Marine range + margin from the Marine.
    assert float(dest.distance_to(marine.position)) >= 5.0 + 2.5 - 0.1
    # Still with the army (follow radius 8).
    assert float(dest.distance_to(army)) <= 8.0 + 0.1


def test_dt_intent_chat_parses():
    parsed = parse_teacher_intent_event_chat("DT spotted → Overseer")
    assert parsed is not None
    assert parsed["event"] == "enemy_dark_templar"


def test_cloak_burrow_intent_chat_parses():
    parsed = parse_teacher_intent_event_chat(
        "cloak/burrow spotted → Overseer (cloaked≈6)"
    )
    assert parsed is not None
    assert parsed["event"] == "enemy_cloak"
