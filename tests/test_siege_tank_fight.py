"""L49–L52: Siege Tank latch, Overlord speed, vision posts, hold/dive/no-retreat."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2

from src.agent.commands import Command, CommandType
from src.runtime.stub_combat_controller import (
    StubCombatController,
    _TANK_HOLD_MARGIN,
    _TANK_OL_STANDOFF,
    is_sieged_tank,
    list_sieged_tanks,
    should_hold_vs_sieged_tanks,
    sieged_tank_hold_radius,
    tank_vision_ol_posts,
    tanks_unsieged_for_dive,
)
from src.teacher.goals import gaps_from_strategy
from src.teacher.scout import (
    ScoutBlackboard,
    _enemy_has_siege_tank_presence,
    update_scout_from_bot,
)
from src.teacher.strategy import load_strategies
from src.teacher.world_state import WorldState
from tools.analyze_teacher_replay import parse_teacher_intent_event_chat


def _unit(*, tag: int, type_id, x: float, y: float, ground_range: float = 0.1):
    u = MagicMock()
    u.tag = tag
    u.type_id = type_id
    u.is_structure = False
    u.is_worker = False
    u.is_light = True
    u.is_armored = type_id in (
        UnitTypeId.SIEGETANK,
        UnitTypeId.SIEGETANKSIEGED,
    )
    u.is_biological = type_id == UnitTypeId.ZERGLING
    u.is_mechanical = not u.is_biological
    u.position = Point2((x, y))
    u.health = 1000.0
    u.health_max = 1000.0
    u.shield = 0.0
    u.ground_dps = 20.0 if is_sieged_tank(u) or type_id == UnitTypeId.SIEGETANK else 5.0
    u.ground_range = ground_range
    u.air_dps = 0.0
    u.is_flying = False
    u.armor = 1.0
    u.armor_upgrade_level = 0
    u.bonus_damage = None
    u.weapon_cooldown = 0.0
    u.attack = MagicMock(return_value="atk")
    u.move = MagicMock(return_value="move")
    u.distance_to = lambda other, _p=Point2((x, y)): _p.distance_to(
        other if isinstance(other, Point2) else getattr(other, "position", other)
    )
    return u


def _ling(*, tag: int, x: float, y: float):
    return _unit(tag=tag, type_id=UnitTypeId.ZERGLING, x=x, y=y)


def _bane(*, tag: int, x: float, y: float):
    return _unit(tag=tag, type_id=UnitTypeId.BANELING, x=x, y=y)


def _bot(units, enemies, *, home=Point2((10.0, 10.0)), enemy_start=Point2((100.0, 100.0))):
    th = SimpleNamespace(position=home, tag=100)
    townhalls = MagicMock()
    townhalls.exists = True
    townhalls.first = th
    townhalls.__iter__ = lambda self: iter([th])
    return SimpleNamespace(
        do=MagicMock(),
        start_location=home,
        enemy_start_locations=[enemy_start],
        townhalls=townhalls,
        units=units,
        enemy_units=list(enemies),
        enemy_structures=[],
        has_creep=lambda p: True,
        game_info=SimpleNamespace(map_ramps=[]),
        unit_tags_received_action=set(),
        kernel=SimpleNamespace(
            scout=ScoutBlackboard(enemy_siege_tanks=True)
        ),
    )


def test_scout_latches_siege_tanks():
    assert _enemy_has_siege_tank_presence({"SIEGETANK": 1})
    assert _enemy_has_siege_tank_presence({"SIEGETANKSIEGED": 2})
    assert not _enemy_has_siege_tank_presence({"MARINE": 4})

    scout = ScoutBlackboard()
    tank = MagicMock()
    tank.type_id = UnitTypeId.SIEGETANKSIEGED
    tank.is_structure = False
    tank.is_flying = False
    bot = SimpleNamespace(
        enemy_race=None,
        enemy_structures=[],
        enemy_units=[tank],
        units=[],
        start_location=Point2((10.0, 10.0)),
        enemy_start_locations=[Point2((100.0, 100.0))],
    )
    update_scout_from_bot(scout, bot)
    assert scout.enemy_siege_tanks is True


def test_overlord_speed_priority_vs_siege_tanks():
    goals = load_strategies()["bane_transition"].goals
    world = WorldState(
        minerals=200,
        vespene=100,
        larva=2,
        supply_left=20,
        unit_counts={"DRONE": 20, "ZERGLING": 40},
        structure_counts={
            "HATCHERY": 2,
            "LAIR": 1,
            "SPAWNINGPOOL": 1,
            "BANELINGNEST": 1,
            "EXTRACTOR": 2,
        },
        townhall_count=2,
        enemy_siege_tanks=True,
    )
    gaps = gaps_from_strategy(world, goals)
    research = [
        g
        for g in gaps
        if g.kind == "RESEARCH" and g.upgrade == "OVERLORDSPEED"
    ]
    assert research, "expected OVERLORDSPEED when tanks latched"
    # Tank-gated goal is priority 13; generic is 15 — planner should prefer 13.
    tank_goal = next(
        g for g in goals if getattr(g, "id", None) == "overlord_speed_vs_tanks"
    )
    generic = next(g for g in goals if getattr(g, "id", None) == "overlord_speed")
    assert int(tank_goal.priority) < int(generic.priority)


def test_tank_vision_ol_posts_outside_aa():
    center = Point2((80.0, 80.0))
    posts = tank_vision_ol_posts(center, facing_from=Point2((10.0, 10.0)))
    assert len(posts) >= 3
    for p in posts:
        d = float(p.distance_to(center))
        assert abs(d - _TANK_OL_STANDOFF) < 0.2
        # Marine AA is 5 — standoff 12 keeps OLs outside bio range from centroid.
        assert d > 5.0 + 2.0


def test_keep_overlords_on_tank_army_posts():
    from src.teacher.executor import TeacherExecutor

    class _UnitsStub:
        def __init__(self, units):
            self._units = list(units)

        def __iter__(self):
            return iter(self._units)

        def __call__(self, tid):
            return [u for u in self._units if getattr(u, "type_id", None) == tid]

    tank = _unit(
        tag=50,
        type_id=UnitTypeId.SIEGETANKSIEGED,
        x=80.0,
        y=80.0,
        ground_range=13.0,
    )
    ols = []
    for i in range(3):
        ol = MagicMock()
        ol.tag = 10 + i
        ol.type_id = UnitTypeId.OVERLORD
        ol.position = Point2((20.0 + i, 20.0))
        ol.move = MagicMock(return_value="move")
        ol.distance_to = lambda other, _p=ol.position: float(
            _p.distance_to(
                other if isinstance(other, Point2) else other.position
            )
        )
        ols.append(ol)

    bot = SimpleNamespace(
        units=_UnitsStub(ols + [_ling(tag=1, x=40.0, y=40.0)]),
        enemy_units=[tank],
        enemy_structures=[],
        start_location=Point2((10.0, 10.0)),
        do=MagicMock(),
        kernel=SimpleNamespace(scout=ScoutBlackboard(enemy_siege_tanks=True)),
    )
    # Evade path needs pathing helpers absent → None; posts still apply.
    bot.is_pathable = lambda p: True
    bot.game_info = SimpleNamespace(pathing_grid=None)

    ex = TeacherExecutor()
    ex._ol_natural_tag = int(ols[0].tag)
    ex._keep_overlords_on_tank_army(bot)
    # Non-natural OLs should move toward the tank ring.
    assert ols[1].move.called or bot.do.called
    assert ols[2].move.called or bot.do.called


def test_hold_outside_sieged_tank_range():
    home = Point2((10.0, 10.0))
    target = Point2((100.0, 100.0))
    tank = _unit(
        tag=90,
        type_id=UnitTypeId.SIEGETANKSIEGED,
        x=80.0,
        y=80.0,
        ground_range=13.0,
    )
    # Pack starts inside sieged range — must pull out.
    army = [
        _ling(tag=i, x=78.0 + 0.3 * i, y=78.0) for i in range(1, 9)
    ] + [_bane(tag=20, x=77.0, y=79.0)]
    bot = _bot(army, [tank], home=home, enemy_start=target)
    ctrl = StubCombatController()
    ctrl.apply(
        bot,
        Command(
            command_type=CommandType.ATTACK,
            target_pos=target,
            engage_army=True,
        ),
    )
    assert ctrl._tank_holding is True
    assert ctrl._tank_dive_committed is False
    hold_r = sieged_tank_hold_radius([tank])
    assert hold_r >= 13.0 + _TANK_HOLD_MARGIN - 0.1
    moved = 0
    for u in army:
        if u.move.called:
            dest = u.move.call_args[0][0]
            assert float(Point2((dest.x, dest.y)).distance_to(tank.position)) >= (
                hold_r - 0.6
            )
            moved += 1
        assert not u.attack.called, "must not dive into sieged splash"
    assert moved >= 5


def test_dive_when_tanks_unsiege():
    home = Point2((10.0, 10.0))
    target = Point2((100.0, 100.0))
    sieged = _unit(
        tag=90,
        type_id=UnitTypeId.SIEGETANKSIEGED,
        x=80.0,
        y=80.0,
        ground_range=13.0,
    )
    army = [_ling(tag=i, x=65.0 + i, y=65.0) for i in range(1, 13)]
    bot = _bot(army, [sieged], home=home, enemy_start=target)
    ctrl = StubCombatController()
    ctrl.apply(
        bot,
        Command(
            command_type=CommandType.ATTACK,
            target_pos=target,
            engage_army=True,
        ),
    )
    assert ctrl._tank_holding is True

    # Unsiege: same tag, mobile type.
    mobile = _unit(
        tag=90,
        type_id=UnitTypeId.SIEGETANK,
        x=80.0,
        y=80.0,
        ground_range=7.0,
    )
    for u in army:
        u.move.reset_mock()
        u.attack.reset_mock()
    bot.enemy_units = [mobile]
    bot.units = army
    ctrl.apply(
        bot,
        Command(
            command_type=CommandType.ATTACK,
            target_pos=target,
            engage_army=True,
        ),
    )
    assert tanks_unsieged_for_dive([mobile])
    assert ctrl._tank_dive_committed is True
    assert ctrl._all_in is True
    assert any(u.attack.called for u in army)


def test_tank_dive_no_retreat_once_committed():
    home = Point2((10.0, 10.0))
    target = Point2((100.0, 100.0))
    tank = _unit(
        tag=90,
        type_id=UnitTypeId.SIEGETANK,
        x=80.0,
        y=80.0,
        ground_range=7.0,
    )
    # Thin leftover after a "wave" — fragile path would normally peel.
    army = [_ling(tag=i, x=78.0 + i, y=78.0) for i in range(1, 4)]
    bot = _bot(army, [tank], home=home, enemy_start=target)
    ctrl = StubCombatController()
    ctrl._tank_dive_committed = True
    ctrl._all_in = True
    ctrl._attack_peak_ready = 40
    ctrl.apply(
        bot,
        Command(
            command_type=CommandType.ATTACK,
            target_pos=target,
            engage_army=True,
        ),
    )
    assert ctrl._tank_dive_committed is True
    assert ctrl._all_in is True
    assert ctrl._fragile_disengaging is False
    # Must keep attacking the tank ball — not flee home.
    assert any(u.attack.called for u in army)
    for u in army:
        if u.move.called:
            dest = u.move.call_args[0][0]
            assert float(Point2((dest.x, dest.y)).distance_to(home)) > 20.0


def test_should_hold_helpers():
    sieged = _unit(
        tag=1, type_id=UnitTypeId.SIEGETANKSIEGED, x=0, y=0, ground_range=13
    )
    mobile = _unit(tag=2, type_id=UnitTypeId.SIEGETANK, x=0, y=0, ground_range=7)
    assert list_sieged_tanks([sieged, mobile]) == [sieged]
    assert should_hold_vs_sieged_tanks([sieged])
    assert not should_hold_vs_sieged_tanks([sieged], dive_committed=True)
    assert not should_hold_vs_sieged_tanks([mobile])
    assert tanks_unsieged_for_dive([mobile])
    assert not tanks_unsieged_for_dive([sieged, mobile])


def test_siege_tank_intent_chat_parses():
    parsed = parse_teacher_intent_event_chat(
        "siege tanks → Overlord speed + hold ring / dive unsiege"
    )
    assert parsed is not None
    assert parsed["event"] == "enemy_siege_tanks"
