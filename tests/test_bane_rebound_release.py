"""After ling crush vs Terran: Baneling rebound must leave home (not Roach-only)."""

from types import SimpleNamespace
from unittest.mock import MagicMock

from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2

from src.agent.commands import Command, CommandType
from src.runtime.stub_combat_controller import (
    StubCombatController,
    rebound_has_bane_wave,
    rebound_has_tech_wave,
)


def _ling(*, tag: int, x: float, y: float):
    u = MagicMock()
    u.tag = tag
    u.type_id = UnitTypeId.ZERGLING
    u.is_structure = False
    u.is_worker = False
    u.position = Point2((x, y))
    u.health = 35.0
    u.health_max = 35.0
    u.shield = 0.0
    u.ground_dps = 7.14
    u.ground_range = 0.1
    u.air_dps = 0.0
    u.is_flying = False
    u.armor = 0.0
    u.armor_upgrade_level = 0
    u.bonus_damage = None
    u.weapon_cooldown = 0.0
    u.real_speed = 5.82
    u.attack = MagicMock(return_value="atk")
    u.move = MagicMock(return_value="move")
    u.distance_to = lambda other, _p=Point2((x, y)): _p.distance_to(
        other if isinstance(other, Point2) else other.position
    )
    return u


def _bane(*, tag: int, x: float, y: float):
    u = _ling(tag=tag, x=x, y=y)
    u.type_id = UnitTypeId.BANELING
    u.ground_dps = 20.0
    u.health = 30.0
    u.health_max = 30.0
    return u


def _marine(*, tag: int, x: float, y: float):
    u = MagicMock()
    u.tag = tag
    u.type_id = UnitTypeId.MARINE
    u.is_structure = False
    u.is_worker = False
    u.position = Point2((x, y))
    u.health = 45.0
    u.health_max = 45.0
    u.shield = 0.0
    u.ground_dps = 6.97
    u.ground_range = 5.0
    u.air_dps = 0.0
    u.is_flying = False
    u.armor = 0.0
    u.armor_upgrade_level = 0
    u.bonus_damage = None
    u.distance_to = lambda other, _p=Point2((x, y)): _p.distance_to(
        other if isinstance(other, Point2) else other.position
    )
    return u


def _bot_with_nest(units, enemies, *, home=Point2((10.0, 50.0)), nest=True):
    th = SimpleNamespace(position=home)
    townhalls = MagicMock()
    townhalls.exists = True
    townhalls.first = th
    townhalls.__iter__ = lambda self: iter([th])

    if nest:
        nest_u = MagicMock()
        nest_u.is_ready = True
        nest_u.type_id = UnitTypeId.BANELINGNEST
        ready = MagicMock()
        ready.exists = True
        ready.__iter__ = lambda self: iter([nest_u])
        ready.__len__ = lambda self: 1
        group = MagicMock()
        group.ready = ready
        group.exists = True
        structures = MagicMock(return_value=group)
    else:
        ready = MagicMock()
        ready.exists = False
        ready.__iter__ = lambda self: iter([])
        ready.__len__ = lambda self: 0
        group = MagicMock()
        group.ready = ready
        group.exists = False
        structures = MagicMock(return_value=group)

    return SimpleNamespace(
        units=units,
        workers=[],
        enemy_units=enemies,
        enemy_structures=[],
        townhalls=townhalls,
        start_location=home,
        has_creep=lambda p: True,
        do=MagicMock(),
        structures=structures,
    )


def test_rebound_has_bane_wave_needs_nest_and_army():
    lings = [_ling(tag=i, x=12.0 + 0.2 * i, y=50.0) for i in range(12)]
    bot = _bot_with_nest(lings, [], nest=True)
    assert rebound_has_bane_wave(lings, bot) is True
    bot_no = _bot_with_nest(lings, [], nest=False)
    assert rebound_has_bane_wave(lings, bot_no) is False
    few = lings[:6]
    assert rebound_has_bane_wave(few, bot) is False
    banes = [_bane(tag=100 + i, x=12.0 + 0.2 * i, y=50.0) for i in range(4)]
    assert rebound_has_bane_wave(banes, bot) is True


def test_crushed_without_nest_keeps_lings_home():
    home = Point2((10.0, 50.0))
    lings = [_ling(tag=i, x=12.0 + 0.2 * i, y=50.0) for i in range(14)]
    marines = [_marine(tag=90 + i, x=55.0 + 0.3 * i, y=50.0) for i in range(4)]
    bot = _bot_with_nest(lings, marines, home=home, nest=False)
    ctrl = StubCombatController()
    ctrl.army_crushed = True
    ctrl._holding_for_wave = True
    ctrl._attack_peak_ready = 14
    ctrl._wave_threat_power = 50.0
    cmd = Command(command_type=CommandType.ATTACK, target_pos=Point2((100.0, 50.0)))
    ctrl.apply(bot, cmd)

    assert ctrl._holding_for_wave is True
    assert all(not ling.attack.called for ling in lings)


def test_crushed_with_nest_and_lings_releases_and_attacks():
    """Baneling rebound: nest + 12 lings must clear crush hold (Terran path)."""
    home = Point2((10.0, 50.0))
    lings = [_ling(tag=i, x=12.0 + 0.2 * i, y=50.0) for i in range(14)]
    # Weak visible threat so superior check passes with remembered power low.
    marines = [_marine(tag=90, x=60.0, y=50.0)]
    bot = _bot_with_nest(lings, marines, home=home, nest=True)
    ctrl = StubCombatController()
    ctrl.army_crushed = True
    ctrl._holding_for_wave = True
    ctrl._attack_peak_ready = 14
    ctrl._wave_threat_power = 1.0
    cmd = Command(command_type=CommandType.ATTACK, target_pos=Point2((100.0, 50.0)))
    ctrl.apply(bot, cmd)

    assert ctrl._holding_for_wave is False
    assert ctrl.all_in_active is True
    assert any(ling.attack.called for ling in lings)


def test_tech_wave_is_roach_or_bane():
    lings = [_ling(tag=i, x=12.0 + 0.2 * i, y=50.0) for i in range(12)]
    bot = _bot_with_nest(lings, [], nest=True)
    assert rebound_has_tech_wave(lings, bot) is True
    bot_no = _bot_with_nest(lings, [], nest=False)
    assert rebound_has_tech_wave(lings, bot_no) is False
