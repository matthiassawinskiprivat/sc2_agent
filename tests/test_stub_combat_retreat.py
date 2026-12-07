"""Soft retreat: leave under 20% HP, rejoin above 90% on own creep."""

from types import SimpleNamespace
from unittest.mock import MagicMock

from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2

from src.agent.commands import Command, CommandType
from src.runtime.stub_combat_controller import (
    REJOIN_HP_FRAC,
    RETREAT_HP_FRAC,
    StubCombatController,
    select_creep_retreat_point,
    unit_health_frac,
)


def _ling(*, tag: int, health: float, health_max: float = 35.0, x: float = 50.0, y: float = 50.0):
    u = MagicMock()
    u.tag = tag
    u.type_id = UnitTypeId.ZERGLING
    u.is_structure = False
    u.is_worker = False
    u.position = Point2((x, y))
    u.health = health
    u.health_max = health_max
    u.shield = 0.0
    u.ground_dps = 7.14
    u.ground_range = 0.1
    u.armor = 0.0
    u.armor_upgrade_level = 0
    u.bonus_damage = None
    u.attack = MagicMock(return_value="atk")
    u.move = MagicMock(return_value="move")
    return u


def _marine(*, tag: int = 9, x: float = 55.0, y: float = 50.0):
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
    u.armor = 0.0
    u.armor_upgrade_level = 0
    u.bonus_damage = None
    u.distance_to = lambda other: 5.0
    return u


def _bot(units, *, home=Point2((10.0, 10.0)), enemies=None):
    th = SimpleNamespace(position=home)
    townhalls = MagicMock()
    townhalls.exists = True
    townhalls.first = th
    return SimpleNamespace(
        units=units,
        enemy_units=enemies or [],
        enemy_structures=[],
        townhalls=townhalls,
        start_location=home,
        has_creep=lambda p: Point2((float(p.x), float(p.y))).distance_to(home) <= 8.0,
        do=MagicMock(),
    )


def test_health_frac():
    u = SimpleNamespace(health=7.0, health_max=35.0)
    assert abs(unit_health_frac(u) - 0.2) < 1e-6


def test_retreat_point_prefers_hatch_on_creep():
    home = Point2((10.0, 10.0))
    bot = _bot([], home=home)
    assert select_creep_retreat_point(bot, Point2((50.0, 50.0))) == home


def test_low_hp_unit_retreats_instead_of_attacking():
    ling = _ling(tag=1, health=35.0 * RETREAT_HP_FRAC - 0.1)
    marine = _marine()

    bot = _bot([ling], enemies=[marine])
    ctrl = StubCombatController()
    cmd = Command(command_type=CommandType.ATTACK, target_pos=Point2((100.0, 100.0)))
    ctrl.apply(bot, cmd)

    assert 1 in ctrl._retreating_tags
    ling.move.assert_called()
    ling.attack.assert_not_called()
    # Move toward home / creep.
    dest = ling.move.call_args[0][0]
    assert dest.distance_to(Point2((10.0, 10.0))) < 1.0


def test_retreating_unit_rejoins_above_90_percent():
    # Enough healthy lings for fight-power advantage vs one marine after rejoin.
    healed = _ling(tag=1, health=35.0 * REJOIN_HP_FRAC + 0.5)
    mates = [_ling(tag=i, health=35.0, x=50.0 + 0.2 * i, y=50.0) for i in range(2, 9)]
    marine = _marine()

    bot = _bot([healed, *mates], enemies=[marine])
    ctrl = StubCombatController()
    ctrl._retreating_tags.add(1)
    cmd = Command(command_type=CommandType.ATTACK, target_pos=Point2((100.0, 100.0)))
    ctrl.apply(bot, cmd)

    assert 1 not in ctrl._retreating_tags
    healed.attack.assert_called_once_with(marine)
    for mate in mates:
        mate.attack.assert_called_once_with(marine)


def test_mid_hp_while_retreating_stays_on_creep():
    """Hysteresis: 50% HP still retreats until >90%."""
    ling = _ling(tag=1, health=17.5)  # 50%
    bot = _bot([ling], enemies=[])
    ctrl = StubCombatController()
    ctrl._retreating_tags.add(1)
    cmd = Command(command_type=CommandType.ATTACK, target_pos=Point2((100.0, 100.0)))
    ctrl.apply(bot, cmd)

    assert 1 in ctrl._retreating_tags
    ling.move.assert_called()
    ling.attack.assert_not_called()
