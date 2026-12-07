"""Mixed army: fragile lings peel while Roaches keep fighting Hellions."""

from types import SimpleNamespace
from unittest.mock import MagicMock

from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2

from src.agent.commands import Command, CommandType
from src.runtime.stub_combat_controller import (
    StubCombatController,
    fragile_units_should_join,
    has_local_advantage,
    split_ready_by_role,
)


def _ling(*, tag: int, x: float, y: float, real_speed: float = 4.13):
    u = MagicMock()
    u.tag = tag
    u.type_id = UnitTypeId.ZERGLING
    u.is_structure = False
    u.is_worker = False
    u.is_light = True
    u.is_armored = False
    u.is_biological = True
    u.is_mechanical = False
    u.position = Point2((x, y))
    u.health = 35.0
    u.health_max = 35.0
    u.shield = 0.0
    u.ground_dps = 7.14
    u.ground_range = 0.1
    u.armor = 0.0
    u.armor_upgrade_level = 0
    u.bonus_damage = None
    u.real_speed = real_speed
    u.movement_speed = 4.13
    u.attack = MagicMock(return_value="atk")
    u.move = MagicMock(return_value="move")
    u.distance_to = lambda other, _p=Point2((x, y)): _p.distance_to(
        other if isinstance(other, Point2) else other.position
    )
    return u


def _roach(*, tag: int, x: float, y: float):
    u = MagicMock()
    u.tag = tag
    u.type_id = UnitTypeId.ROACH
    u.is_structure = False
    u.is_worker = False
    u.is_light = False
    u.is_armored = True
    u.is_biological = True
    u.is_mechanical = False
    u.position = Point2((x, y))
    u.health = 145.0
    u.health_max = 145.0
    u.shield = 0.0
    u.ground_dps = 11.2
    u.ground_range = 4.0
    u.armor = 1.0
    u.armor_upgrade_level = 0
    u.bonus_damage = None
    u.real_speed = 3.15
    u.movement_speed = 3.15
    u.attack = MagicMock(return_value="atk")
    u.move = MagicMock(return_value="move")
    u.distance_to = lambda other, _p=Point2((x, y)): _p.distance_to(
        other if isinstance(other, Point2) else other.position
    )
    return u


def _hellion(*, tag: int, x: float, y: float):
    u = MagicMock()
    u.tag = tag
    u.type_id = UnitTypeId.HELLION
    u.is_structure = False
    u.is_worker = False
    u.is_light = True
    u.is_armored = False
    u.is_biological = False
    u.is_mechanical = True
    u.position = Point2((x, y))
    u.health = 90.0
    u.health_max = 90.0
    u.shield = 0.0
    u.ground_dps = 4.48
    u.ground_range = 5.0
    u.armor = 0.0
    u.armor_upgrade_level = 0
    u.bonus_damage = (5, "Light")
    u.real_speed = 5.95
    u.movement_speed = 5.95
    u.distance_to = lambda other, _p=Point2((x, y)): _p.distance_to(
        other if isinstance(other, Point2) else other.position
    )
    return u


def _stalker(*, tag: int, x: float, y: float):
    u = MagicMock()
    u.tag = tag
    u.type_id = UnitTypeId.STALKER
    u.is_structure = False
    u.is_worker = False
    u.is_light = False
    u.is_armored = True
    u.is_biological = False
    u.is_mechanical = True
    u.position = Point2((x, y))
    u.health = 80.0
    u.health_max = 80.0
    u.shield = 80.0
    u.shield_max = 80.0
    u.ground_dps = 9.7
    u.ground_range = 6.0
    u.armor = 1.0
    u.armor_upgrade_level = 0
    u.bonus_damage = None
    u.real_speed = 2.95
    u.movement_speed = 2.95
    u.distance_to = lambda other, _p=Point2((x, y)): _p.distance_to(
        other if isinstance(other, Point2) else other.position
    )
    return u


def _bot(units, enemies, home=Point2((10.0, 10.0))):
    th = SimpleNamespace(position=home)
    townhalls = MagicMock()
    townhalls.exists = True
    townhalls.first = th
    return SimpleNamespace(
        units=units,
        enemy_units=enemies,
        enemy_structures=[],
        townhalls=townhalls,
        start_location=home,
        has_creep=lambda p: True,
        do=MagicMock(),
    )


def test_split_ready_by_role():
    lings = [_ling(tag=1, x=50.0, y=50.0)]
    roaches = [_roach(tag=2, x=51.0, y=50.0)]
    anchors, fragile = split_ready_by_role(lings + roaches)
    assert anchors == roaches
    assert fragile == lings


def test_fragile_sit_out_when_outsped_even_if_anchors_win():
    lings = [_ling(tag=i, x=50.0 + 0.2 * i, y=50.0, real_speed=4.13) for i in range(1, 5)]
    roaches = [_roach(tag=10 + i, x=52.0 + 0.2 * i, y=50.0) for i in range(4)]
    hellions = [_hellion(tag=90, x=55.0, y=50.0), _hellion(tag=91, x=56.0, y=50.0)]
    assert has_local_advantage(roaches, hellions) is True
    assert fragile_units_should_join(lings, roaches, hellions) is False


def test_roaches_attack_while_lings_peel_vs_hellions():
    lings = [_ling(tag=i, x=50.0 + 0.2 * i, y=50.0, real_speed=4.13) for i in range(1, 5)]
    roaches = [_roach(tag=10 + i, x=52.0 + 0.2 * i, y=50.0) for i in range(4)]
    hellions = [_hellion(tag=90, x=55.0, y=50.0), _hellion(tag=91, x=56.0, y=50.0)]
    bot = _bot(lings + roaches, hellions)
    ctrl = StubCombatController()
    cmd = Command(command_type=CommandType.ATTACK, target_pos=Point2((100.0, 100.0)))
    ctrl.apply(bot, cmd)

    for r in roaches:
        r.attack.assert_called()
        r.move.assert_not_called()
    for ling in lings:
        ling.attack.assert_not_called()
        ling.move.assert_called()


def test_speed_lings_can_join_roach_fight_vs_hellions():
    """Metabolic Boost lings keep up → may join when the combined fight is good."""
    lings = [
        _ling(tag=i, x=50.0 + 0.2 * i, y=50.0, real_speed=5.82) for i in range(1, 7)
    ]
    roaches = [_roach(tag=10 + i, x=52.0 + 0.2 * i, y=50.0) for i in range(3)]
    hellions = [_hellion(tag=90, x=55.0, y=50.0)]
    # Speed lings alone or combined should be allowed to join.
    assert fragile_units_should_join(lings, roaches, hellions) is True


def test_leftover_lings_ride_roach_wave_vs_stalkers():
    """Rebound: leftover timing Lings attack with Roaches, not as a separate tip."""
    lings = [
        _ling(tag=i, x=50.0 + 0.2 * i, y=50.0, real_speed=5.82) for i in range(1, 4)
    ]
    roaches = [_roach(tag=10 + i, x=52.0 + 0.2 * i, y=50.0) for i in range(8)]
    stalkers = [
        _stalker(tag=90 + i, x=58.0 + 0.3 * i, y=50.0) for i in range(3)
    ]
    assert fragile_units_should_join(lings, roaches, stalkers) is True

    bot = _bot(lings + roaches, stalkers)
    ctrl = StubCombatController()
    cmd = Command(command_type=CommandType.ATTACK, target_pos=Point2((100.0, 100.0)))
    ctrl.apply(bot, cmd)

    for r in roaches:
        r.attack.assert_called()
    for ling in lings:
        ling.attack.assert_called()
        ling.move.assert_not_called()
