"""Ranged stutter-step kite: fire → retreat ~3 toward home until CD ~90% done."""

from types import SimpleNamespace
from unittest.mock import MagicMock

from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2

from src.agent.commands import Command, CommandType
from src.runtime.stub_combat_controller import (
    StubCombatController,
    is_ranged_stutter_unit,
    ranged_weapon_ready,
    select_kite_retreat_point,
    unit_near_kite_range,
)


def _roach(*, tag: int, x: float, y: float, weapon_cooldown: float = 0.0):
    u = MagicMock()
    u.tag = tag
    u.type_id = UnitTypeId.ROACH
    u.is_structure = False
    u.is_worker = False
    u.is_light = False
    u.is_armored = True
    u.is_biological = True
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
    u.weapon_cooldown = weapon_cooldown
    u.attack = MagicMock(return_value="atk")
    u.move = MagicMock(return_value="move")
    u.distance_to = lambda other, _p=Point2((x, y)): _p.distance_to(
        other if isinstance(other, Point2) else other.position
    )
    return u


def _ling(*, tag: int, x: float, y: float):
    u = MagicMock()
    u.tag = tag
    u.type_id = UnitTypeId.ZERGLING
    u.is_structure = False
    u.is_worker = False
    u.is_light = True
    u.position = Point2((x, y))
    u.health = 35.0
    u.health_max = 35.0
    u.shield = 0.0
    u.ground_dps = 7.14
    u.ground_range = 0.1
    u.armor = 0.0
    u.armor_upgrade_level = 0
    u.bonus_damage = None
    u.real_speed = 5.82
    u.weapon_cooldown = 0.0
    u.attack = MagicMock(return_value="atk")
    u.move = MagicMock(return_value="move")
    u.distance_to = lambda other, _p=Point2((x, y)): _p.distance_to(
        other if isinstance(other, Point2) else other.position
    )
    return u


def _zealot(*, tag: int, x: float, y: float):
    u = MagicMock()
    u.tag = tag
    u.type_id = UnitTypeId.ZEALOT
    u.is_structure = False
    u.is_worker = False
    u.is_light = False
    u.is_armored = True
    u.position = Point2((x, y))
    u.health = 100.0
    u.health_max = 100.0
    u.shield = 50.0
    u.shield_max = 50.0
    u.ground_dps = 18.0
    u.ground_range = 0.1
    u.armor = 1.0
    u.armor_upgrade_level = 0
    u.bonus_damage = None
    u.real_speed = 3.15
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


def test_roach_is_ranged_stutter_unit_ling_is_not():
    assert is_ranged_stutter_unit(_roach(tag=1, x=0.0, y=0.0)) is True
    assert is_ranged_stutter_unit(_ling(tag=2, x=0.0, y=0.0)) is False


def test_ranged_weapon_ready_at_zero_and_at_90_percent_elapsed():
    roach = _roach(tag=1, x=50.0, y=50.0, weapon_cooldown=0.0)
    assert ranged_weapon_ready(roach, peak_cooldown=20.0) is True

    cooling = _roach(tag=2, x=50.0, y=50.0, weapon_cooldown=18.0)
    assert ranged_weapon_ready(cooling, peak_cooldown=20.0) is False

    almost = _roach(tag=3, x=50.0, y=50.0, weapon_cooldown=2.0)
    assert ranged_weapon_ready(almost, peak_cooldown=20.0) is True


def test_kite_retreat_moves_toward_home_about_three_tiles():
    unit_pos = Point2((50.0, 50.0))
    home = Point2((10.0, 50.0))
    threat = _zealot(tag=99, x=54.0, y=50.0)
    dest = select_kite_retreat_point(unit_pos, home=home, threats=[threat], step=3.0)
    assert dest is not None
    # Toward home (west): x should drop by ~3.
    assert dest.x < unit_pos.x
    assert abs(float(unit_pos.distance_to(dest)) - 3.0) < 0.6


def test_kite_retreat_prefers_more_open_lateral_offset():
    unit_pos = Point2((50.0, 50.0))
    home = Point2((10.0, 50.0))
    # Threats clustered south of the home-axis retreat — north offset is freer.
    threats = [
        _zealot(tag=1, x=47.0, y=47.0),
        _zealot(tag=2, x=47.0, y=46.0),
        _zealot(tag=3, x=48.0, y=47.5),
    ]
    dest = select_kite_retreat_point(
        unit_pos, home=home, threats=threats, step=3.0, lateral=1.5
    )
    assert dest is not None
    assert dest.y > 50.0


def test_unit_near_kite_range():
    roach = _roach(tag=1, x=50.0, y=50.0)
    close = _zealot(tag=2, x=54.0, y=50.0)
    far = _zealot(tag=3, x=80.0, y=50.0)
    assert unit_near_kite_range(roach, [close]) is True
    assert unit_near_kite_range(roach, [far]) is False


def test_controller_roaches_kite_while_cooling_then_attack_when_ready():
    home = Point2((10.0, 50.0))
    # Enough bodies to pass the wave-size gate.
    roaches = [
        _roach(tag=i, x=50.0 + 0.2 * i, y=50.0, weapon_cooldown=16.0)
        for i in range(1, 13)
    ]
    # Seed peak so remaining 16/20 = 80% → not ready (< 90% elapsed).
    ctrl = StubCombatController()
    for r in roaches:
        ctrl._weapon_cd_peak[int(r.tag)] = 20.0
    zealots = [_zealot(tag=100 + i, x=54.0, y=50.0 + 0.3 * i) for i in range(3)]
    bot = _bot(roaches, zealots, home=home)
    cmd = Command(command_type=CommandType.ATTACK, target_pos=Point2((90.0, 50.0)))
    ctrl.apply(bot, cmd)

    for r in roaches:
        r.move.assert_called()
        r.attack.assert_not_called()
        dest = r.move.call_args[0][0]
        assert isinstance(dest, Point2)
        assert dest.x < r.position.x

    # Cooldown nearly finished → shoot again.
    for r in roaches:
        r.weapon_cooldown = 1.5
        r.move.reset_mock()
        r.attack.reset_mock()
    ctrl.apply(bot, cmd)
    assert any(r.attack.called for r in roaches)


def test_stutter_step_skips_buildings_only():
    """L55: chewing a Hatchery alone must not trigger cooldown kite."""
    home = Point2((10.0, 50.0))
    roaches = [
        _roach(tag=i, x=55.0 + 0.2 * i, y=50.0, weapon_cooldown=16.0)
        for i in range(1, 13)
    ]
    ctrl = StubCombatController()
    for r in roaches:
        ctrl._weapon_cd_peak[int(r.tag)] = 20.0
    hatch = MagicMock()
    hatch.tag = 200
    hatch.type_id = UnitTypeId.HATCHERY
    hatch.is_structure = True
    hatch.is_worker = False
    hatch.position = Point2((60.0, 50.0))
    hatch.health = 1500.0
    hatch.health_max = 1500.0
    hatch.shield = 0.0
    hatch.ground_dps = 0.0
    hatch.ground_range = 0.0
    hatch.air_dps = 0.0
    hatch.is_flying = False
    hatch.armor = 1.0
    hatch.armor_upgrade_level = 0
    hatch.bonus_damage = None
    hatch.distance_to = lambda other, _p=Point2((60.0, 50.0)): _p.distance_to(
        other if isinstance(other, Point2) else other.position
    )
    bot = SimpleNamespace(
        units=roaches,
        enemy_units=[],
        enemy_structures=[hatch],
        townhalls=MagicMock(exists=True, first=SimpleNamespace(position=home)),
        start_location=home,
        has_creep=lambda p: True,
        do=MagicMock(),
    )
    cmd = Command(command_type=CommandType.ATTACK, target_pos=Point2((90.0, 50.0)))
    ctrl.apply(bot, cmd)

    # No combatants → no kite; Roaches keep attacking / marching the building.
    for r in roaches:
        assert not r.move.called or r.attack.called
