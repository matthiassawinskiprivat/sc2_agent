"""Attack focus: units (and bunkers) before other buildings."""

from types import SimpleNamespace
from unittest.mock import MagicMock

from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2

from src.agent.commands import Command, CommandType
from src.runtime.stub_combat_controller import (
    StubCombatController,
    select_attack_target,
    select_squad_focus_target,
)


def _enemy(*, tag: int, type_id, x: float, y: float, structure: bool, health: float = 100.0):
    u = SimpleNamespace(
        tag=tag,
        type_id=type_id,
        position=Point2((x, y)),
        is_structure=structure,
        health=health,
    )
    u.distance_to = lambda other, _p=Point2((x, y)): _p.distance_to(
        other if isinstance(other, Point2) else other.position
    )
    return u


def test_prefers_marine_over_closer_depot():
    marine = _enemy(tag=1, type_id=UnitTypeId.MARINE, x=20, y=20, structure=False)
    depot = _enemy(tag=2, type_id=UnitTypeId.SUPPLYDEPOT, x=11, y=10, structure=True)
    origin = Point2((10.0, 10.0))
    assert select_attack_target([depot, marine], from_pos=origin) is marine


def test_bunker_counts_as_unit_priority_over_closer_depot():
    bunker = _enemy(tag=3, type_id=UnitTypeId.BUNKER, x=20, y=20, structure=True)
    depot = _enemy(tag=4, type_id=UnitTypeId.SUPPLYDEPOT, x=11, y=10, structure=True)
    origin = Point2((10.0, 10.0))
    assert select_attack_target([depot, bunker], from_pos=origin) is bunker


def test_falls_back_to_building_when_no_units():
    barracks = _enemy(tag=5, type_id=UnitTypeId.BARRACKS, x=30, y=30, structure=True)
    depot = _enemy(tag=6, type_id=UnitTypeId.SUPPLYDEPOT, x=12, y=10, structure=True)
    origin = Point2((10.0, 10.0))
    assert select_attack_target([barracks, depot], from_pos=origin) is depot


def test_ignores_closer_egg_for_real_unit():
    egg = _enemy(tag=1, type_id=UnitTypeId.EGG, x=12, y=10, structure=False)
    ling = _enemy(tag=2, type_id=UnitTypeId.ZERGLING, x=20, y=20, structure=False)
    origin = Point2((10.0, 10.0))
    assert select_attack_target([egg, ling], from_pos=origin) is ling


def test_ignores_eggs_when_only_eggs_and_hatch():
    egg = _enemy(tag=1, type_id=UnitTypeId.EGG, x=12, y=10, structure=False)
    hatch = _enemy(tag=2, type_id=UnitTypeId.HATCHERY, x=30, y=30, structure=True)
    origin = Point2((10.0, 10.0))
    assert select_attack_target([egg, hatch], from_pos=origin) is hatch


def test_squad_focus_skips_egg_for_drone():
    ready = [_ling(1, 50.0, 50.0)]
    egg = _enemy(tag=10, type_id=UnitTypeId.EGG, x=55, y=50, structure=False)
    drone = _enemy(tag=11, type_id=UnitTypeId.DRONE, x=58, y=50, structure=False)
    assert select_squad_focus_target([egg, drone], ready) is drone


def _ling(tag: int, x: float = 5.0, y: float = 5.0):
    ling = MagicMock()
    ling.tag = tag
    ling.type_id = UnitTypeId.ZERGLING
    ling.is_structure = False
    ling.is_worker = False
    ling.position = Point2((x, y))
    ling.health = 35.0
    ling.health_max = 35.0
    ling.attack = MagicMock(return_value="atk")
    ling.move = MagicMock(return_value="move")
    ling.distance_to = lambda other, _p=Point2((x, y)): _p.distance_to(
        other if isinstance(other, Point2) else other.position
    )
    return ling


def test_attack_orders_hard_target_unit_not_only_point():
    # Far marine only → hard-target the unit, not a rally point.
    lings = [_ling(99, 5.0, 5.0), _ling(100, 6.0, 5.0)]
    marine = _enemy(tag=1, type_id=UnitTypeId.MARINE, x=40, y=40, structure=False)

    bot = SimpleNamespace(
        units=lings,
        enemy_units=[marine],
        enemy_structures=[],
        townhalls=None,
        start_location=Point2((0.0, 0.0)),
        do=MagicMock(),
    )
    ctrl = StubCombatController()
    cmd = Command(command_type=CommandType.ATTACK, target_pos=Point2((100.0, 100.0)))
    ctrl.apply(bot, cmd)

    bot.do.assert_called()
    for ling in lings:
        ling.attack.assert_called_once_with(marine)


def test_siege_keeps_command_center_as_objective():
    """Townhall is the primary focus; mobiles may only peel a detachment."""
    # Pack on the CC; Marine is a side peel outside weapon/bump range so
    # local-acquire does not pull everyone off the building.
    lings = [_ling(i, 58.0 + 0.2 * i, 50.0) for i in range(1, 9)]
    for ling in lings:
        ling.shield = 0.0
        ling.ground_dps = 7.14
        ling.ground_range = 0.1
        ling.real_speed = 5.82
        ling.armor = 0.0
        ling.armor_upgrade_level = 0
        ling.bonus_damage = None
    # Far side threat — outside combat radius so siege may keep the CC.
    marine = _enemy(tag=1, type_id=UnitTypeId.MARINE, x=30, y=50, structure=False)
    cc = _enemy(tag=2, type_id=UnitTypeId.COMMANDCENTER, x=60, y=50, structure=True)
    cc.health_max = 1500.0
    cc.shield = 0.0
    cc.shield_max = 0.0
    marine.health_max = 45.0
    marine.shield = 0.0
    marine.ground_dps = 6.97
    marine.ground_range = 5.0
    marine.real_speed = 3.15
    marine.armor = 0.0
    marine.armor_upgrade_level = 0
    marine.bonus_damage = None

    bot = SimpleNamespace(
        units=lings,
        enemy_units=[marine],
        enemy_structures=[cc],
        townhalls=None,
        start_location=Point2((0.0, 0.0)),
        do=MagicMock(),
        has_creep=lambda p: True,
    )
    ctrl = StubCombatController()
    cmd = Command(command_type=CommandType.ATTACK, target_pos=Point2((100.0, 100.0)))
    ctrl.apply(bot, cmd)

    assert ctrl._focus_tag == 2
    on_cc = sum(1 for ling in lings if ling.attack.call_args == ((cc,),))
    assert on_cc >= 4
