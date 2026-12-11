"""L57: finish a revealed lifted / flying last enemy structure."""

from types import SimpleNamespace
from unittest.mock import MagicMock

from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2

from src.agent.commands import Command, CommandType
from src.runtime.stub_combat_controller import StubCombatController


def _roach(*, tag: int, x: float, y: float):
    u = MagicMock()
    u.tag = tag
    u.type_id = UnitTypeId.ROACH
    u.is_structure = False
    u.is_worker = False
    u.position = Point2((x, y))
    u.health = 145.0
    u.health_max = 145.0
    u.ground_dps = 11.2
    u.ground_range = 4.0
    u.air_dps = 0.0
    u.can_attack_air = False
    u.is_flying = False
    u.attack = MagicMock(return_value="atk")
    u.move = MagicMock(return_value="move")
    u.distance_to = lambda other, _p=Point2((x, y)): _p.distance_to(
        other if isinstance(other, Point2) else other.position
    )
    return u


def _queen(*, tag: int, x: float, y: float):
    u = MagicMock()
    u.tag = tag
    u.type_id = UnitTypeId.QUEEN
    u.is_structure = False
    u.is_worker = False
    u.position = Point2((x, y))
    u.health = 175.0
    u.health_max = 175.0
    u.ground_dps = 9.8
    u.air_dps = 9.8
    u.can_attack_air = True
    u.is_flying = False
    u.attack = MagicMock(return_value="atk")
    u.move = MagicMock(return_value="move")
    u.distance_to = lambda other, _p=Point2((x, y)): _p.distance_to(
        other if isinstance(other, Point2) else other.position
    )
    return u


def _building(type_id, *, tag: int, x: float, y: float, flying: bool = False):
    u = MagicMock()
    u.tag = tag
    u.type_id = type_id
    u.is_structure = True
    u.is_worker = False
    u.position = Point2((x, y))
    u.health = 1500.0
    u.health_max = 1500.0
    u.ground_dps = 0.0
    u.air_dps = 0.0
    u.is_flying = flying
    u.distance_to = lambda other, _p=Point2((x, y)): _p.distance_to(
        other if isinstance(other, Point2) else other.position
    )
    return u


def _bot(units, structures, *, home=Point2((10.0, 50.0))):
    th = SimpleNamespace(position=home)
    townhalls = MagicMock()
    townhalls.exists = True
    townhalls.first = th
    townhalls.__iter__ = lambda self: iter([th])
    return SimpleNamespace(
        units=units,
        enemy_units=[],
        enemy_structures=structures,
        townhalls=townhalls,
        start_location=home,
        enemy_start_locations=[Point2((100.0, 50.0))],
        has_creep=lambda p: True,
        do=MagicMock(),
    )


def _attack_targets(unit):
    return [call.args[0] for call in unit.attack.call_args_list]


def test_lifted_building_counts_as_known_for_mop():
    """L24/L57: a lifted structure still blocks empty-pad mop search."""
    pack = [_roach(tag=i, x=55.0, y=50.0) for i in range(1, 5)]
    lifted = _building(
        UnitTypeId.COMMANDCENTERFLYING, tag=90, x=80.0, y=50.0, flying=True
    )
    ctrl = StubCombatController()
    known = ctrl._visible_enemy_buildings([lifted], pack)
    assert lifted in known


def test_queens_attack_last_lifted_building():
    """L57: Queens chase the last revealed flying structure."""
    roaches = [_roach(tag=i, x=55.0 + 0.2 * i, y=50.0) for i in range(1, 7)]
    queen = _queen(tag=40, x=20.0, y=50.0)
    lifted = _building(
        UnitTypeId.BARRACKSFLYING, tag=90, x=78.0, y=50.0, flying=True
    )
    bot = _bot(roaches + [queen], [lifted])
    ctrl = StubCombatController()
    ctrl.enemy_main_cleared = True
    ctrl.apply(
        bot,
        Command(
            command_type=CommandType.ATTACK,
            target_pos=Point2((100.0, 50.0)),
            engage_army=True,
        ),
    )
    assert lifted in _attack_targets(queen)


def test_ground_pack_follows_last_lifted_building():
    """L57: ground army stays on the flyer so a landing building is razed."""
    roaches = [_roach(tag=i, x=55.0 + 0.2 * i, y=50.0) for i in range(1, 7)]
    queen = _queen(tag=40, x=20.0, y=50.0)
    lifted = _building(
        UnitTypeId.COMMANDCENTERFLYING, tag=90, x=78.0, y=50.0, flying=True
    )
    bot = _bot(roaches + [queen], [lifted])
    ctrl = StubCombatController()
    ctrl.enemy_main_cleared = True
    ctrl.apply(
        bot,
        Command(
            command_type=CommandType.ATTACK,
            target_pos=Point2((100.0, 50.0)),
            engage_army=True,
        ),
    )
    followed = False
    for r in roaches:
        for tgt in _attack_targets(r):
            if tgt is lifted:
                followed = True
            elif isinstance(tgt, Point2) and tgt.distance_to(lifted.position) < 0.1:
                followed = True
    assert followed


def test_queens_wait_while_grounded_buildings_remain():
    """L57: do not pull Queens off inject while a grounded building remains."""
    roaches = [_roach(tag=i, x=55.0 + 0.2 * i, y=50.0) for i in range(1, 7)]
    queen = _queen(tag=40, x=20.0, y=50.0)
    lifted = _building(
        UnitTypeId.BARRACKSFLYING, tag=90, x=62.0, y=50.0, flying=True
    )
    depot = _building(UnitTypeId.SUPPLYDEPOT, tag=91, x=75.0, y=50.0)
    bot = _bot(roaches + [queen], [lifted, depot])
    ctrl = StubCombatController()
    ctrl.apply(
        bot,
        Command(
            command_type=CommandType.ATTACK,
            target_pos=Point2((100.0, 50.0)),
            engage_army=True,
        ),
    )
    assert lifted not in _attack_targets(queen)
    assert queen.attack.call_count == 0
