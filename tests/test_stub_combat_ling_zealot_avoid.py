"""Lings ignore Zealots as targets but must keep their distance from them."""

from types import SimpleNamespace
from unittest.mock import MagicMock

from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2

from src.agent.commands import Command, CommandType
from src.runtime.stub_combat_controller import (
    StubCombatController,
    select_zealot_avoid_point,
    zealots_near_point,
    _LING_ZEALOT_AVOID_RADIUS,
)


def _unit(tag, type_id, x, y, *, health=35.0, worker=False, ground_range=0.1):
    u = MagicMock()
    u.tag = tag
    u.type_id = type_id
    u.is_structure = False
    u.is_worker = worker
    u.position = Point2((x, y))
    u.health = health
    u.health_max = health
    u.shield = 0.0
    u.ground_dps = 7.14
    u.ground_range = ground_range
    u.air_dps = 0.0
    u.is_flying = False
    u.armor = 0.0
    u.armor_upgrade_level = 0
    u.bonus_damage = None
    u.weapon_cooldown = 0.0
    u.attack = MagicMock(return_value=("atk", tag))
    u.move = MagicMock(side_effect=lambda dest, _t=tag: ("move", _t, dest))
    u.distance_to = lambda other, _p=Point2((x, y)): _p.distance_to(
        other if isinstance(other, Point2) else other.position
    )
    return u


def _ling(tag, x, y):
    return _unit(tag, UnitTypeId.ZERGLING, x, y)


def _zealot(tag, x, y):
    return _unit(tag, UnitTypeId.ZEALOT, x, y, health=150.0)


def _probe(tag, x, y):
    return _unit(tag, UnitTypeId.PROBE, x, y, health=40.0, worker=True)


def _bot(units, enemies, home=Point2((10.0, 50.0))):
    th = SimpleNamespace(position=home)
    townhalls = MagicMock()
    townhalls.exists = True
    townhalls.first = th
    townhalls.__iter__ = lambda self: iter([th])
    return SimpleNamespace(
        units=units,
        enemy_units=enemies,
        enemy_structures=[],
        townhalls=townhalls,
        start_location=home,
        has_creep=lambda p: True,
        do=MagicMock(),
    )


def _attack_cmd():
    return Command(command_type=CommandType.ATTACK, target_pos=Point2((100.0, 50.0)))


def _moves(bot):
    out = []
    for call in bot.do.call_args_list:
        order = call[0][0]
        if isinstance(order, tuple) and order[0] == "move":
            out.append(order)
    return out


def test_zealots_near_point_filters_by_radius():
    z_near = _zealot(1, 53.0, 50.0)
    z_far = _zealot(2, 80.0, 50.0)
    got = zealots_near_point(Point2((50.0, 50.0)), [z_near, z_far], radius=5.0)
    assert got == [z_near]


def test_avoid_point_is_clear_of_zealot_and_prefers_objective():
    z = _zealot(1, 52.0, 50.0)
    bot = SimpleNamespace()  # no pathing info
    dest = select_zealot_avoid_point(
        bot,
        Point2((50.0, 50.0)),
        [z],
        toward=Point2((100.0, 50.0)),
    )
    assert dest is not None
    assert float(dest.distance_to(z.position)) >= _LING_ZEALOT_AVOID_RADIUS


def test_ling_next_to_zealot_moves_away_instead_of_attacking():
    pack = [_ling(i, 50.0 + 0.2 * i, 50.0) for i in range(1, 9)]
    zealot = _zealot(10, 52.5, 50.0)
    probes = [_probe(20 + i, 80.0 + 0.3 * i, 50.0) for i in range(4)]
    bot = _bot(pack, [zealot] + probes)
    ctrl = StubCombatController()
    ctrl.apply(bot, _attack_cmd())

    for ling in pack:
        d = float(ling.position.distance_to(zealot.position))
        if d <= _LING_ZEALOT_AVOID_RADIUS:
            ling.move.assert_called()
            dest = ling.move.call_args[0][0]
            assert float(dest.distance_to(zealot.position)) >= _LING_ZEALOT_AVOID_RADIUS
            assert not ling.attack.called


def test_lings_do_not_hit_drones_guarded_by_zealot():
    """Drone next to a Zealot is off limits; a clear drone is fine."""
    pack = [_ling(i, 60.0 + 0.2 * i, 50.0) for i in range(1, 9)]
    zealot = _zealot(10, 78.0, 50.0)
    guarded = _probe(20, 80.0, 50.0)  # 2 from the zealot
    free = _probe(21, 72.0, 58.0)  # > 5 from the zealot
    bot = _bot(pack, [zealot, guarded, free])
    ctrl = StubCombatController()
    ctrl.apply(bot, _attack_cmd())

    for ling in pack:
        assert not ling.attack.called or ling.attack.call_args[0][0] is not guarded


def test_lings_hold_when_every_drone_is_guarded():
    pack = [_ling(i, 66.0 + 0.2 * i, 50.0) for i in range(1, 9)]
    zealot = _zealot(10, 76.0, 50.0)
    probes = [_probe(20 + i, 78.0 + 0.3 * i, 50.0) for i in range(4)]
    bot = _bot(pack, [zealot] + probes)
    ctrl = StubCombatController()
    ctrl.apply(bot, _attack_cmd())

    for ling in pack:
        if ling.attack.called:
            assert ling.attack.call_args[0][0] not in probes
