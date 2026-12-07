"""Refuse weak engages into ramps / narrow pathing corridors."""

from types import SimpleNamespace
from unittest.mock import MagicMock

from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2

from src.agent.commands import Command, CommandType
from src.runtime.stub_combat_controller import (
    StubCombatController,
    _ADVANTAGE_MARGIN,
    _CHOKE_ADVANTAGE_MARGIN,
    fight_point_in_choke,
    has_local_advantage,
    is_choke_position,
    local_pathing_width,
    required_advantage_margin,
)


def _ling(*, tag: int, x: float, y: float, ground_range: float = 0.1):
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
    u.ground_range = ground_range
    u.armor = 0.0
    u.armor_upgrade_level = 0
    u.bonus_damage = None
    u.attack = MagicMock(return_value="atk")
    u.move = MagicMock(return_value="move")
    u.distance_to = lambda other, _p=Point2((x, y)): _p.distance_to(
        other if isinstance(other, Point2) else other.position
    )
    return u


def _marine(*, tag: int, x: float, y: float, health: float = 45.0, ground_range: float = 5.0):
    u = MagicMock()
    u.tag = tag
    u.type_id = UnitTypeId.MARINE
    u.is_structure = False
    u.is_worker = False
    u.position = Point2((x, y))
    u.health = health
    u.health_max = 45.0
    u.shield = 0.0
    u.ground_dps = 6.97
    u.ground_range = ground_range
    u.armor = 0.0
    u.armor_upgrade_level = 0
    u.bonus_damage = None
    u.distance_to = lambda other, _p=Point2((x, y)): _p.distance_to(
        other if isinstance(other, Point2) else other.position
    )
    return u


def _corridor_pathing(pathable_xs=range(49, 51)):
    """Vertical 2-wide corridor; everything else blocked."""
    allowed = {(x, y) for x in pathable_xs for y in range(0, 120)}

    def in_pathing(pos):
        p = pos if isinstance(pos, Point2) else Point2((pos[0], pos[1]))
        return (int(round(p.x)), int(round(p.y))) in allowed

    return in_pathing


def _open_pathing():
    return lambda pos: True


def _bot(units, enemies, *, in_pathing=None, map_ramps=None, home=Point2((10.0, 10.0))):
    th = SimpleNamespace(position=home)
    townhalls = MagicMock()
    townhalls.exists = True
    townhalls.first = th
    game_info = SimpleNamespace(map_ramps=map_ramps or [])
    bot = SimpleNamespace(
        units=units,
        enemy_units=enemies,
        enemy_structures=[],
        townhalls=townhalls,
        start_location=home,
        has_creep=lambda p: True,
        do=MagicMock(),
        game_info=game_info,
    )
    if in_pathing is not None:
        bot.in_pathing_grid = in_pathing
    return bot


def test_local_width_detects_narrow_corridor():
    bot = _bot([], [], in_pathing=_corridor_pathing())
    width = local_pathing_width(bot, Point2((50.0, 50.0)))
    assert width == 2
    assert is_choke_position(bot, Point2((50.0, 50.0))) is True


def test_open_ground_is_not_choke():
    bot = _bot([], [], in_pathing=_open_pathing())
    assert is_choke_position(bot, Point2((50.0, 50.0))) is False


def test_ramp_proximity_counts_as_choke():
    ramp = SimpleNamespace(
        top_center=Point2((50.0, 50.0)), bottom_center=Point2((50.0, 44.0))
    )
    bot = _bot([], [], map_ramps=[ramp])  # no pathing grid
    assert is_choke_position(bot, Point2((51.0, 49.0))) is True
    assert is_choke_position(bot, Point2((80.0, 80.0))) is False


def test_choke_raises_required_margin():
    lings = [_ling(tag=i, x=50.0 + 0.2 * i, y=48.0) for i in range(1, 10)]
    marine = [_marine(tag=9, x=50.0, y=52.0, health=10.0)]
    choke_bot = _bot(lings, marine, in_pathing=_corridor_pathing())
    open_bot = _bot(lings, marine, in_pathing=_open_pathing())
    assert required_advantage_margin(choke_bot, lings, marine) == _CHOKE_ADVANTAGE_MARGIN
    assert required_advantage_margin(open_bot, lings, marine) == _ADVANTAGE_MARGIN
    assert fight_point_in_choke(choke_bot, lings, marine) is True


def test_modest_advantage_holds_in_choke_but_attacks_in_open():
    """Same armies: enough for open 1.25x, not enough for choke 2.0x."""
    # Equal ranges → no approach penalty; 4 lings vs 2 marines sits between margins.
    # Keep outside weapon range so under-fire trading does not override the choke hold.
    lings = [
        _ling(tag=i, x=50.0 + 0.2 * i, y=48.0, ground_range=5.0) for i in range(1, 5)
    ]
    marines = [
        _marine(tag=9, x=50.0, y=58.0, ground_range=5.0),
        _marine(tag=10, x=50.5, y=58.0, ground_range=5.0),
    ]

    assert has_local_advantage(lings, marines, margin=_ADVANTAGE_MARGIN) is True
    assert has_local_advantage(lings, marines, margin=_CHOKE_ADVANTAGE_MARGIN) is False

    cmd = Command(command_type=CommandType.ATTACK, target_pos=Point2((100.0, 100.0)))

    open_bot = _bot(lings, marines, in_pathing=_open_pathing())
    ctrl_open = StubCombatController()
    ctrl_open.apply(open_bot, cmd)
    for ling in lings:
        ling.attack.assert_called()
        ling.attack.reset_mock()
        ling.move.reset_mock()

    choke_bot = _bot(lings, marines, in_pathing=_corridor_pathing())
    ctrl_choke = StubCombatController()
    ctrl_choke.apply(choke_bot, cmd)
    assert ctrl_choke._disengaging is True
    for ling in lings:
        ling.attack.assert_not_called()
        ling.move.assert_called()
