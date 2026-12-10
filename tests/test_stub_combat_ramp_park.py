"""Idle army parks on the main ramp (1-base) or natural front (2-base)."""

from types import SimpleNamespace
from unittest.mock import MagicMock

from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2

from src.runtime.stub_combat_controller import (
    StubCombatController,
    own_army_park_point,
    own_main_ramp_park_point,
    own_natural_front_park_point,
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
    u.attack = MagicMock(return_value="atk")
    u.move = MagicMock(return_value="move")
    u.distance_to = lambda other, _p=Point2((x, y)): _p.distance_to(
        other if isinstance(other, Point2) else other.position
    )
    return u


def test_own_main_ramp_park_prefers_top_center():
    hatch = Point2((20.0, 20.0))
    ramp_top = Point2((28.0, 24.0))
    ramp_bottom = Point2((32.0, 28.0))
    bot = SimpleNamespace(
        start_location=hatch,
        townhalls=SimpleNamespace(
            exists=True,
            first=SimpleNamespace(position=hatch),
        ),
        game_info=SimpleNamespace(
            map_ramps=[
                SimpleNamespace(
                    top_center=ramp_top,
                    bottom_center=ramp_bottom,
                    barracks_in_middle=None,
                )
            ]
        ),
    )
    park = own_main_ramp_park_point(bot)
    assert park == ramp_top
    assert park != hatch


def test_idle_lings_move_to_ramp_not_hatch():
    hatch = Point2((20.0, 20.0))
    ramp_top = Point2((28.0, 24.0))
    ling = _ling(tag=1, x=21.0, y=21.0)  # sitting on mineral path
    th = SimpleNamespace(position=hatch, tag=100)
    townhalls = MagicMock()
    townhalls.exists = True
    townhalls.first = th
    townhalls.__iter__ = lambda self: iter([th])
    bot = SimpleNamespace(
        do=MagicMock(),
        start_location=hatch,
        townhalls=townhalls,
        units=[ling],
        enemy_units=[],
        enemy_structures=[],
        has_creep=lambda p: True,
        game_info=SimpleNamespace(
            map_ramps=[
                SimpleNamespace(
                    top_center=ramp_top,
                    bottom_center=Point2((32.0, 28.0)),
                    barracks_in_middle=None,
                )
            ]
        ),
        unit_tags_received_action=set(),
    )
    ctrl = StubCombatController()
    ctrl.apply(bot, None)
    ling.move.assert_called()
    dest = ling.move.call_args[0][0]
    assert dest == ramp_top
    assert dest != hatch


def test_own_army_park_uses_natural_front_when_two_bases():
    """L18: 2-base army buildup screens the natural, not the main ramp."""
    hatch = Point2((20.0, 20.0))
    natural = Point2((45.0, 35.0))
    enemy = Point2((100.0, 100.0))
    ramp_top = Point2((28.0, 24.0))
    th_main = SimpleNamespace(position=hatch, tag=100)
    th_nat = SimpleNamespace(position=natural, tag=101)
    townhalls = MagicMock()
    townhalls.exists = True
    townhalls.first = th_main
    townhalls.__iter__ = lambda self: iter([th_main, th_nat])
    bot = SimpleNamespace(
        start_location=hatch,
        enemy_start_locations=[enemy],
        townhalls=townhalls,
        game_info=SimpleNamespace(
            map_ramps=[
                SimpleNamespace(
                    top_center=ramp_top,
                    bottom_center=Point2((32.0, 28.0)),
                    barracks_in_middle=None,
                )
            ]
        ),
    )
    front = own_natural_front_park_point(bot)
    park = own_army_park_point(bot)
    assert front is not None
    assert park == front
    assert float(park.distance_to(natural)) >= 7.0
    assert float(park.distance_to(natural)) <= 9.0
    assert float(park.distance_to(ramp_top)) > 5.0
    assert float(park.distance_to(enemy)) < float(natural.distance_to(enemy))


def test_own_army_park_falls_back_to_ramp_on_one_base():
    hatch = Point2((20.0, 20.0))
    ramp_top = Point2((28.0, 24.0))
    th = SimpleNamespace(position=hatch, tag=100)
    townhalls = MagicMock()
    townhalls.exists = True
    townhalls.first = th
    townhalls.__iter__ = lambda self: iter([th])
    bot = SimpleNamespace(
        start_location=hatch,
        enemy_start_locations=[Point2((100.0, 100.0))],
        townhalls=townhalls,
        game_info=SimpleNamespace(
            map_ramps=[
                SimpleNamespace(
                    top_center=ramp_top,
                    bottom_center=Point2((32.0, 28.0)),
                    barracks_in_middle=None,
                )
            ]
        ),
    )
    assert own_army_park_point(bot) == ramp_top


def test_expo_watch_rest_ignores_hatch_hold_pos():
    """Detachment remainder prefers the ramp even if Command.hold_pos is hatch."""
    from src.agent.commands import Command, CommandType

    hatch = Point2((20.0, 20.0))
    ramp_top = Point2((28.0, 24.0))
    expo = Point2((80.0, 50.0))
    tip = _ling(tag=1, x=78.0, y=50.0)
    rest = _ling(tag=2, x=21.0, y=21.0)
    th = SimpleNamespace(position=hatch, tag=100)
    townhalls = MagicMock()
    townhalls.exists = True
    townhalls.first = th
    townhalls.__iter__ = lambda self: iter([th])
    bot = SimpleNamespace(
        do=MagicMock(),
        start_location=hatch,
        enemy_start_locations=[Point2((100.0, 100.0))],
        townhalls=townhalls,
        units=[tip, rest],
        enemy_units=[],
        enemy_structures=[],
        has_creep=lambda p: True,
        game_info=SimpleNamespace(
            map_ramps=[
                SimpleNamespace(
                    top_center=ramp_top,
                    bottom_center=Point2((32.0, 28.0)),
                    barracks_in_middle=None,
                )
            ]
        ),
        unit_tags_received_action=set(),
    )
    ctrl = StubCombatController()
    ctrl.apply(
        bot,
        Command(
            command_type=CommandType.DEFEND,
            target_pos=expo,
            engage_army=False,
            detachment_size=1,
            hold_pos=hatch,
        ),
    )
    assert rest.move.call_args[0][0] == ramp_top
    assert rest.move.call_args[0][0] != hatch
