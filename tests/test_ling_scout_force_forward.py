"""ling_rush scout dive must not peel most lings back to the own main."""

from types import SimpleNamespace
from unittest.mock import MagicMock

from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2

from src.agent.commands import Command, CommandType
from src.runtime.stub_combat_controller import StubCombatController


def _ling(*, tag: int, x: float, y: float):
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


def _bot(units, enemies, *, home=Point2((10.0, 10.0)), enemy_start=Point2((100.0, 100.0))):
    th = SimpleNamespace(position=home, tag=100)
    townhalls = MagicMock()
    townhalls.exists = True
    townhalls.first = th
    townhalls.__iter__ = lambda self: iter([th])
    ramp = SimpleNamespace(
        top_center=Point2((18.0, 14.0)),
        bottom_center=Point2((22.0, 18.0)),
        barracks_in_middle=None,
    )
    return SimpleNamespace(
        do=MagicMock(),
        start_location=home,
        enemy_start_locations=[enemy_start],
        townhalls=townhalls,
        units=units,
        enemy_units=enemies,
        enemy_structures=[],
        has_creep=lambda p: True,
        game_info=SimpleNamespace(map_ramps=[ramp]),
        unit_tags_received_action=set(),
    )


def test_force_forward_keeps_twelve_lings_on_enemy_natural():
    home = Point2((10.0, 10.0))
    expo = Point2((80.0, 50.0))
    lings = [
        _ling(tag=i, x=78.0 + (i % 3), y=50.0 + (i % 2))
        for i in range(1, 13)
    ]
    # A light screen that used to trip wave-hold / fall_home for packs > 7.
    marine = MagicMock()
    marine.tag = 90
    marine.type_id = UnitTypeId.MARINE
    marine.is_structure = False
    marine.is_worker = False
    marine.is_light = True
    marine.is_armored = False
    marine.is_biological = True
    marine.is_mechanical = False
    marine.position = Point2((82.0, 52.0))
    marine.health = 45.0
    marine.health_max = 45.0
    marine.shield = 0.0
    marine.ground_dps = 9.8
    marine.ground_range = 5.0
    marine.air_dps = 0.0
    marine.is_flying = False
    marine.armor = 0.0
    marine.armor_upgrade_level = 0
    marine.bonus_damage = None
    marine.weapon_cooldown = 0.0

    bot = _bot(lings, [marine], home=home)
    ctrl = StubCombatController()
    # Pretend we already had a peak so collapse / tip logic would fire.
    ctrl._attack_peak_ready = 12
    ctrl.apply(
        bot,
        Command(
            command_type=CommandType.ATTACK,
            target_pos=expo,
            engage_army=True,
            force_forward=True,
        ),
    )
    for u in lings:
        # Must not rally to own main / ramp.
        if u.move.called:
            dest = u.move.call_args[0][0]
            assert dest != home
            assert getattr(dest, "x", 0) > 40.0 or u.attack.called
        # Prefer attacking / moving near the expo, not home.
        assert u.attack.called or (
            u.move.called and float(u.move.call_args[0][0].distance_to(expo)) < 40.0
        )
