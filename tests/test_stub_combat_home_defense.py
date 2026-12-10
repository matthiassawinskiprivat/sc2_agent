"""Home defense: enemy within 10 of a hatch → all army fights, no soft retreat."""

from types import SimpleNamespace
from unittest.mock import MagicMock

from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2

from src.agent.commands import Command, CommandType
from src.runtime.stub_combat_controller import (
    RETREAT_HP_FRAC,
    StubCombatController,
    bases_under_attack,
    enemies_threatening_bases,
    own_base_positions,
)


def _ling(*, tag: int, x: float, y: float, health: float = 35.0, health_max: float = 35.0):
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


def _roach(*, tag: int, x: float, y: float, health: float = 145.0, health_max: float = 145.0):
    u = MagicMock()
    u.tag = tag
    u.type_id = UnitTypeId.ROACH
    u.is_structure = False
    u.is_worker = False
    u.position = Point2((x, y))
    u.health = health
    u.health_max = health_max
    u.shield = 0.0
    u.ground_dps = 11.2
    u.ground_range = 4.0
    u.air_dps = 0.0
    u.is_flying = False
    u.armor = 1.0
    u.armor_upgrade_level = 0
    u.bonus_damage = None
    u.weapon_cooldown = 0.0
    u.attack = MagicMock(return_value="atk")
    u.move = MagicMock(return_value="move")
    u.distance_to = lambda other, _p=Point2((x, y)): _p.distance_to(
        other if isinstance(other, Point2) else other.position
    )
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


def _bot(units, enemies, *, home=Point2((10.0, 50.0)), natural=None):
    ths = [SimpleNamespace(position=home, tag=100)]
    if natural is not None:
        ths.append(SimpleNamespace(position=natural, tag=101))
    townhalls = MagicMock()
    townhalls.exists = True
    townhalls.first = ths[0]
    townhalls.__iter__ = lambda self: iter(ths)
    return SimpleNamespace(
        units=units,
        enemy_units=enemies,
        enemy_structures=[],
        townhalls=townhalls,
        start_location=home,
        has_creep=lambda p: True,
        do=MagicMock(),
    )


def test_enemies_within_10_of_hatch_count_as_base_threat():
    home = Point2((10.0, 50.0))
    marine = _marine(tag=9, x=15.0, y=50.0)  # dist 5
    far = _marine(tag=10, x=40.0, y=50.0)  # dist 30
    assert enemies_threatening_bases([marine, far], [home], radius=10.0) == [marine]


def test_own_base_positions_lists_main_and_natural():
    bot = _bot([], [], home=Point2((10.0, 50.0)), natural=Point2((40.0, 50.0)))
    bases = own_base_positions(bot)
    assert Point2((10.0, 50.0)) in bases
    assert Point2((40.0, 50.0)) in bases


def test_damaged_units_still_attack_when_base_raided():
    """Soft retreat must not pull low-HP units off a home defense fight."""
    home = Point2((10.0, 50.0))
    low = _ling(
        tag=1,
        x=12.0,
        y=50.0,
        health=35.0 * RETREAT_HP_FRAC - 0.1,
    )
    healthy = _roach(tag=2, x=14.0, y=50.0)
    marine = _marine(tag=9, x=16.0, y=50.0)
    bot = _bot([low, healthy], [marine], home=home)
    ctrl = StubCombatController()
    cmd = Command(command_type=CommandType.ATTACK, target_pos=Point2((100.0, 100.0)))
    ctrl.apply(bot, cmd)

    assert bases_under_attack(bot, [marine])
    assert 1 not in ctrl._retreating_tags
    low.attack.assert_called()
    healthy.attack.assert_called()


def test_all_army_commits_to_home_defense_from_mid_map():
    """Army mid-map turns around and fights a raid within 10 of the hatch."""
    home = Point2((10.0, 50.0))
    # Mid-map pack + one low-HP body that would normally soft-retreat.
    army = [
        _roach(tag=i, x=55.0 + 0.2 * i, y=50.0) for i in range(1, 7)
    ] + [
        _ling(tag=20 + i, x=54.0 + 0.2 * i, y=51.0) for i in range(1, 5)
    ]
    marine = _marine(tag=9, x=12.0, y=50.0)
    bot = _bot(army, [marine], home=home)
    ctrl = StubCombatController()
    cmd = Command(command_type=CommandType.ATTACK, target_pos=Point2((100.0, 100.0)))
    ctrl.apply(bot, cmd)

    for u in army:
        u.attack.assert_called()
        # Focus must be the home raider, not a mid-map march point.
        assert u.attack.call_args[0][0] is marine


def test_defend_command_attacks_threats_near_base():
    home = Point2((10.0, 50.0))
    army = [_roach(tag=i, x=14.0 + 0.3 * i, y=50.0) for i in range(1, 5)]
    marine = _marine(tag=9, x=15.0, y=50.0)
    bot = _bot(army, [marine], home=home)
    ctrl = StubCombatController()
    cmd = Command(command_type=CommandType.DEFEND, target_pos=home)
    ctrl.apply(bot, cmd)

    assert any(u.attack.called for u in army)
    assert all(not u.move.called or u.attack.called for u in army)


def test_home_defense_kites_on_cooldown_vs_units():
    """L55: home raid Roaches stutter-step ~3 while cooling vs combatants."""
    home = Point2((10.0, 50.0))
    natural = Point2((40.0, 50.0))
    army = [
        _roach(tag=i, x=38.0 + 0.3 * i, y=50.0) for i in range(1, 5)
    ]
    for r in army:
        r.weapon_cooldown = 12.0  # mid-CD → kite, not park soft-lock
    marine = _marine(tag=9, x=39.0, y=51.0)
    bot = _bot(army, [marine], home=home, natural=natural)
    ctrl = StubCombatController()
    for r in army:
        ctrl._weapon_cd_peak[int(r.tag)] = 15.0
    cmd = Command(command_type=CommandType.DEFEND, target_pos=home)
    ctrl.apply(bot, cmd)

    for u in army:
        u.move.assert_called()
        u.attack.assert_not_called()
        dest = u.move.call_args[0][0]
        assert isinstance(dest, Point2)
        # Toward home (west of natural park).
        assert dest.x < u.position.x


def test_home_defense_attacks_when_weapon_ready():
    """L18/L55: after CD finishes, home defense must attack (no forever move)."""
    home = Point2((10.0, 50.0))
    natural = Point2((40.0, 50.0))
    army = [
        _roach(tag=i, x=38.0 + 0.3 * i, y=50.0) for i in range(1, 5)
    ]
    for r in army:
        r.weapon_cooldown = 1.0  # ~ready (≤10% of peak 15)
    marine = _marine(tag=9, x=39.0, y=51.0)
    bot = _bot(army, [marine], home=home, natural=natural)
    ctrl = StubCombatController()
    for r in army:
        ctrl._weapon_cd_peak[int(r.tag)] = 15.0
    cmd = Command(command_type=CommandType.DEFEND, target_pos=home)
    ctrl.apply(bot, cmd)

    for u in army:
        u.attack.assert_called()


def test_defend_fights_raiders_on_natural_front_park():
    """
    DEFEND must fight raiders on the natural-front park, not only inside the
    10-radius hatch bubble (L18 soft-lock regression).
    """
    from src.runtime.stub_combat_controller import own_natural_front_park_point

    home = Point2((10.0, 10.0))
    natural = Point2((40.0, 30.0))
    enemy_start = Point2((100.0, 100.0))
    bot_probe = _bot([], [], home=home, natural=natural)
    bot_probe.enemy_start_locations = [enemy_start]
    front = own_natural_front_park_point(bot_probe)
    assert front is not None
    assert float(front.distance_to(home)) > 10.0
    army = [
        _roach(tag=i, x=front.x + 0.3 * i, y=front.y) for i in range(1, 5)
    ]
    # Past the park toward the enemy: outside hatch/natural 10-bubbles, still
    # in contact with the home-guard Roaches.
    raid_pt = front.towards(enemy_start, 6.0)
    raider = _marine(tag=9, x=raid_pt.x, y=raid_pt.y)
    assert float(raider.position.distance_to(home)) > 10.0
    assert float(raider.position.distance_to(natural)) > 10.0
    assert float(raider.position.distance_to(army[0].position)) <= 14.0
    bot = _bot(army, [raider], home=home, natural=natural)
    bot.enemy_start_locations = [enemy_start]
    ctrl = StubCombatController()
    cmd = Command(command_type=CommandType.DEFEND, target_pos=home)
    ctrl.apply(bot, cmd)

    for u in army:
        u.attack.assert_called()
        assert not u.move.called or u.attack.called


def test_no_standing_combat_still_defends_base_raid():
    """
    After ATTACK standing is cleared (roach-wave wait), a home raid must still
    be fought — never ignore enemies within 10 of a hatch just to rally.
    """
    home = Point2((10.0, 50.0))
    army = [
        _roach(tag=i, x=14.0 + 0.3 * i, y=50.0) for i in range(1, 5)
    ] + [
        _ling(tag=20, x=13.0, y=50.0),
    ]
    marine = _marine(tag=9, x=12.0, y=50.0)
    bot = _bot(army, [marine], home=home)
    ctrl = StubCombatController()
    ctrl.army_crushed = True
    ctrl._holding_for_wave = True
    ctrl._attack_peak_ready = 12

    ctrl.apply(bot, None)

    assert bases_under_attack(bot, [marine])
    for u in army:
        u.attack.assert_called()
        assert not u.move.called or u.attack.called
    assert not ctrl._holding_for_wave


def test_no_standing_combat_rallies_home_when_safe():
    """With no raid and no ATTACK standing, leftover army rallies home."""
    home = Point2((10.0, 50.0))
    army = [_ling(tag=1, x=60.0, y=50.0), _roach(tag=2, x=61.0, y=50.0)]
    far = _marine(tag=9, x=90.0, y=50.0)
    bot = _bot(army, [far], home=home)
    ctrl = StubCombatController()
    ctrl._attack_peak_ready = 12

    ctrl.apply(bot, None)

    assert not bases_under_attack(bot, [far])
    for u in army:
        u.move.assert_called()
        assert not u.attack.called
