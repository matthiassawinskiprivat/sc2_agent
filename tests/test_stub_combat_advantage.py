"""Attack only with local fight-power advantage; otherwise hold outside range."""

from types import SimpleNamespace
from unittest.mock import MagicMock

from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2

from src.agent.commands import Command, CommandType
from src.runtime.stub_combat_controller import (
    StubCombatController,
    _ADVANTAGE_COMMIT_FRAMES,
    _BUNKER_DPS_FLOOR,
    approach_range_factor,
    has_local_advantage,
    pack_under_enemy_fire,
    select_disengage_move_target,
    side_combat_power,
    speed_matchup_factor,
    unit_combat_power,
    unit_effective_dps,
)


def _ling(
    *,
    tag: int,
    x: float,
    y: float,
    health: float = 35.0,
    ground_dps: float = 7.14,
    ground_range: float = 0.1,
    armor: float = 0.0,
    real_speed: float = 4.13,  # base; Metabolic Boost ≈ 5.82
):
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
    u.health = health
    u.health_max = 35.0
    u.shield = 0.0
    u.ground_dps = ground_dps
    u.ground_range = ground_range
    u.armor = armor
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


def _marine(
    *,
    tag: int,
    x: float,
    y: float,
    health: float = 45.0,
    ground_dps: float = 6.97,
    ground_range: float = 5.0,
    armor: float = 0.0,
):
    u = MagicMock()
    u.tag = tag
    u.type_id = UnitTypeId.MARINE
    u.is_structure = False
    u.is_worker = False
    u.is_light = True
    u.is_armored = False
    u.is_biological = True
    u.is_mechanical = False
    u.position = Point2((x, y))
    u.health = health
    u.health_max = 45.0
    u.shield = 0.0
    u.ground_dps = ground_dps
    u.ground_range = ground_range
    u.armor = armor
    u.armor_upgrade_level = 0
    u.bonus_damage = None
    u.real_speed = 3.15
    u.movement_speed = 3.15
    u.distance_to = lambda other, _p=Point2((x, y)): _p.distance_to(
        other if isinstance(other, Point2) else other.position
    )
    return u


def _sieged_tank(*, tag: int, x: float, y: float):
    u = MagicMock()
    u.tag = tag
    u.type_id = UnitTypeId.SIEGETANKSIEGED
    u.is_structure = False
    u.is_worker = False
    u.is_light = False
    u.is_armored = True
    u.is_biological = False
    u.is_mechanical = True
    u.position = Point2((x, y))
    u.health = 175.0
    u.health_max = 175.0
    u.shield = 0.0
    u.ground_dps = 30.0
    u.ground_range = 13.0
    u.armor = 1.0
    u.armor_upgrade_level = 0
    u.bonus_damage = None
    u.distance_to = lambda other, _p=Point2((x, y)): _p.distance_to(
        other if isinstance(other, Point2) else other.position
    )
    return u


def _colossus(*, tag: int, x: float, y: float, ground_range: float = 7.0):
    u = MagicMock()
    u.tag = tag
    u.type_id = UnitTypeId.COLOSSUS
    u.is_structure = False
    u.is_worker = False
    u.is_light = False
    u.is_armored = True
    u.is_biological = False
    u.is_mechanical = True
    u.is_massive = True
    u.position = Point2((x, y))
    u.health = 200.0
    u.health_max = 200.0
    u.shield = 150.0
    u.ground_dps = 18.0
    u.ground_range = ground_range
    u.armor = 1.0
    u.armor_upgrade_level = 0
    u.bonus_damage = None
    u.distance_to = lambda other, _p=Point2((x, y)): _p.distance_to(
        other if isinstance(other, Point2) else other.position
    )
    return u


def _bunker(*, tag: int, x: float, y: float, health: float = 400.0):
    u = MagicMock()
    u.tag = tag
    u.type_id = UnitTypeId.BUNKER
    u.is_structure = True
    u.is_worker = False
    u.is_light = False
    u.is_armored = True
    u.is_biological = False
    u.is_mechanical = True
    u.position = Point2((x, y))
    u.health = health
    u.health_max = 400.0
    u.shield = 0.0
    u.ground_dps = 0.0  # cargo not readable
    u.ground_range = 6.0
    u.armor = 1.0
    u.armor_upgrade_level = 0
    u.bonus_damage = None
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


def test_two_lings_vs_two_marines_no_advantage():
    """Equal numbers look fine by count, but DPS×HP + range says hold."""
    lings = [_ling(tag=i, x=50.0 + i, y=50.0) for i in (1, 2)]
    marines = [_marine(tag=10 + i, x=55.0 + i, y=50.0) for i in range(2)]
    assert has_local_advantage(lings, marines) is False


def test_enough_lings_vs_two_marines_has_advantage():
    lings = [_ling(tag=i, x=50.0 + 0.2 * i, y=50.0) for i in range(1, 13)]
    marines = [_marine(tag=10, x=55.0, y=50.0), _marine(tag=11, x=56.0, y=50.0)]
    assert has_local_advantage(lings, marines) is True


def test_wounded_marines_can_flip_borderline_fight():
    """Same ling count loses to full marines but beats nearly-dead ones."""
    lings = [_ling(tag=i, x=50.0 + 0.2 * i, y=50.0) for i in range(1, 4)]
    full = [_marine(tag=10, x=55.0, y=50.0), _marine(tag=11, x=56.0, y=50.0)]
    wounded = [
        _marine(tag=10, x=55.0, y=50.0, health=8.0),
        _marine(tag=11, x=56.0, y=50.0, health=8.0),
    ]
    assert has_local_advantage(lings, full) is False
    assert has_local_advantage(lings, wounded) is True


def test_approach_factor_scales_with_range_gap():
    lings = [_ling(tag=1, x=50.0, y=50.0)]
    marine = [_marine(tag=2, x=55.0, y=50.0, ground_range=5.0)]
    colossus = [_colossus(tag=3, x=55.0, y=50.0, ground_range=7.0)]
    tank = [_sieged_tank(tag=4, x=55.0, y=50.0)]
    f_marine = approach_range_factor(lings, marine)
    f_colo = approach_range_factor(lings, colossus)
    f_tank = approach_range_factor(lings, tank)
    # gap ~4.9 with scale 8 → ~0.62
    assert 0.55 < f_marine < 0.70
    assert f_colo < f_marine
    assert f_tank < f_colo
    assert abs(f_tank - 1.0 / (1.0 + 12.9 / 8.0)) < 0.02


def _zealot(*, tag: int, x: float, y: float):
    u = MagicMock()
    u.tag = tag
    u.type_id = UnitTypeId.ZEALOT
    u.is_structure = False
    u.is_worker = False
    u.is_light = False
    u.is_armored = True
    u.is_biological = True
    u.is_mechanical = False
    u.position = Point2((x, y))
    u.health = 100.0
    u.health_max = 100.0
    u.shield = 50.0
    u.ground_dps = 18.6
    u.ground_range = 0.1
    u.armor = 1.0
    u.armor_upgrade_level = 0
    u.bonus_damage = None
    u.real_speed = 3.15
    u.movement_speed = 3.15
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
    u.ground_dps = 9.7
    u.ground_range = 6.0
    u.armor = 1.0
    u.armor_upgrade_level = 0
    u.bonus_damage = None
    u.real_speed = 4.13
    u.movement_speed = 4.13
    u.distance_to = lambda other, _p=Point2((x, y)): _p.distance_to(
        other if isinstance(other, Point2) else other.position
    )
    return u


def _adept(*, tag: int, x: float, y: float):
    u = MagicMock()
    u.tag = tag
    u.type_id = UnitTypeId.ADEPT
    u.is_structure = False
    u.is_worker = False
    u.is_light = False
    u.is_armored = False
    u.is_biological = True
    u.is_mechanical = False
    u.position = Point2((x, y))
    u.health = 70.0
    u.health_max = 70.0
    u.shield = 70.0
    u.ground_dps = 6.5
    u.ground_range = 4.0
    u.armor = 1.0
    u.armor_upgrade_level = 0
    u.bonus_damage = (12, "Light")  # vs light (lings)
    u.real_speed = 3.5
    u.movement_speed = 3.5
    u.distance_to = lambda other, _p=Point2((x, y)): _p.distance_to(
        other if isinstance(other, Point2) else other.position
    )
    return u


def test_eight_lings_take_one_zealot():
    """Surround + melee: 8 lings should not flee a lone Zealot."""
    lings = [_ling(tag=i, x=50.0 + 0.2 * i, y=50.0) for i in range(1, 9)]
    zealot = [_zealot(tag=99, x=55.0, y=50.0)]
    assert has_local_advantage(lings, zealot) is True


def test_ten_lings_take_one_stalker():
    lings = [_ling(tag=i, x=50.0 + 0.2 * i, y=50.0) for i in range(1, 11)]
    stalker = [_stalker(tag=99, x=55.0, y=50.0)]
    assert has_local_advantage(lings, stalker) is True


def test_ten_lings_hold_vs_stalker_and_two_adepts():
    """Outmatched pack outside weapon range should not dive in."""
    lings = [
        _ling(tag=i, x=50.0 + 0.2 * i, y=50.0, real_speed=5.82) for i in range(1, 11)
    ]
    # Inside engage bubble but outside Stalker weapon range (6) so under-fire
    # trading does not force a dive the power check refuses.
    foes = [
        _stalker(tag=90, x=60.0, y=50.0),
        _adept(tag=91, x=61.0, y=50.0),
        _adept(tag=92, x=62.0, y=50.0),
    ]
    assert has_local_advantage(lings, foes) is False
    bot = _bot(lings, foes, home=Point2((10.0, 10.0)))
    ctrl = StubCombatController()
    cmd = Command(command_type=CommandType.ATTACK, target_pos=Point2((100.0, 100.0)))
    ctrl.apply(bot, cmd)
    for ling in lings:
        ling.attack.assert_not_called()
        ling.move.assert_called()
        dest = ling.move.call_args[0][0]
        # Heavy underdog → retreat toward home, not weapon-range camping.
        assert dest.distance_to(Point2((10.0, 10.0))) < 1.0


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


def test_speed_matchup_penalizes_slower_lings_vs_hellion():
    slow = [_ling(tag=1, x=50.0, y=50.0, real_speed=4.13)]
    fast = [_ling(tag=2, x=50.0, y=50.0, real_speed=5.82)]
    hellion = [_hellion(tag=9, x=55.0, y=50.0)]
    assert speed_matchup_factor(slow, hellion) < 0.85
    assert speed_matchup_factor(fast, hellion) > speed_matchup_factor(slow, hellion)


def test_no_speed_lings_refuse_hellions_even_with_numbers():
    """Without Metabolic Boost, Hellions kite — do not dive."""
    lings = [
        _ling(tag=i, x=50.0 + 0.2 * i, y=50.0, real_speed=4.13) for i in range(1, 11)
    ]
    hellions = [
        _hellion(tag=90, x=55.0, y=50.0),
        _hellion(tag=91, x=56.0, y=50.0),
    ]
    assert has_local_advantage(lings, hellions) is False


def test_speed_lings_can_take_hellions_with_numbers():
    """With ling speed, a larger pack can contest Hellions."""
    lings = [
        _ling(tag=i, x=50.0 + 0.2 * i, y=50.0, real_speed=5.82) for i in range(1, 15)
    ]
    hellions = [
        _hellion(tag=90, x=55.0, y=50.0),
        _hellion(tag=91, x=56.0, y=50.0),
    ]
    assert has_local_advantage(lings, hellions) is True


def test_eight_speed_lings_still_take_zealot():
    lings = [
        _ling(tag=i, x=50.0 + 0.2 * i, y=50.0, real_speed=5.82) for i in range(1, 9)
    ]
    assert has_local_advantage(lings, [_zealot(tag=99, x=55.0, y=50.0)]) is True


def test_sieged_tank_blocks_modest_ling_count():
    lings = [_ling(tag=i, x=50.0 + 0.2 * i, y=50.0) for i in range(1, 9)]
    tank = [_sieged_tank(tag=99, x=60.0, y=50.0)]
    assert has_local_advantage(lings, tank) is False


def test_colossus_blocks_modest_ling_count():
    lings = [_ling(tag=i, x=50.0 + 0.2 * i, y=50.0) for i in range(1, 9)]
    colo = [_colossus(tag=99, x=60.0, y=50.0)]
    assert has_local_advantage(lings, colo) is False


def test_bunker_uses_floor_dps_when_cargo_unknown():
    bunker = _bunker(tag=1, x=60.0, y=50.0)
    assert unit_effective_dps(bunker) == _BUNKER_DPS_FLOOR
    power = unit_combat_power(bunker)
    assert power > 0
    # Floor must make bunker stronger than a single marine of similar role.
    marine = _marine(tag=2, x=61.0, y=50.0)
    assert side_combat_power([bunker]) > side_combat_power([marine])


def test_hold_point_sits_outside_marine_range_toward_home():
    home = Point2((0.0, 0.0))
    marine = _marine(tag=9, x=20.0, y=0.0, ground_range=5.0)
    hold = select_disengage_move_target(
        Point2((18.0, 0.0)), [marine], home=home, range_buffer=3.5
    )
    assert hold is not None
    assert hold.x < 18.0
    assert hold.distance_to(marine.position) >= 8.5


def test_disengage_nudge_avoids_idle_at_safe_ring():
    """Destination must differ from current pos so Move does not no-op into idle."""
    home = Point2((0.0, 0.0))
    marine = _marine(tag=9, x=20.0, y=0.0, ground_range=5.0)
    here = Point2((13.5, 0.0))
    dest = select_disengage_move_target(here, [marine], home=home, range_buffer=3.5)
    assert dest is not None
    assert dest.distance_to(here) >= 1.0


def test_underpowered_army_holds_instead_of_attacking():
    # Inside engage bubble but outside Marine weapon range — refuse the dive.
    lings = [_ling(tag=i, x=50.0 + i, y=50.0) for i in (1, 2)]
    marines = [_marine(tag=10 + i, x=62.0 + i, y=50.0) for i in range(2)]
    bot = _bot(lings, marines)
    ctrl = StubCombatController()
    cmd = Command(command_type=CommandType.ATTACK, target_pos=Point2((100.0, 100.0)))
    ctrl.apply(bot, cmd)

    for ling in lings:
        ling.move.assert_called()
        ling.attack.assert_not_called()


def test_overpowered_army_attacks():
    """Enough lings vs one marine → engage (DPS×HP + range still OK)."""
    lings = [_ling(tag=i, x=50.0 + 0.2 * i, y=50.0) for i in range(1, 9)]
    marine = _marine(tag=9, x=55.0, y=50.0)
    bot = _bot(lings, [marine])
    ctrl = StubCombatController()
    cmd = Command(command_type=CommandType.ATTACK, target_pos=Point2((100.0, 100.0)))
    ctrl.apply(bot, cmd)

    for ling in lings:
        ling.attack.assert_called_once_with(marine)
        ling.move.assert_not_called()


def test_retreating_lings_do_not_count_toward_advantage():
    """2 ready + 1 healing vs 2 marines → no fight-power lead → hold."""
    ready = [_ling(tag=1, x=50.0, y=50.0), _ling(tag=2, x=51.0, y=50.0)]
    hurt = _ling(tag=3, x=40.0, y=50.0, health=5.0)  # <20% → retreat
    # Outside Marine range so under-fire trade does not force the dive.
    marines = [_marine(tag=10, x=62.0, y=50.0), _marine(tag=11, x=63.0, y=50.0)]
    bot = _bot(ready + [hurt], marines)
    ctrl = StubCombatController()
    cmd = Command(command_type=CommandType.ATTACK, target_pos=Point2((100.0, 100.0)))
    ctrl.apply(bot, cmd)

    assert 3 in ctrl._retreating_tags
    for ling in ready:
        ling.attack.assert_not_called()
        ling.move.assert_called()


def test_disengage_latch_blocks_immediate_reengage():
    """After underdog fight, one frame of advantage must not resume Attack."""
    lings = [_ling(tag=i, x=50.0 + 0.2 * i, y=50.0) for i in range(1, 9)]
    # Keep the lone marine outside weapon range so latch is not bypassed by
    # under-fire trading (that path is covered by dedicated tests).
    marine = _marine(tag=9, x=64.0, y=50.0)
    strong = [
        marine,
        _marine(tag=10, x=65.0, y=50.0),
        _marine(tag=11, x=66.0, y=50.0),
        _sieged_tank(tag=12, x=67.0, y=50.0),
    ]
    bot = _bot(lings, strong)
    ctrl = StubCombatController()
    cmd = Command(command_type=CommandType.ATTACK, target_pos=Point2((100.0, 100.0)))

    ctrl.apply(bot, cmd)
    assert ctrl._disengaging is True
    for ling in lings:
        ling.attack.assert_not_called()
        ling.move.assert_called()
        ling.attack.reset_mock()
        ling.move.reset_mock()

    # Now clearly favored, but latch still requires sustained frames.
    bot.enemy_units = [marine]
    ctrl.apply(bot, cmd)
    assert ctrl._disengaging is True
    for ling in lings:
        ling.attack.assert_not_called()
        ling.move.assert_called()
        ling.attack.reset_mock()
        ling.move.reset_mock()

    for _ in range(_ADVANTAGE_COMMIT_FRAMES - 1):
        ctrl.apply(bot, cmd)
        for ling in lings:
            ling.attack.reset_mock()
            ling.move.reset_mock()
    ctrl.apply(bot, cmd)
    assert ctrl._disengaging is False
    for ling in lings:
        ling.attack.assert_called_once_with(marine)


def _roach(*, tag: int, x: float, y: float, health: float = 145.0):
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
    u.health = health
    u.health_max = 145.0
    u.shield = 0.0
    u.ground_dps = 11.2
    u.ground_range = 4.0
    u.armor = 1.0
    u.armor_upgrade_level = 0
    u.bonus_damage = None
    u.real_speed = 2.95
    u.movement_speed = 2.95
    u.distance_to = lambda other, _p=Point2((x, y)): _p.distance_to(
        other if isinstance(other, Point2) else other.position
    )
    return u


def _queen(*, tag: int, x: float, y: float, health: float = 175.0):
    u = MagicMock()
    u.tag = tag
    u.type_id = UnitTypeId.QUEEN
    u.is_structure = False
    u.is_worker = False
    u.is_light = False
    u.is_armored = False
    u.is_biological = True
    u.is_mechanical = False
    u.position = Point2((x, y))
    u.health = health
    u.health_max = 175.0
    u.shield = 0.0
    u.ground_dps = 11.2
    u.ground_range = 5.0
    u.armor = 1.0
    u.armor_upgrade_level = 0
    u.bonus_damage = None
    u.real_speed = 1.88
    u.movement_speed = 1.88
    u.distance_to = lambda other, _p=Point2((x, y)): _p.distance_to(
        other if isinstance(other, Point2) else other.position
    )
    return u


def test_under_fire_forces_fight_vs_roach():
    """Lings already in Roach range must attack — not stand and take damage."""
    lings = [
        _ling(tag=i, x=50.0 + 0.2 * i, y=50.0, real_speed=5.82) for i in range(1, 13)
    ]
    roach = _roach(tag=99, x=53.0, y=50.0)
    assert pack_under_enemy_fire(lings, [roach]) is True
    bot = _bot(lings, [roach])
    ctrl = StubCombatController()
    # Pretend we were disengaging so only under-fire forces the commit.
    ctrl._fragile_disengaging = True
    ctrl._disengaging = True
    cmd = Command(command_type=CommandType.ATTACK, target_pos=Point2((100.0, 100.0)))
    ctrl.apply(bot, cmd)
    assert any(ling.attack.called for ling in lings)


def test_under_fire_forces_fight_vs_queen():
    lings = [
        _ling(tag=i, x=50.0 + 0.2 * i, y=50.0, real_speed=5.82) for i in range(1, 15)
    ]
    queen = _queen(tag=99, x=54.0, y=50.0)
    assert pack_under_enemy_fire(lings, [queen]) is True
    bot = _bot(lings, [queen])
    ctrl = StubCombatController()
    ctrl._fragile_disengaging = True
    ctrl._disengaging = True
    cmd = Command(command_type=CommandType.ATTACK, target_pos=Point2((100.0, 100.0)))
    ctrl.apply(bot, cmd)
    assert any(ling.attack.called for ling in lings)


def test_committed_fight_finishes_focus_through_brief_disadvantage():
    """Once fighting a Roach, keep attacking it even if the latch wants to peel."""
    lings = [
        _ling(tag=i, x=50.0 + 0.2 * i, y=50.0, real_speed=5.82) for i in range(1, 11)
    ]
    roach = _roach(tag=99, x=53.0, y=50.0, health=40.0)
    bot = _bot(lings, [roach])
    ctrl = StubCombatController()
    cmd = Command(command_type=CommandType.ATTACK, target_pos=Point2((100.0, 100.0)))
    ctrl.apply(bot, cmd)
    assert ctrl._fight_committed is True
    assert ctrl._focus_tag == 99
    for ling in lings:
        ling.attack.reset_mock()
        ling.move.reset_mock()

    # Latch says disengage, but focus is still alive and fight not hopeless.
    ctrl._fragile_disengaging = True
    ctrl._disengaging = True
    ctrl._fragile_advantage_streak = 0
    ctrl.apply(bot, cmd)
    assert ctrl._fight_committed is True
    assert any(ling.attack.call_args == ((roach,),) for ling in lings)
