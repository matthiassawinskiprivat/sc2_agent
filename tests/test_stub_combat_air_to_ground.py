"""Ground packs must not focus Broodlords; A2G raids force full army commit."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2

from src.agent.commands import Command, CommandType
from src.runtime.stub_combat_controller import (
    StubCombatController,
    enemy_combat_snapshot,
    enemy_is_air_to_ground,
    enemy_requires_anti_air,
    pack_can_hit_enemy,
    resolve_unit_attack_target,
    select_objective_focus,
    select_squad_focus_target,
    unit_can_hit_enemy,
)


def _roach(*, tag: int, x: float, y: float):
    u = MagicMock()
    u.tag = tag
    u.type_id = UnitTypeId.ROACH
    u.is_structure = False
    u.is_worker = False
    u.position = Point2((x, y))
    u.health = 145.0
    u.health_max = 145.0
    u.shield = 0.0
    u.ground_dps = 11.2
    u.ground_range = 4.0
    u.air_dps = 0.0
    u.can_attack_air = False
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
    u.can_attack_air = False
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


def _broodlord(*, tag: int, x: float, y: float):
    u = MagicMock()
    u.tag = tag
    u.type_id = UnitTypeId.BROODLORD
    u.is_structure = False
    u.is_worker = False
    u.is_flying = True
    u.position = Point2((x, y))
    u.health = 225.0
    u.health_max = 225.0
    u.shield = 0.0
    u.ground_dps = 14.0
    u.ground_range = 9.5
    u.air_dps = 0.0
    u.can_attack_ground = True
    u.armor = 1.0
    u.armor_upgrade_level = 0
    u.bonus_damage = None
    u.distance_to = lambda other, _p=Point2((x, y)): _p.distance_to(
        other if isinstance(other, Point2) else other.position
    )
    return u


def _hatch(*, tag: int, x: float, y: float):
    u = MagicMock()
    u.tag = tag
    u.type_id = UnitTypeId.HATCHERY
    u.is_structure = True
    u.is_worker = False
    u.is_flying = False
    u.position = Point2((x, y))
    u.health = 1500.0
    u.health_max = 1500.0
    u.shield = 0.0
    u.ground_dps = 0.0
    u.ground_range = 0.0
    u.armor = 1.0
    u.armor_upgrade_level = 0
    u.bonus_damage = None
    u.distance_to = lambda other, _p=Point2((x, y)): _p.distance_to(
        other if isinstance(other, Point2) else other.position
    )
    return u


def _bot(units, enemies, structures=None, home=Point2((10.0, 50.0))):
    th = SimpleNamespace(position=home)
    townhalls = MagicMock()
    townhalls.exists = True
    townhalls.first = th
    townhalls.__iter__ = lambda self: iter([th])
    return SimpleNamespace(
        units=units,
        enemy_units=enemies,
        enemy_structures=structures or [],
        townhalls=townhalls,
        start_location=home,
        has_creep=lambda p: True,
        do=MagicMock(),
    )


def test_broodlord_is_air_to_ground_and_unhittable_for_roaches():
    bl = _broodlord(tag=1, x=60.0, y=50.0)
    roaches = [_roach(tag=10, x=55.0, y=50.0)]
    assert enemy_is_air_to_ground(bl) is True
    assert pack_can_hit_enemy(roaches, bl) is False


def test_focus_skips_broodlord_for_building():
    ready = [_roach(tag=i, x=55.0 + 0.2 * i, y=50.0) for i in range(1, 9)]
    bl = _broodlord(tag=90, x=58.0, y=50.0)
    hatch = _hatch(tag=91, x=70.0, y=50.0)
    focus = select_squad_focus_target([bl, hatch], ready)
    assert focus is hatch
    focus2 = select_objective_focus([bl, hatch], ready)
    assert focus2 is hatch


def test_attack_commits_all_units_vs_broodlord_onto_hatch():
    roaches = [_roach(tag=i, x=55.0 + 0.2 * i, y=50.0) for i in range(1, 9)]
    lings = [_ling(tag=20 + i, x=54.0 + 0.2 * i, y=51.0) for i in range(1, 5)]
    bl = _broodlord(tag=90, x=58.0, y=50.0)
    hatch = _hatch(tag=91, x=72.0, y=50.0)
    bot = _bot(roaches + lings, [bl], structures=[hatch])
    ctrl = StubCombatController()
    cmd = Command(command_type=CommandType.ATTACK, target_pos=Point2((100.0, 100.0)))
    ctrl.apply(bot, cmd)

    # Nobody hard-targets the Broodlord.
    for u in roaches + lings:
        if u.attack.called:
            tgt = u.attack.call_args[0][0]
            assert tgt is not bl
    # Full commit: both roles attack something (hatch / march).
    assert any(r.attack.called for r in roaches)
    assert any(ling.attack.called for ling in lings)


# ---------------------------------------------------------------------------
# Regression: every remaining path that could still order a ground-only unit
# onto a flyer (lifted buildings, sticky harass, mixed armies, DEFEND, home
# defense, kite, wave hold).
# ---------------------------------------------------------------------------


def _hydra(*, tag: int, x: float, y: float):
    """Anti-air capable body — makes flyers 'attackable' at pack level."""
    u = _roach(tag=tag, x=x, y=y)
    u.type_id = UnitTypeId.HYDRALISK
    u.health = 90.0
    u.health_max = 90.0
    u.ground_dps = 15.6
    u.ground_range = 5.0
    u.air_dps = 15.6
    u.can_attack_air = True
    return u


def _flyer(type_id, *, tag: int, x: float, y: float, ground_dps: float = 12.0):
    u = _broodlord(tag=tag, x=x, y=y)
    u.type_id = type_id
    u.health = 150.0
    u.health_max = 150.0
    u.ground_dps = ground_dps
    u.ground_range = 6.0
    u.can_attack_ground = ground_dps > 0
    return u


def _building(type_id, *, tag: int, x: float, y: float, flying: bool = False):
    u = _hatch(tag=tag, x=x, y=y)
    u.type_id = type_id
    u.is_flying = flying
    u.health = 400.0
    u.health_max = 400.0
    return u


def _attack_targets(unit):
    return [call.args[0] for call in unit.attack.call_args_list]


def _attack_cmd():
    return Command(
        command_type=CommandType.ATTACK, target_pos=Point2((100.0, 100.0))
    )


def test_unit_level_gate_distinguishes_roach_from_hydra():
    bl = _broodlord(tag=1, x=60.0, y=50.0)
    hatch = _hatch(tag=2, x=62.0, y=50.0)
    roach = _roach(tag=10, x=55.0, y=50.0)
    hydra = _hydra(tag=11, x=55.0, y=51.0)

    # Pack-level says "attackable" as soon as one Hydra is around...
    assert pack_can_hit_enemy([roach, hydra], bl) is True
    # ...but the Roach itself still cannot shoot it.
    assert unit_can_hit_enemy(roach, bl) is False
    assert unit_can_hit_enemy(hydra, bl) is True

    assert resolve_unit_attack_target(hydra, bl, [bl, hatch]) is bl
    assert resolve_unit_attack_target(roach, bl, [bl, hatch]) is hatch
    # Nothing on the ground nearby → no hard target at all (attack-move).
    assert resolve_unit_attack_target(roach, bl, [bl]) is None


def test_lifted_building_is_a_flyer_and_never_the_siege_objective():
    """Floating Barracks: a structure, but Roaches cannot shoot it."""
    home = Point2((10.0, 50.0))
    roaches = [_roach(tag=i, x=55.0 + 0.2 * i, y=50.0) for i in range(1, 9)]
    rax = _building(UnitTypeId.BARRACKSFLYING, tag=90, x=62.0, y=50.0, flying=True)
    depot = _building(UnitTypeId.SUPPLYDEPOT, tag=91, x=75.0, y=50.0)

    assert enemy_requires_anti_air(rax) is True
    assert pack_can_hit_enemy(roaches, rax) is False
    # The lifted Barracks is the building closest to home — must still lose.
    assert select_objective_focus([rax, depot], roaches, home=home) is depot

    bot = _bot(roaches, [], structures=[rax, depot], home=home)
    ctrl = StubCombatController()
    ctrl.apply(bot, _attack_cmd())

    for r in roaches:
        assert rax not in _attack_targets(r)
        assert depot in _attack_targets(r)


def test_sticky_focus_dropped_when_building_lifts_off():
    home = Point2((10.0, 50.0))
    roaches = [_roach(tag=i, x=55.0 + 0.2 * i, y=50.0) for i in range(1, 9)]
    rax = _building(UnitTypeId.BARRACKSFLYING, tag=90, x=62.0, y=50.0, flying=True)
    depot = _building(UnitTypeId.SUPPLYDEPOT, tag=91, x=66.0, y=50.0)
    bot = _bot(roaches, [], structures=[rax, depot], home=home)
    ctrl = StubCombatController()
    # Was being sieged while it still stood on the ground.
    ctrl._focus_tag = rax.tag
    ctrl._fight_committed = True

    ctrl.apply(bot, _attack_cmd())

    assert ctrl._focus_tag == depot.tag
    for r in roaches:
        assert rax not in _attack_targets(r)


def test_sticky_harass_dropped_when_target_becomes_flyer():
    """A peel target that took off (Viking) must not stay the harass target."""
    home = Point2((10.0, 50.0))
    roaches = [_roach(tag=i, x=55.0 + 0.2 * i, y=50.0) for i in range(1, 9)]
    hatch = _hatch(tag=91, x=62.0, y=50.0)
    viking = _flyer(
        UnitTypeId.VIKINGFIGHTER, tag=92, x=58.0, y=52.0, ground_dps=0.0
    )
    bot = _bot(roaches, [viking], structures=[hatch], home=home)
    ctrl = StubCombatController()
    ctrl._focus_tag = hatch.tag
    ctrl._harass_tag = viking.tag  # latched while it was a landed Viking
    ctrl._fight_committed = True

    ctrl.apply(bot, _attack_cmd())

    assert ctrl._harass_tag is None
    for r in roaches:
        assert viking not in _attack_targets(r)
        assert hatch in _attack_targets(r)


def test_mixed_pack_roaches_take_ground_target_while_hydras_shoot_flyer():
    """One Hydra must not make the Void Ray a target for the Roaches."""
    roaches = [_roach(tag=i, x=55.0 + 0.2 * i, y=50.0) for i in range(1, 7)]
    hydras = [_hydra(tag=20 + i, x=55.0 + 0.2 * i, y=51.0) for i in range(4)]
    voidray = _flyer(UnitTypeId.VOIDRAY, tag=90, x=58.0, y=50.0)
    pylon = _building(UnitTypeId.PYLON, tag=91, x=60.0, y=52.0)
    bot = _bot(roaches + hydras, [voidray], structures=[pylon])
    ctrl = StubCombatController()

    ctrl.apply(bot, _attack_cmd())

    for h in hydras:
        assert _attack_targets(h) == [voidray]
    for r in roaches:
        assert _attack_targets(r) == [pylon]


def test_mixed_pack_roaches_attack_move_when_only_flyers_around():
    roaches = [_roach(tag=i, x=55.0 + 0.2 * i, y=50.0) for i in range(1, 7)]
    hydras = [_hydra(tag=20 + i, x=55.0 + 0.2 * i, y=51.0) for i in range(4)]
    voidray = _flyer(UnitTypeId.VOIDRAY, tag=90, x=58.0, y=50.0)
    bot = _bot(roaches + hydras, [voidray])
    ctrl = StubCombatController()

    ctrl.apply(bot, _attack_cmd())

    for r in roaches:
        targets = _attack_targets(r)
        assert targets, "Roaches stay with the pack (attack-move), not idle"
        # Attack-move to a point — SC2 ignores air for ground-only weapons.
        assert all(isinstance(t, Point2) for t in targets)


def test_defend_command_mixed_army_roaches_not_ordered_onto_mutalisk():
    home = Point2((10.0, 50.0))
    roaches = [_roach(tag=i, x=14.0 + 0.3 * i, y=50.0) for i in range(1, 5)]
    hydras = [_hydra(tag=20 + i, x=14.0 + 0.3 * i, y=51.0) for i in range(2)]
    muta = _flyer(UnitTypeId.MUTALISK, tag=90, x=15.0, y=52.0)
    bot = _bot(roaches + hydras, [muta], home=home)
    ctrl = StubCombatController()

    ctrl.apply(bot, Command(command_type=CommandType.DEFEND, target_pos=home))

    for h in hydras:
        assert _attack_targets(h) == [muta]
    for r in roaches:
        assert muta not in _attack_targets(r)


def test_home_defense_under_attack_cmd_mixed_army_roaches_skip_mutalisk():
    home = Point2((10.0, 50.0))
    roaches = [_roach(tag=i, x=14.0 + 0.3 * i, y=50.0) for i in range(1, 5)]
    hydras = [_hydra(tag=20 + i, x=14.0 + 0.3 * i, y=51.0) for i in range(2)]
    muta = _flyer(UnitTypeId.MUTALISK, tag=90, x=15.0, y=52.0)
    bot = _bot(roaches + hydras, [muta], home=home)
    ctrl = StubCombatController()

    ctrl.apply(bot, _attack_cmd())

    for h in hydras:
        assert _attack_targets(h) == [muta]
    for r in roaches:
        assert muta not in _attack_targets(r)


def test_flyer_only_home_raid_does_not_release_ground_tip():
    """
    Mutalisks over the hatch are not a raid a Ling pack can 'defend' against.

    Treating them as home defense cancelled the wave hold and attack-moved
    three leftover Lings across the map.
    """
    home = Point2((10.0, 50.0))
    lings = [_ling(tag=i, x=12.0 + 0.3 * i, y=50.0) for i in range(1, 4)]
    muta = _flyer(UnitTypeId.MUTALISK, tag=90, x=13.0, y=52.0)
    bot = _bot(lings, [muta], home=home)
    ctrl = StubCombatController()
    ctrl.army_crushed = True
    ctrl._holding_for_wave = True
    ctrl._attack_peak_ready = 8

    ctrl.apply(bot, _attack_cmd())

    for ling in lings:
        assert not ling.attack.called
        assert ling.move.called


def test_roaches_do_not_stutter_step_away_from_unattackable_flyer():
    """Kiting a Void Ray it cannot shoot only halves the siege damage."""
    roaches = [_roach(tag=i, x=55.0 + 0.2 * i, y=50.0) for i in range(1, 9)]
    for r in roaches:
        r.weapon_cooldown = 10.0  # just fired at the Hatchery
    voidray = _flyer(UnitTypeId.VOIDRAY, tag=90, x=57.0, y=51.0)
    hatch = _hatch(tag=91, x=60.0, y=50.0)
    bot = _bot(roaches, [voidray], structures=[hatch])
    ctrl = StubCombatController()

    ctrl.apply(bot, _attack_cmd())

    for r in roaches:
        assert not r.move.called
        assert _attack_targets(r) == [hatch]


def test_unattackable_flyers_do_not_keep_the_wave_hold():
    """No Ling wave is ever 'big enough' for Void Rays — do not wait for one."""
    home = Point2((10.0, 50.0))
    lings = [_ling(tag=i, x=60.0 + 0.2 * i, y=50.0) for i in range(1, 13)]
    voidrays = [
        _flyer(UnitTypeId.VOIDRAY, tag=90 + i, x=64.0, y=50.0 + i)
        for i in range(2)
    ]
    nexus = _building(UnitTypeId.NEXUS, tag=80, x=68.0, y=50.0)
    bot = _bot(lings, voidrays, structures=[nexus], home=home)
    ctrl = StubCombatController()
    ctrl._holding_for_wave = True
    ctrl._wave_threat_count = 2
    ctrl._wave_threat_power = 5000.0

    assert enemy_combat_snapshot(voidrays, lings) == (0, 0.0)
    assert enemy_combat_snapshot(voidrays)[0] == 2  # unfiltered legacy view

    ctrl.apply(bot, _attack_cmd())

    assert ctrl._holding_for_wave is False
    for ling in lings:
        assert _attack_targets(ling) == [nexus]


@pytest.mark.parametrize(
    "flyer_type",
    [
        UnitTypeId.BROODLORD,
        UnitTypeId.MUTALISK,
        UnitTypeId.VOIDRAY,
        UnitTypeId.BANSHEE,
        UnitTypeId.OVERLORD,
    ],
)
@pytest.mark.parametrize("command_type", [CommandType.ATTACK, CommandType.DEFEND])
def test_ground_pack_never_hard_targets_any_flyer_over_many_frames(
    flyer_type, command_type
):
    """Sweep: sticky latches from earlier frames must not leak a flyer either."""
    home = Point2((10.0, 50.0))
    roaches = [_roach(tag=i, x=14.0 + 0.3 * i, y=50.0) for i in range(1, 9)]
    lings = [_ling(tag=20 + i, x=14.0 + 0.3 * i, y=51.0) for i in range(1, 5)]
    flyers = [
        _flyer(flyer_type, tag=90 + i, x=16.0 + i, y=52.0) for i in range(2)
    ]
    hatch = _hatch(tag=80, x=30.0, y=50.0)
    bot = _bot(roaches + lings, flyers, structures=[hatch], home=home)
    ctrl = StubCombatController()
    cmd = Command(
        command_type=command_type,
        target_pos=home if command_type == CommandType.DEFEND else Point2((100.0, 100.0)),
    )

    for _ in range(8):
        ctrl.apply(bot, cmd)

    assert ctrl._focus_tag not in {f.tag for f in flyers}
    assert ctrl._harass_tag not in {f.tag for f in flyers}
    for u in roaches + lings:
        for tgt in _attack_targets(u):
            assert tgt not in flyers
