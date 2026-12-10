"""L33–L38: ground-only Brood Lord push (ignore Broodlings, flank, multiprong, Spores)."""

from types import SimpleNamespace
from unittest.mock import MagicMock

from sc2.ids.ability_id import AbilityId
from sc2.ids.unit_typeid import UnitTypeId
from sc2.ids.upgrade_id import UpgradeId
from sc2.position import Point2

from src.agent.commands import Command, CommandType
from src.runtime.stub_combat_controller import (
    StubCombatController,
    enemy_detector_near,
    flank_point_around_air,
    ground_only_brood_lord_multiprong,
    select_all_in_objective,
    unhittable_air_near_pack,
)


def _unit(
    tag,
    type_id,
    x,
    y,
    *,
    health=145.0,
    structure=False,
    flying=False,
    ground_dps=11.2,
    ground_range=4.0,
    air_dps=0.0,
):
    u = MagicMock()
    u.tag = tag
    u.type_id = type_id
    u.is_structure = structure
    u.is_worker = False
    u.is_flying = flying
    u.position = Point2((x, y))
    u.health = health
    u.health_max = health
    u.shield = 0.0
    u.shield_max = 0.0
    u.ground_dps = ground_dps
    u.ground_range = ground_range
    u.air_dps = air_dps
    u.air_range = 0.0
    u.armor = 0.0
    u.armor_upgrade_level = 0
    u.bonus_damage = None
    u.weapon_cooldown = 0.0
    u.real_speed = 3.15
    u.is_burrowed = False
    u.attack = MagicMock(return_value=("atk", tag))
    u.move = MagicMock(return_value=("move", tag))
    u.distance_to = lambda other, _p=Point2((x, y)): _p.distance_to(
        other if isinstance(other, Point2) else other.position
    )
    return u


def _roach(tag, x, y):
    return _unit(tag, UnitTypeId.ROACH, x, y)


def _hatch(tag, x, y):
    return _unit(
        tag,
        UnitTypeId.HATCHERY,
        x,
        y,
        health=1500.0,
        structure=True,
        ground_dps=0.0,
        ground_range=0.0,
    )


def _spore(tag, x, y):
    return _unit(
        tag,
        UnitTypeId.SPORECRAWLER,
        x,
        y,
        health=400.0,
        structure=True,
        ground_dps=0.0,
        ground_range=0.0,
        air_dps=15.0,
    )


def _broodlord(tag, x, y):
    return _unit(
        tag,
        UnitTypeId.BROODLORD,
        x,
        y,
        health=225.0,
        flying=True,
        ground_dps=0.0,
        ground_range=0.0,
        air_dps=0.0,
    )


def _broodling(tag, x, y):
    return _unit(
        tag,
        UnitTypeId.BROODLING,
        x,
        y,
        health=30.0,
        ground_dps=7.0,
        ground_range=0.1,
    )


def _bot(units, enemies, *, home=Point2((10.0, 50.0)), upgrades=None):
    th = SimpleNamespace(position=home)
    townhalls = MagicMock()
    townhalls.exists = True
    townhalls.first = th
    townhalls.__iter__ = lambda self: iter([th])
    state = SimpleNamespace(upgrades=set(upgrades or ()))
    return SimpleNamespace(
        units=units,
        workers=[],
        enemy_units=[e for e in enemies if not e.is_structure],
        enemy_structures=[e for e in enemies if e.is_structure],
        townhalls=townhalls,
        start_location=home,
        has_creep=lambda p: True,
        state=state,
        mineral_field=[],
        all_units=[],
        do=MagicMock(),
    )


def test_push_ignores_broodlings_mid_map():
    """L33: all-in sieges the Hatch, never a-moves onto Broodlings."""
    home = Point2((10.0, 50.0))
    roaches = [_roach(10 + i, 70.0 + 0.2 * i, 50.0) for i in range(8)]
    hatch = _hatch(200, 95.0, 50.0)
    broodlings = [_broodling(300 + i, 72.0, 50.0 + 0.3 * i) for i in range(4)]
    bl = _broodlord(400, 80.0, 55.0)
    bot = _bot(roaches, [hatch, bl] + broodlings, home=home)
    ctrl = StubCombatController()
    ctrl._all_in = True
    ctrl._all_in_engaged = True
    ctrl._focus_tag = 200
    cmd = Command(command_type=CommandType.ATTACK, target_pos=Point2((100.0, 50.0)))
    ctrl.apply(bot, cmd)

    for r in roaches:
        r.attack.assert_called()
        tgt = r.attack.call_args[0][0]
        assert tgt is hatch or (
            isinstance(tgt, Point2)
        ), f"unexpected target {tgt}"
        assert tgt not in broodlings


def test_ground_only_air_on_path_bruteforces_base():
    """L34: unhittable air mid-map does not freeze the ball for cohesion."""
    home = Point2((10.0, 50.0))
    # Stretched pack (would form up without air_block).
    tip = [_roach(10 + i, 60.0 + 0.2 * i, 50.0) for i in range(4)]
    tail = [_roach(20 + i, 40.0 + 0.2 * i, 50.0) for i in range(4)]
    hatch = _hatch(200, 100.0, 50.0)
    bl = _broodlord(400, 55.0, 50.0)
    bot = _bot(tip + tail, [hatch, bl], home=home)
    ctrl = StubCombatController()
    ctrl._all_in = True
    ctrl._all_in_engaged = False
    cmd = Command(command_type=CommandType.ATTACK, target_pos=Point2((100.0, 50.0)))
    ctrl.apply(bot, cmd)

    assert ctrl._all_in_engaged is True
    # Must not have regrouped onto pack centroid (move-only form-up).
    form_only = all(
        (not r.attack.called) and r.move.called for r in tip + tail
    )
    assert form_only is False


def test_ground_only_flanks_around_enemy_air():
    """L35: march point is pushed off the air cloud."""
    origin = Point2((40.0, 50.0))
    goal = Point2((100.0, 50.0))
    air = [_broodlord(1, 70.0, 50.0)]
    flank = flank_point_around_air(origin, goal, air)
    assert isinstance(flank, Point2)
    air_cen = Point2((70.0, 50.0))
    mid = Point2((70.0, 50.0))  # straight path sits under the cloud
    assert float(flank.distance_to(air_cen)) >= float(mid.distance_to(air_cen))
    # Flank should sit off the straight mid-path.
    assert abs(float(flank.y) - 50.0) > 5.0


def test_ground_only_burrow_move_past_air_without_detector():
    """L35: Claws Roaches burrow-move past Brood Lords when no detector."""
    home = Point2((10.0, 50.0))
    roaches = [_roach(10 + i, 50.0 + 0.2 * i, 50.0) for i in range(8)]
    hatch = _hatch(200, 110.0, 50.0)
    bl = _broodlord(400, 55.0, 50.0)
    bot = _bot(
        roaches,
        [hatch, bl],
        home=home,
        upgrades={UpgradeId.TUNNELINGCLAWS, UpgradeId.BURROW},
    )
    ctrl = StubCombatController()
    ctrl._all_in = True
    ctrl._all_in_engaged = False
    cmd = Command(command_type=CommandType.ATTACK, target_pos=Point2((110.0, 50.0)))
    ctrl.apply(bot, cmd)

    assert unhittable_air_near_pack([hatch, bl], roaches)
    # At least one Roach burrowed (AbilityId.BURROWDOWN_ROACH via unit call).
    burrowed = any(
        any(
            c.args and c.args[0] is AbilityId.BURROWDOWN_ROACH
            for c in r.call_args_list
        )
        for r in roaches
    )
    moved = any(r.move.called for r in roaches)
    assert burrowed is True
    assert moved is True


def test_no_burrow_path_under_spore_vision():
    """L38: Spore near the path blocks burrow transit."""
    spore = _spore(50, 80.0, 50.0)
    assert enemy_detector_near(Point2((80.0, 50.0)), [spore]) is True
    assert enemy_detector_near(Point2((20.0, 20.0)), [spore]) is False


def _mutalisk(tag, x, y):
    return _unit(
        tag,
        UnitTypeId.MUTALISK,
        x,
        y,
        health=120.0,
        flying=True,
        ground_dps=9.0,
        ground_range=3.0,
        air_dps=9.0,
    )


def test_brood_lord_splits_packs_per_base():
    """L36: Claws + Brood Lords + ≥2 Hatch → multiprong wing marches."""
    home = Point2((10.0, 50.0))
    roaches = [_roach(10 + i, 50.0 + 0.15 * i, 50.0) for i in range(14)]
    main = _hatch(200, 100.0, 50.0)
    nat = _hatch(201, 100.0, 80.0)
    bl = _broodlord(400, 70.0, 60.0)
    assert ground_only_brood_lord_multiprong(
        [main, nat, bl], roaches, claws=True
    )
    bot = _bot(
        roaches,
        [main, nat, bl],
        home=home,
        upgrades={UpgradeId.TUNNELINGCLAWS, UpgradeId.BURROW},
    )
    ctrl = StubCombatController()
    ctrl._all_in = True
    ctrl._all_in_engaged = False
    cmd = Command(command_type=CommandType.ATTACK, target_pos=Point2((100.0, 50.0)))
    ctrl.apply(bot, cmd)

    marches = set(ctrl._mop_march_by_tag.values())
    assert len(marches) >= 2


def test_mutalisks_enable_ground_only_multiprong():
    """L36: Mutas anywhere (even far from pack) + ≥2 bases → multiprong."""
    roaches = [_roach(10 + i, 50.0 + 0.15 * i, 50.0) for i in range(14)]
    main = _hatch(200, 100.0, 50.0)
    nat = _hatch(201, 100.0, 80.0)
    # Mutas raiding home — far from the Roach ball mid-map.
    mutas = [_mutalisk(400 + i, 12.0 + 0.3 * i, 12.0) for i in range(6)]
    assert ground_only_brood_lord_multiprong(
        [main, nat, *mutas], roaches, claws=True
    )
    # No Claws → no multiprong.
    assert not ground_only_brood_lord_multiprong(
        [main, nat, *mutas], roaches, claws=False
    )


def test_spore_high_focus_only_under_brood_lord_multiprong():
    """L37: Spores beat Hatch only when prefer_spores (L36) is on."""
    pack = [_roach(i, 70.0 + 0.2 * i, 50.0) for i in range(1, 9)]
    hatch = _hatch(100, 80.0, 50.0)
    spore = _spore(101, 78.0, 52.0)
    # Default siege: townhall first.
    assert select_all_in_objective([hatch, spore], pack) is hatch
    # Multiprong Spore focus.
    assert (
        select_all_in_objective([hatch, spore], pack, prefer_spores=True)
        is spore
    )
