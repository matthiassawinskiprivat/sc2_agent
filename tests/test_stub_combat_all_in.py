"""Rebound all-in: whole army sieges buildings; no peel; flyer-blind."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2

from src.agent.commands import Command, CommandType
from src.runtime.mining_controller import NoOpMiningController
from src.runtime.stub_combat_controller import (
    StubCombatController,
    select_all_in_objective,
)
from src.teacher.executor import TeacherExecutor


def _unit(
    tag,
    type_id,
    x,
    y,
    *,
    health=145.0,
    structure=False,
    worker=False,
    flying=False,
    ground_dps=11.2,
    ground_range=4.0,
    air_dps=0.0,
):
    u = MagicMock()
    u.tag = tag
    u.type_id = type_id
    u.is_structure = structure
    u.is_worker = worker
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
    u.attack = MagicMock(return_value=("atk", tag))
    u.move = MagicMock(return_value=("move", tag))
    u.distance_to = lambda other, _p=Point2((x, y)): _p.distance_to(
        other if isinstance(other, Point2) else other.position
    )
    return u


def _roach(tag, x, y):
    return _unit(tag, UnitTypeId.ROACH, x, y)


def _ling(tag, x, y):
    return _unit(
        tag,
        UnitTypeId.ZERGLING,
        x,
        y,
        health=35.0,
        ground_dps=7.14,
        ground_range=0.1,
    )


def _nexus(tag, x, y):
    return _unit(
        tag,
        UnitTypeId.NEXUS,
        x,
        y,
        health=1000.0,
        structure=True,
        ground_dps=0.0,
        ground_range=0.0,
    )


def _pylon(tag, x, y):
    return _unit(
        tag,
        UnitTypeId.PYLON,
        x,
        y,
        health=200.0,
        structure=True,
        ground_dps=0.0,
        ground_range=0.0,
    )


def _stalker(tag, x, y):
    return _unit(
        tag,
        UnitTypeId.STALKER,
        x,
        y,
        health=80.0,
        ground_dps=9.7,
        ground_range=6.0,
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


def _bot(units, enemies, *, home=Point2((10.0, 50.0)), structures=None):
    th = SimpleNamespace(position=home)
    townhalls = MagicMock()
    townhalls.exists = True
    townhalls.first = th
    townhalls.__iter__ = lambda self: iter([th])
    structs = list(structures or [])
    return SimpleNamespace(
        units=units,
        workers=[],
        enemy_units=[e for e in enemies if not e.is_structure],
        enemy_structures=structs
        or [e for e in enemies if e.is_structure],
        townhalls=townhalls,
        start_location=home,
        has_creep=lambda p: True,
        mineral_field=[],
        all_units=[],
        do=MagicMock(),
    )


def test_all_in_objective_prefers_townhall_over_nearby_army():
    """Mobile defenders must not pull the siege off the Nexus."""
    pack = [_roach(i, 70.0 + 0.2 * i, 50.0) for i in range(1, 9)]
    nexus = _nexus(100, 90.0, 50.0)
    stalker = _stalker(101, 72.0, 50.0)  # right next to the pack
    pylon = _pylon(102, 88.0, 52.0)
    picked = select_all_in_objective([nexus, stalker, pylon], pack)
    assert picked is nexus


def test_all_in_prefers_expo_townhall_over_main():
    """L22: single-ball prefers known expo over main when both are visible."""
    pack = [_roach(i, 70.0 + 0.2 * i, 50.0) for i in range(1, 9)]
    natural = _nexus(100, 72.0, 50.0)  # right next to pack
    main = _nexus(101, 95.0, 50.0)
    main_start = Point2((95.0, 50.0))
    picked = select_all_in_objective(
        [natural, main],
        pack,
        sticky_tag=101,  # sticky main must lose while expo stands
        objective=main_start,
    )
    assert picked is natural


def test_all_in_objective_keeps_sticky_building():
    pack = [_roach(i, 70.0 + 0.2 * i, 50.0) for i in range(1, 5)]
    nexus = _nexus(100, 90.0, 50.0)
    pylon = _pylon(102, 72.0, 50.0)  # closer, but sticky wins
    picked = select_all_in_objective(
        [nexus, pylon], pack, sticky_tag=100
    )
    assert picked is nexus


def test_all_in_objective_skips_unshootable_flyer_buildings():
    pack = [_roach(i, 70.0 + 0.2 * i, 50.0) for i in range(1, 5)]
    lifted = _unit(
        100,
        UnitTypeId.COMMANDCENTER,
        75.0,
        50.0,
        health=1500.0,
        structure=True,
        flying=True,
        ground_dps=0.0,
        ground_range=0.0,
    )
    nexus = _nexus(101, 95.0, 50.0)
    picked = select_all_in_objective([lifted, nexus], pack)
    assert picked is nexus


def test_engage_army_true_starts_roach_all_in():
    """L20: attack-gate PUSH_MAIN (engage_army=True) all-ins the Roach ball."""
    home = Point2((10.0, 50.0))
    roaches = [_roach(10 + i, 20.0 + 0.3 * i, 50.0) for i in range(12)]
    nexus = _nexus(200, 90.0, 50.0)
    bot = _bot(roaches, [nexus], home=home)
    ctrl = StubCombatController()
    cmd = Command(
        command_type=CommandType.ATTACK,
        target_pos=Point2((100.0, 50.0)),
        engage_army=True,
    )
    ctrl.apply(bot, cmd)

    assert ctrl.all_in_active is True
    assert any(r.attack.called for r in roaches)


def _bane(tag, x, y):
    return _unit(
        tag,
        UnitTypeId.BANELING,
        x,
        y,
        health=30.0,
        ground_dps=20.0,
        ground_range=0.25,
    )


def _bot_with_bane_nest(units, enemies, *, home=Point2((10.0, 50.0))):
    bot = _bot(units, enemies, home=home)
    nest = _unit(
        900,
        UnitTypeId.BANELINGNEST,
        home.x + 2.0,
        home.y,
        health=400.0,
        structure=True,
        ground_dps=0.0,
        ground_range=0.0,
    )
    nest.is_ready = True
    ready = MagicMock()
    ready.exists = True
    ready.__iter__ = lambda self: iter([nest])
    ready.__len__ = lambda self: 1
    group = MagicMock()
    group.ready = ready
    bot.structures = MagicMock(return_value=group)
    return bot


def test_engage_army_true_starts_bane_all_in():
    """L45: attack-gate ling/bane push latches all-in (not home-park Banelings)."""
    home = Point2((10.0, 50.0))
    lings = [_ling(i, 18.0 + 0.2 * i, 50.0) for i in range(1, 9)]
    banes = [_bane(100 + i, 19.0 + 0.2 * i, 50.0) for i in range(6)]
    cc = _unit(
        200,
        UnitTypeId.COMMANDCENTER,
        90.0,
        50.0,
        health=1500.0,
        structure=True,
        ground_dps=0.0,
        ground_range=0.0,
    )
    bot = _bot_with_bane_nest(lings + banes, [cc], home=home)
    ctrl = StubCombatController()
    # Stale wave-hold used to yank Banelings home while Lings marched.
    ctrl._holding_for_wave = True
    cmd = Command(
        command_type=CommandType.ATTACK,
        target_pos=Point2((100.0, 50.0)),
        engage_army=True,
    )
    ctrl.apply(bot, cmd)

    assert ctrl.all_in_active is True
    assert any(b.attack.called or b.move.called for b in banes)


def test_bane_all_in_commits_banelings_with_lings():
    """L45: Banelings are ordered forward with the ling ball, not left at home."""
    home = Point2((10.0, 50.0))
    lings = [_ling(i, 40.0 + 0.2 * i, 50.0) for i in range(1, 10)]
    banes = [_bane(100 + i, 41.0 + 0.2 * i, 50.0) for i in range(8)]
    cc = _unit(
        200,
        UnitTypeId.COMMANDCENTER,
        90.0,
        50.0,
        health=1500.0,
        structure=True,
        ground_dps=0.0,
        ground_range=0.0,
    )
    bot = _bot_with_bane_nest(lings + banes, [cc], home=home)
    ctrl = StubCombatController()
    cmd = Command(
        command_type=CommandType.ATTACK,
        target_pos=Point2((100.0, 50.0)),
        engage_army=True,
    )
    ctrl.apply(bot, cmd)

    assert ctrl.all_in_active is True
    for b in banes:
        assert b.attack.called or b.move.called, "Baneling must leave with the wave"
        if b.move.called:
            dest = b.move.call_args[0][0]
            # Must not be ordered back to the home hatch.
            if isinstance(dest, Point2):
                assert float(dest.distance_to(home)) > 5.0


def test_engage_army_false_does_not_auto_all_in():
    """Tip-12 / harass must not latch the rebound all-in."""
    home = Point2((10.0, 50.0))
    roaches = [_roach(10 + i, 20.0 + 0.3 * i, 50.0) for i in range(12)]
    nexus = _nexus(200, 90.0, 50.0)
    bot = _bot(roaches, [nexus], home=home)
    ctrl = StubCombatController()
    cmd = Command(
        command_type=CommandType.ATTACK,
        target_pos=Point2((100.0, 50.0)),
        engage_army=False,
        detachment_size=12,
    )
    ctrl.apply(bot, cmd)

    assert ctrl.all_in_active is False


def test_rebound_all_in_commits_every_body_onto_building():
    """Clustered Roach wave after crush → all_in; Lings + Roaches siege Nexus."""
    home = Point2((10.0, 50.0))
    lings = [_ling(i, 14.0 + 0.2 * i, 50.0) for i in range(1, 4)]
    roaches = [_roach(10 + i, 15.0 + 0.2 * i, 50.0) for i in range(8)]
    nexus = _nexus(200, 90.0, 50.0)
    stalker = _stalker(201, 60.0, 50.0)
    bot = _bot(lings + roaches, [stalker, nexus], home=home)
    ctrl = StubCombatController()
    ctrl.army_crushed = True
    ctrl._holding_for_wave = False
    ctrl._wave_threat_power = 1.0
    cmd = Command(command_type=CommandType.ATTACK, target_pos=Point2((100.0, 50.0)))
    ctrl.apply(bot, cmd)

    assert ctrl.all_in_active is True
    for u in lings + roaches:
        u.attack.assert_called()
        tgt = u.attack.call_args[0][0]
        # Siege the building — not the mid-map Stalker as pack focus.
        assert tgt is nexus or tgt is stalker
    # At least one order must be the Nexus (objective).
    assert any(
        u.attack.called and u.attack.call_args[0][0] is nexus
        for u in lings + roaches
    )


def test_all_in_ignores_broodlord_and_keeps_sieging_building():
    home = Point2((10.0, 50.0))
    # Already engaged at the enemy base.
    roaches = [_roach(10 + i, 85.0 + 0.2 * i, 50.0) for i in range(8)]
    nexus = _nexus(200, 92.0, 50.0)
    broodlord = _broodlord(201, 88.0, 55.0)
    # Broodlord air_dps via type fallback — mark can_attack_ground if needed.
    broodlord.can_attack_ground = True
    bot = _bot(roaches, [broodlord, nexus], home=home)
    ctrl = StubCombatController()
    ctrl._all_in = True
    ctrl._all_in_engaged = True
    ctrl.army_crushed = True
    ctrl._focus_tag = 200
    cmd = Command(command_type=CommandType.ATTACK, target_pos=Point2((100.0, 50.0)))
    ctrl.apply(bot, cmd)

    assert ctrl.all_in_active is True
    for r in roaches:
        r.attack.assert_called()
        assert r.attack.call_args[0][0] is not broodlord


@pytest.mark.asyncio
async def test_executor_keeps_attack_while_all_in_active():
    """Strategy drops ATTACK mid-siege (Roach count < 8) — all-in stays latched."""
    home = Point2((10.0, 50.0))
    roaches = [_roach(10 + i, 85.0 + 0.2 * i, 50.0) for i in range(8)]
    nexus = _nexus(200, 92.0, 50.0)
    bot = _bot(roaches, [nexus], home=home)
    ex = TeacherExecutor(mining=NoOpMiningController())
    ex.combat._all_in = True
    ex.combat._all_in_engaged = True
    ex.combat.army_crushed = True
    ex._last_attack_cmd = Command(
        command_type=CommandType.ATTACK, target_pos=Point2((100.0, 50.0))
    )
    mine = Command(command_type=CommandType.MINE, target_pos=home)
    await ex.apply(bot, macro=None, standing=[mine])

    assert ex._standing_combat is not None
    assert ex._standing_combat.command_type == CommandType.ATTACK
    assert ex.combat.all_in_active is True
    assert any(r.attack.called for r in roaches)
