"""force_forward ling dive must march on the enemy MAIN, not camp the natural."""

from types import SimpleNamespace
from unittest.mock import MagicMock

from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2

from src.agent.commands import Command, CommandType
from src.runtime.stub_combat_controller import (
    StubCombatController,
    _FORCE_FORWARD_ARRIVAL_RADIUS,
    _FORCE_FORWARD_FORM_UP_RADIUS,
    _FORCE_FORWARD_STAGING_DIST,
    _MIN_WORKER_COMMIT_COUNT,
    force_forward_dive_floor,
    force_forward_full_worker_commit,
    force_forward_staging_point,
    select_objective_focus,
    select_worker_harass_focus,
)


def _unit(*, tag: int, type_id, x: float, y: float, worker: bool = False):
    u = MagicMock()
    u.tag = tag
    u.type_id = type_id
    u.is_structure = type_id in (
        UnitTypeId.NEXUS,
        UnitTypeId.HATCHERY,
        UnitTypeId.COMMANDCENTER,
    )
    u.is_worker = worker
    u.is_light = True
    u.is_armored = False
    u.is_biological = True
    u.is_mechanical = False
    u.position = Point2((x, y))
    u.health = 35.0 if worker else 1000.0
    u.health_max = 35.0 if worker else 1000.0
    u.shield = 0.0
    u.ground_dps = 7.14 if not u.is_structure else 0.0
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


def _ling(*, tag: int, x: float, y: float):
    return _unit(tag=tag, type_id=UnitTypeId.ZERGLING, x=x, y=y)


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
        enemy_units=[e for e in enemies if not e.is_structure],
        enemy_structures=[e for e in enemies if e.is_structure],
        has_creep=lambda p: True,
        game_info=SimpleNamespace(map_ramps=[ramp]),
        unit_tags_received_action=set(),
    )


def test_objective_focus_ignores_natural_when_diving_main():
    main = Point2((100.0, 100.0))
    natural_nexus = _unit(tag=1, type_id=UnitTypeId.NEXUS, x=80.0, y=50.0)
    main_probe = _unit(
        tag=2, type_id=UnitTypeId.PROBE, x=102.0, y=100.0, worker=True
    )
    lings = [_ling(tag=10, x=70.0, y=55.0)]
    focus = select_objective_focus(
        [natural_nexus, main_probe],
        lings,
        home=Point2((10.0, 10.0)),
        objective=main,
    )
    assert focus is main_probe


def test_objective_focus_skips_natural_nexus_without_main_workers():
    main = Point2((100.0, 100.0))
    natural_nexus = _unit(tag=1, type_id=UnitTypeId.NEXUS, x=80.0, y=50.0)
    zealot = _unit(tag=2, type_id=UnitTypeId.ZEALOT, x=82.0, y=52.0)
    lings = [_ling(tag=10, x=78.0, y=50.0)]
    focus = select_objective_focus(
        [natural_nexus, zealot],
        lings,
        home=Point2((10.0, 10.0)),
        objective=main,
    )
    assert focus is None


def test_worker_harass_prefers_main_not_outer_natural():
    main = Point2((100.0, 100.0))
    nat_probe = _unit(tag=1, type_id=UnitTypeId.PROBE, x=80.0, y=50.0, worker=True)
    main_probe = _unit(
        tag=2, type_id=UnitTypeId.PROBE, x=102.0, y=100.0, worker=True
    )
    lings = [_ling(tag=10, x=60.0, y=60.0)]
    # Without objective: outer-from-home prefers natural.
    outer = select_worker_harass_focus(
        [nat_probe, main_probe], lings, home=Point2((10.0, 10.0))
    )
    assert outer is nat_probe
    # With objective: main mineral line.
    dive = select_worker_harass_focus(
        [nat_probe, main_probe],
        lings,
        home=Point2((10.0, 10.0)),
        objective=main,
    )
    assert dive is main_probe


def test_force_forward_marches_past_natural_to_main():
    home = Point2((10.0, 10.0))
    main = Point2((100.0, 100.0))
    # Pack already formed up at the enemy-front staging pad — must plain-move
    # into the main, not fight the natural screen.
    staging = force_forward_staging_point(main, home)
    lings = [
        _ling(tag=i, x=float(staging.x) + (i % 3) - 1, y=float(staging.y) + (i % 2))
        for i in range(1, 9)
    ]
    natural_nexus = _unit(tag=90, type_id=UnitTypeId.NEXUS, x=80.0, y=50.0)
    # Zealot deep in main — not on the staging pack (abort would otherwise fire).
    zealot = _unit(tag=91, type_id=UnitTypeId.ZEALOT, x=110.0, y=110.0)

    bot = _bot(lings, [natural_nexus, zealot], home=home, enemy_start=main)
    ctrl = StubCombatController()
    ctrl.apply(
        bot,
        Command(
            command_type=CommandType.ATTACK,
            target_pos=main,
            engage_army=True,
            force_forward=True,
        ),
    )
    for u in lings:
        assert u.move.called, "approach phase must move(), not attack-move"
        assert not u.attack.called, "must not engage natural screen mid-path"
        dest = u.move.call_args[0][0]
        assert float(dest.x) == 100.0 and float(dest.y) == 100.0


def test_force_forward_attacks_main_workers_once_inside():
    home = Point2((10.0, 10.0))
    main = Point2((100.0, 100.0))
    lings = [_ling(tag=i, x=98.0 + (i % 2), y=99.0) for i in range(1, 7)]
    natural_nexus = _unit(tag=90, type_id=UnitTypeId.NEXUS, x=80.0, y=50.0)
    nat_probe = _unit(tag=91, type_id=UnitTypeId.PROBE, x=80.0, y=52.0, worker=True)
    main_probe = _unit(tag=92, type_id=UnitTypeId.PROBE, x=102.0, y=100.0, worker=True)

    bot = _bot(
        lings,
        [natural_nexus, nat_probe, main_probe],
        home=home,
        enemy_start=main,
    )
    ctrl = StubCombatController()
    ctrl._fight_committed = True  # mid-dive on the mineral line (past L32 form-up)
    ctrl._worker_full_commit = True  # L1 latched full SCV/drone commit
    ctrl.apply(
        bot,
        Command(
            command_type=CommandType.ATTACK,
            target_pos=main,
            engage_army=True,
            force_forward=True,
        ),
    )
    for u in lings:
        assert u.attack.called
        tgt = u.attack.call_args[0][0]
        assert tgt is main_probe


def test_force_forward_kills_enemy_lings_before_drones():
    """L28: ZvZ — clear enemy Zerglings before peeling onto drones."""
    home = Point2((10.0, 10.0))
    main = Point2((100.0, 100.0))
    own = [_ling(tag=i, x=98.0 + (i % 2), y=99.0) for i in range(1, 7)]
    enemy_lings = [
        _ling(tag=20 + i, x=101.0 + (i % 2), y=100.0) for i in range(4)
    ]
    drones = [
        _unit(
            tag=50 + i,
            type_id=UnitTypeId.DRONE,
            x=104.0,
            y=100.0 + 0.5 * i,
            worker=True,
        )
        for i in range(4)
    ]
    bot = _bot(own, enemy_lings + drones, home=home, enemy_start=main)
    ctrl = StubCombatController()
    ctrl._fight_committed = True
    ctrl.apply(
        bot,
        Command(
            command_type=CommandType.ATTACK,
            target_pos=main,
            engage_army=False,
            force_forward=True,
        ),
    )
    attacked_ling = 0
    attacked_drone = 0
    for u in own:
        assert u.attack.called, "pack in contact must attack, not idle"
        tgt = u.attack.call_args[0][0]
        if tgt in enemy_lings:
            attacked_ling += 1
        if tgt in drones:
            attacked_drone += 1
    assert attacked_ling >= 1, "must hard-target enemy Zerglings"
    assert attacked_drone == 0, "must not peel onto drones while enemy lings live"


def test_force_forward_kills_marines_before_scvs():
    """L31: TvZ dive — finish Marines; do not peel onto SCVs mid-trade."""
    home = Point2((10.0, 10.0))
    main = Point2((100.0, 100.0))
    own = [_ling(tag=i, x=98.0 + (i % 2), y=99.0) for i in range(1, 7)]
    marines = []
    for i in range(3):
        m = _unit(
            tag=30 + i,
            type_id=UnitTypeId.MARINE,
            x=101.0 + (i % 2),
            y=100.0,
        )
        m.ground_dps = 9.8
        m.ground_range = 5.0
        m.health = 45.0
        m.health_max = 45.0
        marines.append(m)
    scvs = [
        _unit(
            tag=60 + i,
            type_id=UnitTypeId.SCV,
            x=104.0,
            y=100.0 + 0.5 * i,
            worker=True,
        )
        for i in range(4)
    ]
    bot = _bot(own, marines + scvs, home=home, enemy_start=main)
    ctrl = StubCombatController()
    ctrl._fight_committed = True
    ctrl.apply(
        bot,
        Command(
            command_type=CommandType.ATTACK,
            target_pos=main,
            engage_army=False,
            force_forward=True,
        ),
    )
    attacked_marine = 0
    attacked_scv = 0
    for u in own:
        assert u.attack.called, "pack in contact must attack, not idle"
        tgt = u.attack.call_args[0][0]
        if tgt in marines:
            attacked_marine += 1
        if tgt in scvs:
            attacked_scv += 1
    assert attacked_marine >= 1, "must hard-target Marines"
    assert attacked_scv == 0, "must not peel onto SCVs while Marines live"


def test_force_forward_spreads_lings_across_workers():
    """L2: do not deathball every Ling onto one SCV."""
    home = Point2((10.0, 10.0))
    main = Point2((100.0, 100.0))
    lings = [_ling(tag=i, x=98.0 + 0.3 * i, y=99.0) for i in range(1, 10)]
    scvs = [
        _unit(
            tag=60 + i,
            type_id=UnitTypeId.SCV,
            x=102.0 + 2.0 * i,
            y=100.0,
            worker=True,
        )
        for i in range(3)
    ]
    bot = _bot(lings, scvs, home=home, enemy_start=main)
    ctrl = StubCombatController()
    ctrl._fight_committed = True
    ctrl._worker_full_commit = True
    ctrl.apply(
        bot,
        Command(
            command_type=CommandType.ATTACK,
            target_pos=main,
            engage_army=True,
            force_forward=True,
        ),
    )
    hit: dict[int, int] = {}
    for u in lings:
        assert u.attack.called
        tgt = u.attack.call_args[0][0]
        assert tgt in scvs
        hit[int(tgt.tag)] = hit.get(int(tgt.tag), 0) + 1
    assert len(hit) >= 2, "must spread across multiple SCVs"
    assert max(hit.values()) <= 5, "no single SCV should soak the whole pack"


def test_force_forward_spreads_lings_across_marines():
    """L31: split across Marines — never all Lings on one while peers free."""
    home = Point2((10.0, 10.0))
    main = Point2((100.0, 100.0))
    own = [_ling(tag=i, x=98.0 + 0.2 * i, y=99.0) for i in range(1, 13)]
    marines = []
    for i in range(3):
        m = _unit(
            tag=30 + i,
            type_id=UnitTypeId.MARINE,
            x=101.0 + 2.5 * i,
            y=100.0,
        )
        m.ground_dps = 9.8
        m.ground_range = 5.0
        m.health = 45.0
        m.health_max = 45.0
        marines.append(m)
    bot = _bot(own, marines, home=home, enemy_start=main)
    ctrl = StubCombatController()
    ctrl._fight_committed = True
    ctrl.apply(
        bot,
        Command(
            command_type=CommandType.ATTACK,
            target_pos=main,
            engage_army=False,
            force_forward=True,
        ),
    )
    hit: dict[int, int] = {}
    for u in own:
        assert u.attack.called
        tgt = u.attack.call_args[0][0]
        assert tgt in marines
        hit[int(tgt.tag)] = hit.get(int(tgt.tag), 0) + 1
    assert len(hit) >= 2, "must split across Marines"
    assert max(hit.values()) < len(own), "must not pile every Ling on one Marine"


def test_force_forward_holds_until_six_lings():
    """L32: fewer than 6 divers → form up at enemy front, do not trickle onto SCVs."""
    home = Point2((10.0, 10.0))
    main = Point2((100.0, 100.0))
    staging = force_forward_staging_point(main, home)
    lings = [_ling(tag=i, x=40.0 + i, y=40.0) for i in range(1, 3)]
    scv = _unit(tag=92, type_id=UnitTypeId.SCV, x=102.0, y=100.0, worker=True)
    bot = _bot(lings, [scv], home=home, enemy_start=main)
    ctrl = StubCombatController()
    ctrl.apply(
        bot,
        Command(
            command_type=CommandType.ATTACK,
            target_pos=main,
            engage_army=False,
            force_forward=True,
        ),
    )
    for u in lings:
        assert u.move.called, "must form up, not dive with 2"
        assert not u.attack.called
        dest = u.move.call_args[0][0]
        # Enemy-front staging — not the mineral line, not own ramp.
        assert float(dest.distance_to(staging)) < 1.0
        assert float(dest.distance_to(main)) >= _FORCE_FORWARD_STAGING_DIST - 1.0
        assert float(dest.distance_to(home)) > 40.0
    assert ctrl._holding_for_wave is True


def test_force_forward_does_not_trickle_two_after_stale_commit():
    """L32: stale `_fight_committed` must not let 2 mid-map Lings keep diving."""
    home = Point2((10.0, 10.0))
    main = Point2((100.0, 100.0))
    staging = force_forward_staging_point(main, home)
    # Leftover tip after a wiped dive — mid-map, not on the mineral line.
    lings = [_ling(tag=i, x=55.0 + i, y=55.0) for i in range(1, 3)]
    scv = _unit(tag=92, type_id=UnitTypeId.SCV, x=102.0, y=100.0, worker=True)
    bot = _bot(lings, [scv], home=home, enemy_start=main)
    ctrl = StubCombatController()
    ctrl._fight_committed = True
    ctrl.apply(
        bot,
        Command(
            command_type=CommandType.ATTACK,
            target_pos=main,
            engage_army=False,
            force_forward=True,
        ),
    )
    assert ctrl._fight_committed is False
    assert ctrl._holding_for_wave is True
    for u in lings:
        assert u.move.called, "must re-form, not trickle with stale commit"
        assert not u.attack.called
        dest = u.move.call_args[0][0]
        assert float(dest.distance_to(staging)) < 1.0


def test_force_forward_continues_mid_fight_on_objective_below_floor():
    """L32/L1: latched *full* commit may finish on the mineral line below 12."""
    home = Point2((10.0, 10.0))
    main = Point2((100.0, 100.0))
    lings = [_ling(tag=i, x=101.0 + (i % 2), y=100.0) for i in range(1, 5)]
    scv = _unit(tag=92, type_id=UnitTypeId.SCV, x=102.0, y=100.0, worker=True)
    bot = _bot(lings, [scv], home=home, enemy_start=main)
    ctrl = StubCombatController()
    ctrl._fight_committed = True
    ctrl._worker_full_commit = True
    ctrl.apply(
        bot,
        Command(
            command_type=CommandType.ATTACK,
            target_pos=main,
            engage_army=False,
            force_forward=True,
        ),
    )
    assert ctrl._fight_committed is True
    assert ctrl._worker_full_commit is True
    assert any(u.attack.called or u.move.called for u in lings)


def test_force_forward_small_pack_on_objective_reforms_not_trickles():
    """L48: ≤6 leftovers on the mineral line without a full-commit latch re-form."""
    home = Point2((10.0, 10.0))
    main = Point2((100.0, 100.0))
    staging = force_forward_staging_point(main, home)
    lings = [_ling(tag=i, x=101.0 + (i % 2), y=100.0) for i in range(1, 5)]
    scv = _unit(tag=92, type_id=UnitTypeId.SCV, x=102.0, y=100.0, worker=True)
    bot = _bot(lings, [scv], home=home, enemy_start=main)
    ctrl = StubCombatController()
    ctrl._fight_committed = True
    ctrl._worker_full_commit = False
    ctrl.apply(
        bot,
        Command(
            command_type=CommandType.ATTACK,
            target_pos=main,
            engage_army=False,
            force_forward=True,
        ),
    )
    assert ctrl._fight_committed is False
    assert ctrl._holding_for_wave is True
    for u in lings:
        assert u.move.called
        assert not u.attack.called
        dest = u.move.call_args[0][0]
        assert float(dest.distance_to(staging)) < 1.0


def test_expo_watch_clears_force_forward_commit():
    """L32: tip/rest peel must drop force_forward commit so tip-2 cannot inherit it."""
    home = Point2((10.0, 10.0))
    expo = Point2((80.0, 50.0))
    enemy_main = Point2((100.0, 100.0))
    lings = [_ling(tag=i, x=70.0 + i, y=90.0) for i in range(1, 9)]
    bot = _bot(lings, [], home=home, enemy_start=enemy_main)
    ctrl = StubCombatController()
    ctrl._fight_committed = True
    ctrl._holding_for_wave = True
    ctrl.apply(
        bot,
        Command(
            command_type=CommandType.DEFEND,
            target_pos=expo,
            engage_army=False,
            detachment_size=2,
            hold_pos=Point2((55.0, 95.0)),
            rest_forward=True,
        ),
    )
    assert ctrl._fight_committed is False
    assert ctrl._holding_for_wave is False


def test_force_forward_forms_up_at_enemy_front():
    """L32: even with ≥6 lings at home, rally to enemy-front staging first."""
    home = Point2((10.0, 10.0))
    main = Point2((100.0, 100.0))
    staging = force_forward_staging_point(main, home)
    lings = [_ling(tag=i, x=12.0 + i, y=12.0) for i in range(1, 9)]
    scv = _unit(tag=92, type_id=UnitTypeId.SCV, x=102.0, y=100.0, worker=True)
    bot = _bot(lings, [scv], home=home, enemy_start=main)
    ctrl = StubCombatController()
    ctrl.apply(
        bot,
        Command(
            command_type=CommandType.ATTACK,
            target_pos=main,
            engage_army=False,
            force_forward=True,
        ),
    )
    for u in lings:
        assert u.move.called
        assert not u.attack.called
        dest = u.move.call_args[0][0]
        assert float(dest.distance_to(staging)) < 1.0
    assert ctrl._holding_for_wave is True
    assert ctrl._fight_committed is False


def test_force_forward_dives_once_six_at_staging():
    """L32/L48: ≥6 at the pad opens a short poke toward the main (not full commit)."""
    home = Point2((10.0, 10.0))
    main = Point2((100.0, 100.0))
    staging = force_forward_staging_point(main, home)
    lings = [
        _ling(tag=i, x=float(staging.x) + (i % 3) - 1, y=float(staging.y))
        for i in range(1, 7)
    ]
    for u in lings:
        assert float(u.position.distance_to(staging)) <= _FORCE_FORWARD_FORM_UP_RADIUS
    scv = _unit(tag=92, type_id=UnitTypeId.SCV, x=102.0, y=100.0, worker=True)
    bot = _bot(lings, [scv], home=home, enemy_start=main)
    ctrl = StubCombatController()
    ctrl.apply(
        bot,
        Command(
            command_type=CommandType.ATTACK,
            target_pos=main,
            engage_army=False,
            force_forward=True,
        ),
    )
    assert ctrl._fight_committed is True
    assert ctrl._worker_full_commit is False
    assert force_forward_full_worker_commit(len(lings)) is False
    for u in lings:
        assert u.move.called or u.attack.called
        if u.move.called and not u.attack.called:
            dest = u.move.call_args[0][0]
            assert float(dest.distance_to(main)) < 1.0


def test_force_forward_full_commit_at_twelve():
    """L1: ≥12 at staging latches a full mineral-line SCV commit."""
    home = Point2((10.0, 10.0))
    main = Point2((100.0, 100.0))
    staging = force_forward_staging_point(main, home)
    lings = [
        _ling(tag=i, x=float(staging.x) + (i % 3) - 1, y=float(staging.y) + (i % 2))
        for i in range(1, _MIN_WORKER_COMMIT_COUNT + 1)
    ]
    scv = _unit(tag=92, type_id=UnitTypeId.SCV, x=102.0, y=100.0, worker=True)
    bot = _bot(lings, [scv], home=home, enemy_start=main)
    ctrl = StubCombatController()
    ctrl.apply(
        bot,
        Command(
            command_type=CommandType.ATTACK,
            target_pos=main,
            engage_army=False,
            force_forward=True,
        ),
    )
    assert ctrl._worker_full_commit is True
    assert ctrl._fight_committed is True
    assert ctrl._short_harass_retreating is False


def test_force_forward_short_poke_then_fallback_below_twelve():
    """L48: contact with SCVs below 12 → attack once, then fall back to staging."""
    home = Point2((10.0, 10.0))
    main = Point2((100.0, 100.0))
    staging = force_forward_staging_point(main, home)
    lings = [_ling(tag=i, x=101.0 + (i % 2), y=100.0) for i in range(1, 7)]
    scv = _unit(tag=92, type_id=UnitTypeId.SCV, x=102.0, y=100.0, worker=True)
    bot = _bot(lings, [scv], home=home, enemy_start=main)
    ctrl = StubCombatController()
    ctrl._fight_committed = True
    ctrl._worker_full_commit = False
    ctrl.apply(
        bot,
        Command(
            command_type=CommandType.ATTACK,
            target_pos=main,
            engage_army=False,
            force_forward=True,
        ),
    )
    assert any(u.attack.called for u in lings)
    assert ctrl._short_harass_retreating is True
    assert ctrl._fight_committed is False
    # Next tick: yank back to the pad.
    for u in lings:
        u.attack.reset_mock()
        u.move.reset_mock()
    ctrl.apply(
        bot,
        Command(
            command_type=CommandType.ATTACK,
            target_pos=main,
            engage_army=False,
            force_forward=True,
        ),
    )
    for u in lings:
        assert u.move.called
        assert not u.attack.called
        dest = u.move.call_args[0][0]
        assert float(dest.distance_to(staging)) < 1.0


def test_force_forward_waits_for_more_after_short_poke():
    """L48: after a short poke, hold the pad until reinforcements arrive."""
    home = Point2((10.0, 10.0))
    main = Point2((100.0, 100.0))
    staging = force_forward_staging_point(main, home)
    lings = [
        _ling(tag=i, x=float(staging.x) + (i % 3) - 1, y=float(staging.y))
        for i in range(1, 7)
    ]
    scv = _unit(tag=92, type_id=UnitTypeId.SCV, x=102.0, y=100.0, worker=True)
    bot = _bot(lings, [scv], home=home, enemy_start=main)
    ctrl = StubCombatController()
    # Simulate completed short poke → reformed at pad, waiting for more.
    ctrl._short_harass_poke_size = 6
    ctrl._short_harass_retreating = False
    ctrl._fight_committed = False
    ctrl.apply(
        bot,
        Command(
            command_type=CommandType.ATTACK,
            target_pos=main,
            engage_army=False,
            force_forward=True,
        ),
    )
    assert ctrl._holding_for_wave is True
    assert ctrl._fight_committed is False
    for u in lings:
        assert u.move.called
        assert not u.attack.called
        dest = u.move.call_args[0][0]
        assert float(dest.distance_to(staging)) < 1.0


def test_force_forward_holds_when_lings_strung_past_staging():
    """L32: map-total ≥6 strung past the pad must NOT open the dive."""
    home = Point2((10.0, 10.0))
    main = Point2((100.0, 100.0))
    staging = force_forward_staging_point(main, home)
    # Two on the pad, four already deeper toward the main — old "past staging"
    # count would have opened the dive with a string, not a clump.
    pad = [
        _ling(tag=1, x=float(staging.x), y=float(staging.y)),
        _ling(tag=2, x=float(staging.x) + 1.0, y=float(staging.y)),
    ]
    toward_main = [
        _ling(
            tag=10 + i,
            x=float(main.x) - 8.0 - i,
            y=float(main.y) - 8.0 - i,
        )
        for i in range(4)
    ]
    # pad(2) + toward_main(4) = 6 ready, only 2 in the form-up clump.
    lings = pad + toward_main
    assert sum(
        1
        for u in lings
        if float(u.position.distance_to(staging)) <= _FORCE_FORWARD_FORM_UP_RADIUS
    ) == 2
    scv = _unit(tag=92, type_id=UnitTypeId.SCV, x=102.0, y=100.0, worker=True)
    bot = _bot(lings, [scv], home=home, enemy_start=main)
    ctrl = StubCombatController()
    ctrl.apply(
        bot,
        Command(
            command_type=CommandType.ATTACK,
            target_pos=main,
            engage_army=False,
            force_forward=True,
        ),
    )
    assert ctrl._fight_committed is False
    assert ctrl._holding_for_wave is True
    for u in lings:
        assert u.move.called
        assert not u.attack.called
        dest = u.move.call_args[0][0]
        assert float(dest.distance_to(staging)) < 1.0


def test_force_forward_floor_scales_with_enemy_combat():
    """L32: visible combat raises the dive floor above 6."""
    marines = [
        _unit(tag=30 + i, type_id=UnitTypeId.MARINE, x=101.0, y=100.0)
        for i in range(8)
    ]
    assert force_forward_dive_floor(marines) == 8
    assert force_forward_dive_floor([]) == 6


def test_force_forward_opens_on_arrival_ring_without_tight_clump():
    """
    L32 Magannatha: ≥6 within arrival radius (16) of the pad must open even
    when the tight 7-radius clump never forms — never forever-move(staging).
    """
    home = Point2((10.0, 10.0))
    main = Point2((100.0, 100.0))
    staging = force_forward_staging_point(main, home)
    # Spread just outside the tight clump but inside the arrival ring.
    offset = float(_FORCE_FORWARD_FORM_UP_RADIUS) + 3.0
    assert offset <= float(_FORCE_FORWARD_ARRIVAL_RADIUS)
    lings = [
        _ling(
            tag=i,
            x=float(staging.x) + offset * ((-1) ** i),
            y=float(staging.y) + offset * 0.4 * (i - 3),
        )
        for i in range(1, 7)
    ]
    tight = [
        u
        for u in lings
        if float(u.position.distance_to(staging)) <= float(_FORCE_FORWARD_FORM_UP_RADIUS)
    ]
    arrived = [
        u
        for u in lings
        if float(u.position.distance_to(staging))
        <= float(_FORCE_FORWARD_ARRIVAL_RADIUS)
    ]
    assert len(tight) < 6
    assert len(arrived) >= 6
    bot = _bot(lings, [], home=home, enemy_start=main)
    ctrl = StubCombatController()
    ctrl.apply(
        bot,
        Command(
            command_type=CommandType.ATTACK,
            target_pos=main,
            engage_army=False,
            force_forward=True,
        ),
    )
    assert ctrl._holding_for_wave is False
    assert ctrl._fight_committed is True
    # Pack leaves form-up — not everyone stuck on move(staging).
    staging_only = 0
    for u in lings:
        if u.move.called and not u.attack.called:
            dest = u.move.call_args[0][0]
            if float(Point2((dest.x, dest.y)).distance_to(staging)) < 1.0:
                staging_only += 1
    assert staging_only < len(lings)


def test_force_forward_opens_when_torches_pack_stalls_off_staging():
    """L32 Torches: a clustered pack stuck off the cliff-side pad must dive the main."""
    home = Point2((124.5, 48.5))
    main = Point2((124.5, 159.5))
    staging = force_forward_staging_point(main, home)
    assert abs(float(staging.x) - 124.5) < 0.2
    assert abs(float(staging.y) - 121.5) < 0.2
    # Replay positions: 14 Lings piled near (113, 141), ~22 from staging,
    # outside the arrival ring, ordered at the unreachable pad.
    lings = [
        _ling(tag=i, x=112.0 + (i % 4) * 0.4, y=140.3 + (i % 3) * 0.4)
        for i in range(1, 15)
    ]
    for u in lings:
        assert float(u.position.distance_to(staging)) > _FORCE_FORWARD_ARRIVAL_RADIUS
    bot = _bot(lings, [], home=home, enemy_start=main)
    ctrl = StubCombatController()
    ctrl.apply(
        bot,
        Command(
            command_type=CommandType.ATTACK,
            target_pos=main,
            engage_army=False,
            force_forward=True,
        ),
    )
    assert ctrl._holding_for_wave is False
    assert ctrl._fight_committed is True
    staging_only = 0
    toward_main = 0
    for u in lings:
        if u.attack.called:
            toward_main += 1
            continue
        if u.move.called:
            dest = u.move.call_args[0][0]
            if float(Point2((dest.x, dest.y)).distance_to(staging)) < 1.0:
                staging_only += 1
            elif float(Point2((dest.x, dest.y)).distance_to(main)) < 1.0:
                toward_main += 1
    assert staging_only == 0
    assert toward_main >= 12


def test_force_forward_opens_under_fire_without_tight_clump():
    """
    L32 under-fire: dive-sized pack shot by a Marine below the ramp must open,
    not soft-lock ``move(staging)`` while never forming a tight clump (Torches).
    """
    home = Point2((10.0, 10.0))
    main = Point2((100.0, 100.0))
    staging = force_forward_staging_point(main, home)
    # Two on the pad, six still marching in — gathered < floor, pack ≥ floor.
    lings = [
        _ling(tag=1, x=float(staging.x), y=float(staging.y)),
        _ling(tag=2, x=float(staging.x) + 1.0, y=float(staging.y)),
        _ling(tag=3, x=float(staging.x) - 12.0, y=float(staging.y) - 12.0),
        _ling(tag=4, x=float(staging.x) - 14.0, y=float(staging.y) - 14.0),
        _ling(tag=5, x=float(staging.x) - 16.0, y=float(staging.y) - 16.0),
        _ling(tag=6, x=float(staging.x) - 18.0, y=float(staging.y) - 18.0),
        _ling(tag=7, x=float(staging.x) - 20.0, y=float(staging.y) - 20.0),
        _ling(tag=8, x=float(staging.x) - 22.0, y=float(staging.y) - 22.0),
    ]
    gathered = [
        u
        for u in lings
        if float(u.position.distance_to(staging)) <= _FORCE_FORWARD_FORM_UP_RADIUS
    ]
    assert len(gathered) < 6, "fixture must not already be a tight clump"
    # Marine shooting the tip on the pad.
    marine = _unit(
        tag=90,
        type_id=UnitTypeId.MARINE,
        x=float(staging.x) + 2.0,
        y=float(staging.y),
    )
    marine.ground_range = 5.0
    marine.ground_dps = 9.8
    bot = _bot(lings, [marine], home=home, enemy_start=main)
    ctrl = StubCombatController()
    ctrl.apply(
        bot,
        Command(
            command_type=CommandType.ATTACK,
            target_pos=main,
            engage_army=False,
            force_forward=True,
        ),
    )
    assert ctrl._fight_committed is True
    assert ctrl._holding_for_wave is False
    # Must engage / march on main — not everyone stuck on move(staging).
    staging_only = 0
    acting = 0
    for u in lings:
        if u.attack.called:
            acting += 1
            continue
        if u.move.called:
            dest = u.move.call_args[0][0]
            if float(Point2((dest.x, dest.y)).distance_to(staging)) < 1.0:
                staging_only += 1
            else:
                acting += 1
    assert acting >= 4
    assert staging_only < len(lings)


def test_force_forward_returns_fire_while_forming_under_marine():
    """L32: below dive floor but already in Marine range → return fire, not move-lock."""
    home = Point2((10.0, 10.0))
    main = Point2((100.0, 100.0))
    staging = force_forward_staging_point(main, home)
    # Only 4 lings — still forming; Marine has two of them in range.
    lings = [
        _ling(tag=1, x=float(staging.x), y=float(staging.y)),
        _ling(tag=2, x=float(staging.x) + 1.0, y=float(staging.y)),
        _ling(tag=3, x=float(staging.x) - 8.0, y=float(staging.y) - 8.0),
        _ling(tag=4, x=float(staging.x) - 10.0, y=float(staging.y) - 10.0),
    ]
    marine = _unit(
        tag=90,
        type_id=UnitTypeId.MARINE,
        x=float(staging.x) + 2.0,
        y=float(staging.y),
    )
    marine.ground_range = 5.0
    marine.ground_dps = 9.8
    bot = _bot(lings, [marine], home=home, enemy_start=main)
    ctrl = StubCombatController()
    ctrl.apply(
        bot,
        Command(
            command_type=CommandType.ATTACK,
            target_pos=main,
            engage_army=False,
            force_forward=True,
        ),
    )
    assert ctrl._fight_committed is False
    assert ctrl._holding_for_wave is True
    assert lings[0].attack.called or lings[1].attack.called
    # Far lings still rally to staging.
    assert lings[3].move.called
    dest = lings[3].move.call_args[0][0]
    assert float(Point2((dest.x, dest.y)).distance_to(staging)) < 1.0


def test_force_forward_staging_clear_of_short_marine_reach():
    """Staging pad sits far enough from main that ramp bio is not automatic."""
    home = Point2((10.0, 10.0))
    main = Point2((100.0, 100.0))
    staging = force_forward_staging_point(main, home)
    assert float(staging.distance_to(main)) >= _FORCE_FORWARD_STAGING_DIST - 0.1
    # Marine at mid-ramp (~12 from main) must not cover the staging pad.
    ramp_mid = main.towards(home, 12.0)
    assert float(staging.distance_to(ramp_mid)) > 5.0 + 1.0


def test_force_forward_includes_banelings_in_dive():
    """Banelings join force_forward — do not park them while 2 lings trickle."""
    home = Point2((10.0, 10.0))
    main = Point2((100.0, 100.0))
    staging = force_forward_staging_point(main, home)
    lings = [
        _ling(tag=i, x=float(staging.x) + i, y=float(staging.y))
        for i in range(1, 3)
    ]
    banes = [
        _unit(
            tag=20 + i,
            type_id=UnitTypeId.BANELING,
            x=float(staging.x) + (i % 3),
            y=float(staging.y) + 1.0,
        )
        for i in range(6)
    ]
    scv = _unit(tag=92, type_id=UnitTypeId.SCV, x=102.0, y=100.0, worker=True)
    bot = _bot(lings + banes, [scv], home=home, enemy_start=main)
    ctrl = StubCombatController()
    ctrl.apply(
        bot,
        Command(
            command_type=CommandType.ATTACK,
            target_pos=main,
            engage_army=False,
            force_forward=True,
        ),
    )
    for u in banes:
        assert u.move.called or u.attack.called, "banelings must leave with the dive"
        if u.move.called and not u.attack.called:
            dest = u.move.call_args[0][0]
            assert float(dest.x) == 100.0 and float(dest.y) == 100.0


def test_force_forward_avoids_zealot_does_not_hard_fight():
    """Zealot on the line: kite / leave — do not hard-commit into the Zealot."""
    home = Point2((10.0, 10.0))
    main = Point2((100.0, 100.0))
    lings = [_ling(tag=i, x=103.0, y=100.0) for i in range(1, 7)]
    zealot = _unit(tag=91, type_id=UnitTypeId.ZEALOT, x=100.0, y=100.0)
    # Probe standing next to the Zealot — not a safe harass target.
    probe = _unit(tag=92, type_id=UnitTypeId.PROBE, x=101.0, y=100.0, worker=True)
    bot = _bot(lings, [zealot, probe], home=home, enemy_start=main)
    ctrl = StubCombatController()
    ctrl._fight_committed = True
    ctrl.apply(
        bot,
        Command(
            command_type=CommandType.ATTACK,
            target_pos=main,
            engage_army=True,
            force_forward=True,
        ),
    )
    for u in lings:
        assert u.move.called or u.attack.called
        if u.attack.called:
            assert u.attack.call_args[0][0] is not zealot


def test_force_forward_early_arrival_attacks_while_pack_still_approaching():
    """Per-unit dive: first lings among drones attack; stragglers keep moving.

    Wave already committed (L32 form-up done) so losses/stragglers do not yank
    early arrivals back to the pad.
    """
    home = Point2((10.0, 10.0))
    main = Point2((100.0, 100.0))
    staging = force_forward_staging_point(main, home)
    arrived = [_ling(tag=i, x=102.0, y=100.0) for i in range(1, 4)]
    at_pad = [
        _ling(tag=i, x=float(staging.x) + (i % 2), y=float(staging.y))
        for i in range(4, 7)
    ]
    stragglers = [_ling(tag=i, x=55.0 + i, y=55.0) for i in range(7, 9)]
    probe = _unit(tag=92, type_id=UnitTypeId.PROBE, x=103.0, y=100.0, worker=True)
    bot = _bot(arrived + at_pad + stragglers, [probe], home=home, enemy_start=main)
    ctrl = StubCombatController()
    ctrl._fight_committed = True
    ctrl.apply(
        bot,
        Command(
            command_type=CommandType.ATTACK,
            target_pos=main,
            engage_army=True,
            force_forward=True,
        ),
    )
    for u in arrived:
        assert u.attack.called, "early arrivals must attack workers"
        assert u.attack.call_args[0][0] is probe
    for u in stragglers:
        assert u.move.called
        assert not u.attack.called


def test_force_forward_aborts_when_zealot_on_pack():
    """L13: Zealot already on the pack → abort dive (preserve run-by bodies)."""
    home = Point2((10.0, 10.0))
    main = Point2((100.0, 100.0))
    lings = [_ling(tag=i, x=100.0 + (i % 3), y=100.0) for i in range(1, 9)]
    zealot = _unit(tag=91, type_id=UnitTypeId.ZEALOT, x=101.0, y=100.0)
    probe = _unit(tag=92, type_id=UnitTypeId.PROBE, x=104.0, y=100.0, worker=True)
    bot = _bot(lings, [zealot, probe], home=home, enemy_start=main)
    ctrl = StubCombatController()
    ctrl._fight_committed = True
    ctrl.apply(
        bot,
        Command(
            command_type=CommandType.ATTACK,
            target_pos=main,
            engage_army=False,
            force_forward=True,
        ),
    )
    for u in lings:
        assert u.move.called, "must flee / kite, not keep diving"
        if u.attack.called:
            assert u.attack.call_args[0][0] is not zealot
            assert u.attack.call_args[0][0] is not probe


def test_fe_flood_fights_defenders_not_only_townhall():
    """L25: FE flood must hard-target army at the natural, not chew the Nexus."""
    home = Point2((10.0, 10.0))
    enemy_start = Point2((100.0, 100.0))
    natural = Point2((80.0, 50.0))
    lings = [_ling(tag=i, x=78.0 + (i % 3), y=50.0 + (i % 2)) for i in range(1, 13)]
    nexus = _unit(tag=90, type_id=UnitTypeId.NEXUS, x=80.0, y=50.0)
    zealot = _unit(tag=91, type_id=UnitTypeId.ZEALOT, x=79.0, y=51.0)
    # Marine is not a run-by-ignore type — classic "chew TH while dying" case.
    marine = _unit(tag=92, type_id=UnitTypeId.MARINE, x=81.0, y=49.0)
    marine.ground_dps = 9.8
    marine.ground_range = 5.0
    marine.health = 45.0
    marine.health_max = 45.0

    bot = _bot(lings, [nexus, zealot, marine], home=home, enemy_start=enemy_start)
    ctrl = StubCombatController()
    ctrl._fight_committed = True
    ctrl.apply(
        bot,
        Command(
            command_type=CommandType.ATTACK,
            target_pos=natural,
            engage_army=True,
            force_forward=True,
            flood_expanded=True,
        ),
    )
    attacked_army = 0
    attacked_nexus = 0
    for u in lings:
        assert u.attack.called, "flood pack at FE must attack, not idle-move"
        tgt = u.attack.call_args[0][0]
        if tgt is nexus or (
            isinstance(tgt, Point2) and float(tgt.distance_to(natural)) < 1.0
        ):
            attacked_nexus += 1
        if tgt is zealot or tgt is marine:
            attacked_army += 1
    assert attacked_army >= 1, "at least some lings must hard-target defenders"
    assert attacked_nexus == 0, "must not keep chewing the townhall under fire"


def test_fe_flood_razes_empty_natural_when_no_army():
    """L25: with no defenders, flood still kills the expansion building."""
    home = Point2((10.0, 10.0))
    enemy_start = Point2((100.0, 100.0))
    natural = Point2((80.0, 50.0))
    lings = [_ling(tag=i, x=79.0 + (i % 2), y=50.0) for i in range(1, 9)]
    nexus = _unit(tag=90, type_id=UnitTypeId.NEXUS, x=80.0, y=50.0)
    bot = _bot(lings, [nexus], home=home, enemy_start=enemy_start)
    ctrl = StubCombatController()
    ctrl._fight_committed = True
    ctrl.apply(
        bot,
        Command(
            command_type=CommandType.ATTACK,
            target_pos=natural,
            engage_army=True,
            force_forward=True,
            flood_expanded=True,
        ),
    )
    assert any(
        u.attack.called and u.attack.call_args[0][0] is nexus for u in lings
    )


def test_fe_flood_continues_to_main_buildings_after_natural_wiped():
    """L26: empty natural must not camp — attack main CC / march to main."""
    home = Point2((10.0, 10.0))
    enemy_start = Point2((100.0, 100.0))
    natural = Point2((80.0, 50.0))
    # Pack still sitting on the wiped FE.
    lings = [_ling(tag=i, x=79.0 + (i % 2), y=50.0) for i in range(1, 9)]
    main_cc = _unit(tag=90, type_id=UnitTypeId.COMMANDCENTER, x=100.0, y=100.0)
    bot = _bot(lings, [main_cc], home=home, enemy_start=enemy_start)
    ctrl = StubCombatController()
    ctrl._fight_committed = True
    ctrl.apply(
        bot,
        Command(
            command_type=CommandType.ATTACK,
            target_pos=natural,  # stale FE target from prior frames
            engage_army=True,
            force_forward=True,
            flood_expanded=True,
        ),
    )
    ordered_main = False
    for u in lings:
        if u.attack.called:
            tgt = u.attack.call_args[0][0]
            if tgt is main_cc:
                ordered_main = True
            elif isinstance(tgt, Point2) and float(tgt.distance_to(enemy_start)) < 2.0:
                ordered_main = True
        if u.move.called:
            dest = u.move.call_args[0][0]
            if isinstance(dest, Point2) and float(dest.distance_to(enemy_start)) < 2.0:
                ordered_main = True
            if isinstance(dest, Point2) and float(dest.distance_to(main_cc.position)) < 2.0:
                ordered_main = True
    assert ordered_main, "pack must leave empty FE toward main buildings"
