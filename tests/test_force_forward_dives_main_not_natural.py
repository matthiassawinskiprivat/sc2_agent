"""force_forward ling dive must march on the enemy MAIN, not camp the natural."""

from types import SimpleNamespace
from unittest.mock import MagicMock

from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2

from src.agent.commands import Command, CommandType
from src.runtime.stub_combat_controller import (
    StubCombatController,
    force_forward_dive_floor,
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
    # Pack still outside the main — must plain-move to main, not fight natural.
    # Zealot far from the pack so dive-abort does not trigger.
    lings = [_ling(tag=i, x=55.0 + (i % 3), y=55.0 + (i % 2)) for i in range(1, 9)]
    natural_nexus = _unit(tag=90, type_id=UnitTypeId.NEXUS, x=80.0, y=50.0)
    zealot = _unit(tag=91, type_id=UnitTypeId.ZEALOT, x=100.0, y=100.0)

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


def test_force_forward_holds_until_six_lings():
    """L32: fewer than 6 divers → form up at home, do not trickle onto SCVs."""
    home = Point2((10.0, 10.0))
    main = Point2((100.0, 100.0))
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
        # Own ramp / home — not the enemy main.
        assert float(dest.distance_to(main)) > 50.0
    assert ctrl._holding_for_wave is True


def test_force_forward_floor_scales_with_enemy_combat():
    """L32: visible combat raises the dive floor above 6."""
    marines = [
        _unit(tag=30 + i, type_id=UnitTypeId.MARINE, x=101.0, y=100.0)
        for i in range(8)
    ]
    assert force_forward_dive_floor(marines) == 8
    assert force_forward_dive_floor([]) == 6


def test_force_forward_includes_banelings_in_dive():
    """Banelings join force_forward — do not park them while 2 lings trickle."""
    home = Point2((10.0, 10.0))
    main = Point2((100.0, 100.0))
    lings = [_ling(tag=i, x=55.0 + i, y=55.0) for i in range(1, 3)]
    banes = [
        _unit(tag=20 + i, type_id=UnitTypeId.BANELING, x=56.0 + i, y=56.0)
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
    """Per-unit dive: first lings among drones attack; stragglers keep moving."""
    home = Point2((10.0, 10.0))
    main = Point2((100.0, 100.0))
    arrived = [_ling(tag=i, x=102.0, y=100.0) for i in range(1, 4)]
    stragglers = [_ling(tag=i, x=55.0 + i, y=55.0) for i in range(4, 9)]
    probe = _unit(tag=92, type_id=UnitTypeId.PROBE, x=103.0, y=100.0, worker=True)
    bot = _bot(arrived + stragglers, [probe], home=home, enemy_start=main)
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
