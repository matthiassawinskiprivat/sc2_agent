"""Unit tests for combat engagement heuristics (no SC2)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Dict, Optional

from tools.analyze_teacher_replay import (
    Engagement,
    Sample,
    baneling_morph_stall_seconds,
    bank_skew_seconds,
    build_engagements,
    contact_active,
    count_approach_dive_move_only_under_fire,
    diagnose_force_forward_staging_soft_lock,
    diagnose_game,
    diagnose_tunneling_claws,
    dual_gas_stall_seconds,
    force_forward_staging_soft_lock_seconds,
    gas_bleed_with_mineral_bank_seconds,
    home_guard_move_soft_lock_seconds,
    idle_with_army_seconds,
    is_army_unit,
    is_combatant,
    is_worker,
    missing_midgame_tech,
    no_attack_pressure_seconds,
    no_scout_seconds,
    unit_orders_are_move_only,
    unproductive_workers_seconds,
    worker_is_unproductive,
)


def test_worker_type_name_not_army():
    drone = SimpleNamespace(type_id=SimpleNamespace(name="DRONE"), is_worker=False, is_structure=False)
    probe = SimpleNamespace(type_id=SimpleNamespace(name="PROBE"), is_worker=False, is_structure=False)
    ling = SimpleNamespace(type_id=SimpleNamespace(name="ZERGLING"), is_worker=False, is_structure=False)
    assert is_worker(drone) and not is_army_unit(drone)
    assert is_worker(probe) and not is_combatant(probe)
    assert is_army_unit(ling) and is_combatant(ling)


def _sample(
    t: float,
    *,
    own: int = 20,
    enemy: int = 5,
    contact: bool = False,
    local_own: int = 20,
    local_enemy: int = 0,
    near_struct: int = 0,
    own_hp: float = 700.0,
    enemy_hp: float = 400.0,
    minerals: int = 0,
    vespene: int = 0,
    structures: Optional[Dict[str, int]] = None,
    overlord_n: int = 0,
    overlord_min_dist_enemy: Optional[float] = 80.0,
    dist_to_enemy_main: Optional[float] = 40.0,
    own_workers: int = 12,
    own_bases: int = 1,
    idle_workers: int = 0,
    unproductive_workers: int = 0,
    extractors: int = 0,
    workers_on_gas: int = 0,
    gas_target_switches: int = 0,
    own_comp: Optional[Dict[str, int]] = None,
    upgrades: tuple = (),
    burrowed_roaches: int = 0,
    home_raid_enemies: int = 0,
    home_raid_roaches_move_only: int = 0,
    approach_dive_move_only_under_fire: int = 0,
) -> Sample:
    return Sample(
        t=t,
        loop=int(t * 22.4),
        own_army_n=own,
        enemy_combat_n=enemy,
        own_workers=own_workers,
        own_bases=own_bases,
        idle_workers=idle_workers,
        own_comp=dict(own_comp) if own_comp is not None else {"ZERGLING": own},
        enemy_comp={"ZEALOT": enemy},
        own_hp=own_hp,
        enemy_hp=enemy_hp,
        contact=contact,
        local_own=local_own,
        local_enemy=local_enemy,
        near_structure_own=near_struct,
        own_cx=50.0,
        own_cy=50.0,
        enemy_cx=55.0,
        enemy_cy=50.0,
        dist_to_enemy_main=dist_to_enemy_main,
        minerals=minerals,
        vespene=vespene,
        structures=dict(structures or {}),
        overlord_n=overlord_n,
        overlord_min_dist_enemy=overlord_min_dist_enemy,
        extractors=extractors,
        workers_on_gas=workers_on_gas,
        unproductive_workers=unproductive_workers,
        gas_target_switches=gas_target_switches,
        upgrades=tuple(upgrades),
        burrowed_roaches=burrowed_roaches,
        home_raid_enemies=home_raid_enemies,
        home_raid_roaches_move_only=home_raid_roaches_move_only,
        approach_dive_move_only_under_fire=approach_dive_move_only_under_fire,
    )


def test_contact_active_requires_army_and_local_enemy():
    assert contact_active(20, 2) is True
    assert contact_active(3, 5) is False
    assert contact_active(20, 0) is False


def test_build_engagements_opens_and_closes_with_grace():
    samples = [
        _sample(10.0, contact=False, local_enemy=0),
        _sample(11.0, contact=True, local_enemy=4, local_own=18, own_hp=700, enemy_hp=400),
        _sample(12.0, contact=True, local_enemy=5, local_own=16, own_hp=600, enemy_hp=300),
        _sample(13.0, contact=False, local_enemy=0, own_hp=500, enemy_hp=250),
        _sample(14.0, contact=False, local_enemy=0),
        # grace 4s — still open at +3s from last contact (13)
        _sample(16.0, contact=False, local_enemy=0),
        # past grace from last contact at 12
        _sample(17.0, contact=False, local_enemy=0),
    ]
    # Last contact at t=12; grace ends at 16. Contact false from 13 onward.
    # At t=17, (17-12)=5 >= 4 → close.
    engs = build_engagements(samples, grace_s=4.0)
    assert len(engs) == 1
    e = engs[0]
    assert e.start_t == 11.0
    assert e.end_t == 12.0
    assert e.own_n_peak >= 16
    assert e.own_hp_lost > 0
    assert e.enemy_hp_lost > 0


def test_underdog_dive_flag():
    samples = []
    for i in range(10):
        samples.append(
            _sample(
                20.0 + i,
                contact=True,
                local_own=4,
                local_enemy=10,
                own=8,
                enemy=12,
            )
        )
    samples.append(_sample(40.0, contact=False, local_enemy=0))
    samples.append(_sample(45.0, contact=False, local_enemy=0))
    engs = build_engagements(samples, grace_s=4.0)
    assert len(engs) == 1
    assert "underdog_dive" in engs[0].flags


def test_siege_while_army_flag():
    samples = []
    for i in range(10):
        samples.append(
            _sample(
                20.0 + i,
                contact=True,
                local_own=15,
                local_enemy=5,
                own=20,
                enemy=5,
                near_struct=12,  # 12/20 = 0.6 >= 0.35 → siege sample
            )
        )
    samples.append(_sample(40.0, contact=False))
    samples.append(_sample(45.0, contact=False))
    engs = build_engagements(samples, grace_s=4.0)
    assert len(engs) == 1
    assert "siege_while_army" in engs[0].flags


def test_idle_with_army_diagnosis():
    samples = []
    # 40s idle with army + visible enemies, never contact
    for i in range(0, 45, 5):
        samples.append(
            _sample(
                float(i),
                own=20,
                enemy=6,
                contact=False,
                local_enemy=0,
            )
        )
    assert idle_with_army_seconds(samples) >= 30.0
    flags = diagnose_game(samples, [])
    assert "idle_with_army" in flags


def test_bank_gas_starved_flag():
    samples = [
        _sample(float(i), minerals=50, vespene=500) for i in range(0, 60, 5)
    ]
    assert bank_skew_seconds(samples, gas_heavy=True) >= 45.0
    flags = diagnose_game(samples, [])
    assert "bank_gas_starved" in flags


def test_missing_gas_tech_flag():
    samples = [
        _sample(
            250.0 + i,
            own=20,
            vespene=200,
            structures={"HATCHERY": 1, "SPAWNINGPOOL": 1, "EXTRACTOR": 1},
        )
        for i in range(0, 20, 5)
    ]
    assert "missing_gas_tech" in missing_midgame_tech(samples)
    flags = diagnose_game(samples, [])
    assert "missing_gas_tech" in flags


def test_baneling_morph_stall_flag():
    """Nest + Hooks + morph bank + army, zero Banelings → baneling_morph_stall."""
    samples = [
        _sample(
            280.0 + i,
            own=24,
            minerals=80,
            vespene=200,
            structures={
                "HATCHERY": 2,
                "SPAWNINGPOOL": 1,
                "EXTRACTOR": 2,
                "BANELINGNEST": 1,
            },
            own_comp={"ZERGLING": 24},
            upgrades=("CENTRIFICALHOOKS",),
        )
        for i in range(0, 60, 5)
    ]
    assert baneling_morph_stall_seconds(samples) >= 45.0
    assert "baneling_morph_stall" in missing_midgame_tech(samples)
    flags = diagnose_game(samples, [])
    assert "baneling_morph_stall" in flags
    # Pre-Hooks zero Banelings is intentional gas save (L40) — not a stall.
    samples_pre_hooks = [
        _sample(
            280.0 + i,
            own=24,
            minerals=80,
            vespene=200,
            structures={
                "HATCHERY": 2,
                "SPAWNINGPOOL": 1,
                "EXTRACTOR": 2,
                "BANELINGNEST": 1,
            },
            own_comp={"ZERGLING": 24},
            upgrades=(),
        )
        for i in range(0, 60, 5)
    ]
    assert baneling_morph_stall_seconds(samples_pre_hooks) == 0.0
    # Banelings appearing clears the stall.
    samples_ok = [
        _sample(
            280.0 + i,
            own=24,
            minerals=80,
            vespene=200,
            structures={
                "HATCHERY": 2,
                "SPAWNINGPOOL": 1,
                "EXTRACTOR": 2,
                "BANELINGNEST": 1,
            },
            own_comp={"ZERGLING": 16, "BANELING": 8},
            upgrades=("CENTRIFICALHOOKS",),
        )
        for i in range(0, 60, 5)
    ]
    assert baneling_morph_stall_seconds(samples_ok) == 0.0
    assert "baneling_morph_stall" not in missing_midgame_tech(samples_ok)


def test_worker_is_unproductive_counts_movers_not_gatherers():
    gathering = SimpleNamespace(
        is_carrying_minerals=False,
        is_carrying_vespene=False,
        is_returning=False,
        is_gathering=True,
        orders=[SimpleNamespace(ability=SimpleNamespace(name="HARVEST_GATHER"))],
    )
    wandering = SimpleNamespace(
        is_carrying_minerals=False,
        is_carrying_vespene=False,
        is_returning=False,
        is_gathering=False,
        orders=[SimpleNamespace(ability=SimpleNamespace(name="MOVE"))],
    )
    assert worker_is_unproductive(gathering) is False
    assert worker_is_unproductive(wandering) is True


def test_unproductive_workers_flag():
    samples = [
        _sample(float(i), unproductive_workers=6, idle_workers=0)
        for i in range(0, 40, 5)
    ]
    assert unproductive_workers_seconds(samples) >= 30.0
    flags = diagnose_game(samples, [])
    assert "unproductive_workers" in flags
    assert "idle_workers" not in flags  # move-orders are not "idle"


def test_gas_worker_thrash_flag():
    samples = [
        _sample(
            180.0 + i,
            extractors=2,
            workers_on_gas=7,
            gas_target_switches=8,  # high churn each sample
            structures={"EXTRACTOR": 2, "HATCHERY": 1},
            vespene=22,
        )
        for i in range(0, 40, 2)
    ]
    flags = diagnose_game(samples, [])
    assert "gas_worker_thrash" in flags


def test_sliding_window_gas_income_stalled():
    # Climb then flat — old whole-mid max-min missed this.
    samples = [
        _sample(180.0 + i, vespene=20 + i, structures={"EXTRACTOR": 2}, own_workers=14)
        for i in range(0, 20, 5)
    ]
    samples += [
        _sample(220.0 + i, vespene=22, structures={"EXTRACTOR": 2}, own_workers=14)
        for i in range(0, 70, 5)
    ]
    assert "gas_income_stalled" in missing_midgame_tech(samples)


def test_no_attack_and_no_scout_flags():
    samples = [
        _sample(
            float(i),
            own=20,
            enemy=6,
            contact=False,
            dist_to_enemy_main=50.0,
            overlord_n=2,
            overlord_min_dist_enemy=70.0,
        )
        for i in range(0, 150, 5)
    ]
    assert no_attack_pressure_seconds(samples) >= 90.0
    assert no_scout_seconds(samples) >= 120.0
    flags = diagnose_game(samples, [])
    assert "no_attack" in flags
    assert "no_scout" in flags


def test_gas_bleed_with_mineral_bank_flag():
    """G14: post-warren minerals high while drones pulled off gas."""
    samples = [
        _sample(
            200.0 + i,
            minerals=1200,
            vespene=600,
            extractors=1,
            workers_on_gas=0,
            own_workers=20,
            own_bases=2,
            structures={"ROACHWARREN": 1, "EXTRACTOR": 1, "HATCHERY": 2},
            own_comp={"ROACH": 12},
            own=12,
        )
        for i in range(0, 40, 5)
    ]
    assert gas_bleed_with_mineral_bank_seconds(samples) >= 30.0
    flags = diagnose_game(samples, [])
    assert "gas_bleed_with_mineral_bank" in flags


def test_dual_gas_stall_flag():
    samples = [
        _sample(
            220.0 + i,
            minerals=900,
            vespene=50,
            extractors=1,
            workers_on_gas=3,
            own_workers=22,
            own_bases=2,
            structures={"ROACHWARREN": 1, "LAIR": 1, "EXTRACTOR": 1, "HATCHERY": 2},
            own_comp={"ROACH": 20},
            own=20,
        )
        for i in range(0, 55, 5)
    ]
    assert dual_gas_stall_seconds(samples) >= 45.0
    flags = diagnose_game(samples, [])
    assert "dual_gas_stall" in flags


def test_home_guard_move_soft_lock_flag():
    samples = [
        _sample(
            100.0 + i,
            own=8,
            own_comp={"ROACH": 8},
            home_raid_enemies=3,
            home_raid_roaches_move_only=3,
        )
        for i in range(0, 15, 2)
    ]
    assert home_guard_move_soft_lock_seconds(samples) >= 8.0
    flags = diagnose_game(samples, [])
    assert "home_guard_move_soft_lock" in flags


def test_force_forward_staging_soft_lock_from_samples():
    """L32 Torches: sustained move-only under fire on the approach."""
    samples = [
        _sample(
            120.0 + i,
            own=10,
            enemy=1,
            own_comp={"ZERGLING": 10},
            dist_to_enemy_main=28.0,
            approach_dive_move_only_under_fire=6,
            contact=True,
            local_enemy=1,
        )
        for i in range(0, 12, 2)
    ]
    assert force_forward_staging_soft_lock_seconds(samples) >= 6.0
    assert diagnose_force_forward_staging_soft_lock(samples, []) == [
        "force_forward_staging_soft_lock"
    ]
    flags = diagnose_game(samples, [])
    assert "force_forward_staging_soft_lock" in flags


def test_force_forward_staging_soft_lock_from_onesided_engagement():
    """Early ling pack bleeds HP, deals none, on the approach band."""
    samples = [
        _sample(
            129.0 + i,
            own=10,
            enemy=1,
            own_comp={"ZERGLING": 10},
            dist_to_enemy_main=28.0,
            own_hp=350.0 - 10.0 * i,
            enemy_hp=45.0,
            contact=True,
            local_enemy=1,
        )
        for i in range(0, 10, 2)
    ]
    eng = Engagement(
        start_t=129.0,
        end_t=137.0,
        start_loop=0,
        end_loop=100,
        own_n_start=10,
        own_n_peak=10,
        own_n_end=9,
        enemy_n_start=1,
        enemy_n_peak=1,
        own_comp_start={"ZERGLING": 10},
        enemy_comp_start={"MARINE": 1},
        own_comp_peak={"ZERGLING": 10},
        enemy_comp_peak={"MARINE": 1},
        own_hp_lost=60.7,
        enemy_hp_lost=0.0,
        underdog_frac=0.0,
        siege_while_army_frac=0.0,
        samples=4,
    )
    assert diagnose_force_forward_staging_soft_lock(samples, [eng]) == [
        "force_forward_staging_soft_lock"
    ]
    flags = diagnose_game(samples, [eng])
    assert "force_forward_staging_soft_lock" in flags


def test_count_approach_dive_move_only_under_fire():
    main = (100.0, 100.0)

    def _move_order():
        return SimpleNamespace(ability=SimpleNamespace(name="MOVE"))

    def _ling(x, y, *, move_only=True):
        u = SimpleNamespace(
            type_id=SimpleNamespace(name="ZERGLING"),
            position=SimpleNamespace(x=x, y=y),
            orders=[_move_order()] if move_only else [],
            distance_to=lambda other, _x=x, _y=y: (
                ((_x - float(other.position.x)) ** 2 + (_y - float(other.position.y)) ** 2)
                ** 0.5
            ),
        )
        return u

    marine = SimpleNamespace(
        type_id=SimpleNamespace(name="MARINE"),
        position=SimpleNamespace(x=75.0, y=75.0),
    )
    # On approach (~35 from main), move-only, in contact with Marine.
    near = [_ling(72.0 + i, 72.0) for i in range(5)]
    # Deep in main — excluded from approach band.
    deep = [_ling(98.0, 98.0)]
    # Far from Marine — move-only but not under fire.
    far = [_ling(60.0, 60.0)]
    far[0].distance_to = lambda other: 40.0
    n = count_approach_dive_move_only_under_fire(
        near + deep + far, [marine], main, contact_radius=15.0
    )
    assert n == 5


def test_tunneling_claws_unused_flag():
    samples = [
        _sample(
            300.0 + i,
            own=20,
            own_comp={"ROACH": 20},
            upgrades=("TUNNELINGCLAWS", "BURROW", "GLIALRECONSTITUTION"),
            burrowed_roaches=0,
            contact=True,
            local_enemy=5,
        )
        for i in range(0, 20, 5)
    ]
    eng = Engagement(
        start_t=300.0,
        end_t=320.0,
        start_loop=0,
        end_loop=100,
        own_n_start=20,
        own_n_peak=20,
        own_n_end=12,
        enemy_n_start=8,
        enemy_n_peak=8,
        own_comp_start={"ROACH": 20},
        enemy_comp_start={"ZEALOT": 8},
        own_comp_peak={"ROACH": 20},
        enemy_comp_peak={"ZEALOT": 8},
        own_hp_lost=500.0,
        enemy_hp_lost=100.0,
        underdog_frac=0.0,
        siege_while_army_frac=0.0,
        samples=4,
    )
    assert diagnose_tunneling_claws(samples, [eng]) == ["tunneling_claws_unused"]
    flags = diagnose_game(samples, [eng])
    assert "tunneling_claws_unused" in flags


def test_tunneling_claws_used_when_burrowed_seen():
    samples = [
        _sample(
            300.0 + i,
            own=20,
            own_comp={"ROACH": 16, "ROACHBURROWED": 4},
            upgrades=("TUNNELINGCLAWS",),
            burrowed_roaches=4,
        )
        for i in range(0, 20, 5)
    ]
    eng = Engagement(
        start_t=300.0,
        end_t=320.0,
        start_loop=0,
        end_loop=100,
        own_n_start=20,
        own_n_peak=20,
        own_n_end=18,
        enemy_n_start=5,
        enemy_n_peak=5,
        own_comp_start={"ROACH": 20},
        enemy_comp_start={"ZEALOT": 5},
        own_comp_peak={"ROACH": 16, "ROACHBURROWED": 4},
        enemy_comp_peak={"ZEALOT": 5},
        own_hp_lost=400.0,
        enemy_hp_lost=200.0,
        underdog_frac=0.0,
        siege_while_army_frac=0.0,
        samples=4,
    )
    assert diagnose_tunneling_claws(samples, [eng]) == []


def test_unit_orders_are_move_only():
    move = SimpleNamespace(
        orders=[SimpleNamespace(ability=SimpleNamespace(name="MOVE"))]
    )
    attack = SimpleNamespace(
        orders=[SimpleNamespace(ability=SimpleNamespace(name="ATTACK_ATTACK"))]
    )
    idle = SimpleNamespace(orders=[])
    assert unit_orders_are_move_only(move) is True
    assert unit_orders_are_move_only(attack) is False
    assert unit_orders_are_move_only(idle) is False
