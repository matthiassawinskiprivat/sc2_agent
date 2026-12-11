"""Unit tests for combat engagement heuristics (no SC2)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Dict, Optional

from tools.analyze_teacher_replay import (
    Engagement,
    Sample,
    collect_upgrades_in_progress,
    composition_snapshot_due,
    composition_timeline_row,
    position_snapshot,
    unit_position_row,
    collect_map_landmarks,
    note_enemy_buildings_seen,
    parse_replay_time,
    parse_combat_window,
    parse_economy_window,
    time_in_combat_windows,
    time_in_economy_windows,
    new_economy_state,
    economy_snapshot,
    economy_markdown_lines,
    finalize_economy_stuck,
    worker_carry_info,
    engagement_is_heavy_loss,
    heavy_loss_windows,
    combat_windows_from_report,
    combat_unit_row,
    combat_frame,
    combat_effect_row,
    note_enemy_upgrade_detections,
    note_combat_disappearances,
    note_new_upgrades,
    own_units_for_composition,
    read_supply,
    supply_curve_fields,
    apply_replay_playback_speed,
    replay_speed_increase_count,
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


def test_replay_speed_increase_count_reaches_8x():
    assert replay_speed_increase_count(1) == 0
    assert replay_speed_increase_count(2) == 1
    assert replay_speed_increase_count(4) == 2
    assert replay_speed_increase_count(8) == 3


def test_replay_speed_increase_count_rejects_unknown():
    import pytest

    with pytest.raises(ValueError):
        replay_speed_increase_count(3)


def test_apply_replay_playback_speed_without_process():
    assert apply_replay_playback_speed(None) is False
    assert apply_replay_playback_speed(0) is False


def test_read_supply_prefers_observer_used_and_cap():
    bot = SimpleNamespace(
        supply_used=169,
        supply_cap=176,
        state=SimpleNamespace(common=SimpleNamespace(food_used=1, food_cap=2)),
    )
    assert read_supply(bot) == (169, 176)


def test_read_supply_falls_back_to_player_common():
    bot = SimpleNamespace(
        state=SimpleNamespace(common=SimpleNamespace(food_used=169, food_cap=176)),
    )
    assert read_supply(bot) == (169, 176)


def test_supply_curve_fields_store_used_and_cap():
    sample = _sample(10.0, minerals=1550, vespene=822)
    sample.supply_used = 169
    sample.supply_cap = 176
    assert supply_curve_fields(sample) == {"supply_used": 169, "supply_cap": 176}


def test_report_stores_supply_used_and_cap(tmp_path):
    from tools.analyze_teacher_replay import write_report

    sample = _sample(10.0, minerals=1550, vespene=822)
    sample.supply_used = 169
    sample.supply_cap = 176
    curve = [
        {
            "t": 10.0,
            "t_fmt": "00:10",
            "own_army": sample.own_army_n,
            "enemy_combat": sample.enemy_combat_n,
            "own_workers": sample.own_workers,
            "idle_workers": sample.idle_workers,
            "own_bases": sample.own_bases,
            "minerals": sample.minerals,
            "vespene": sample.vespene,
            **supply_curve_fields(sample),
        }
    ]
    out_json = tmp_path / "supply.json"
    out_md = tmp_path / "supply.md"
    report = write_report(
        replay_path=tmp_path / "supply.SC2Replay",
        result="Defeat",
        samples=[sample],
        engagements=[],
        curve=curve,
        out_json=out_json,
        out_md=out_md,
    )
    assert report["peak_supply_used"] == 169
    assert report["peak_supply_cap"] == 176
    assert report["curve"][0]["supply_used"] == 169
    assert report["curve"][0]["supply_cap"] == 176
    text = out_md.read_text(encoding="utf-8")
    assert "supply_used" in text
    assert "supply_cap" in text
    assert "| 169 | 176 |" in text


def _unit(name: str, tag: int) -> SimpleNamespace:
    return SimpleNamespace(type_id=SimpleNamespace(name=name), tag=tag)


def test_composition_census_includes_workers_structures_larva_and_overlords():
    units = [
        _unit("DRONE", 1),
        _unit("DRONE", 2),
        _unit("LARVA", 3),
        _unit("OVERLORD", 4),
        _unit("OVERSEER", 5),
        _unit("ZERGLING", 6),
        _unit("HATCHERY", 7),
    ]
    structures = [_unit("HATCHERY", 7), _unit("SPAWNINGPOOL", 8)]
    row = composition_timeline_row(30.0, own_units_for_composition(units, structures))
    assert row["t"] == 30.0
    assert row["t_fmt"] == "00:30"
    assert row["units"]["DRONE"] == 2
    assert row["units"]["LARVA"] == 1
    assert row["units"]["OVERLORD"] == 1
    assert row["units"]["OVERSEER"] == 1
    assert row["units"]["ZERGLING"] == 1
    assert row["units"]["HATCHERY"] == 1
    assert row["units"]["SPAWNINGPOOL"] == 1


def test_composition_snapshot_due_every_30_in_game_seconds():
    assert composition_snapshot_due(0.0, None) is True
    assert composition_snapshot_due(29.9, 0.0) is False
    assert composition_snapshot_due(30.0, 0.0) is True
    assert composition_snapshot_due(59.0, 30.0) is False
    assert composition_snapshot_due(60.0, 30.0) is True


def test_note_new_upgrades_records_every_upgrade_once():
    timeline = []
    seen = set()
    note_new_upgrades(timeline, seen, ("ZERGLINGMOVEMENTSPEED", "OVERLORDSPEED"), 90.0)
    note_new_upgrades(
        timeline,
        seen,
        ("ZERGLINGMOVEMENTSPEED", "OVERLORDSPEED", "GLIALRECONSTITUTION"),
        120.0,
    )
    assert [row["name"] for row in timeline] == [
        "ZERGLINGMOVEMENTSPEED",
        "OVERLORDSPEED",
        "GLIALRECONSTITUTION",
    ]
    assert timeline[0]["t"] == 90.0
    assert timeline[2]["t"] == 120.0
    assert timeline[2]["t_fmt"] == "02:00"


def test_collect_upgrades_in_progress_maps_research_orders():
    from sc2.dicts.unit_research_abilities import RESEARCH_INFO
    from sc2.ids.upgrade_id import UpgradeId

    ability = None
    for upgrades in RESEARCH_INFO.values():
        info = upgrades.get(UpgradeId.ZERGLINGMOVEMENTSPEED)
        if info:
            ability = info["ability"]
            break
    assert ability is not None
    structure = SimpleNamespace(
        type_id=SimpleNamespace(name="SPAWNINGPOOL"),
        orders=[
            SimpleNamespace(
                ability=SimpleNamespace(id=ability, exact_id=ability),
                progress=0.42,
            )
        ],
    )
    found = collect_upgrades_in_progress([structure])
    assert found == [
        {
            "name": "ZERGLINGMOVEMENTSPEED",
            "progress": 0.42,
            "structure": "SPAWNINGPOOL",
        }
    ]


def test_composition_row_stores_all_upgrades():
    row = composition_timeline_row(
        30.0,
        [_unit("DRONE", 1)],
        upgrades=("OVERLORDSPEED", "ZERGLINGMOVEMENTSPEED"),
        researching=[{"name": "GLIALRECONSTITUTION", "progress": 0.5, "structure": "ROACHWARREN"}],
    )
    assert row["upgrades"] == ["OVERLORDSPEED", "ZERGLINGMOVEMENTSPEED"]
    assert row["researching"][0]["name"] == "GLIALRECONSTITUTION"


def test_report_stores_upgrade_timeline(tmp_path):
    from tools.analyze_teacher_replay import write_report

    sample = _sample(0.0)
    timeline = [
        {"name": "ZERGLINGMOVEMENTSPEED", "t": 90.0, "t_fmt": "01:30"},
        {"name": "GLIALRECONSTITUTION", "t": 240.0, "t_fmt": "04:00"},
    ]
    out_json = tmp_path / "upgrades.json"
    out_md = tmp_path / "upgrades.md"
    report = write_report(
        replay_path=tmp_path / "upgrades.SC2Replay",
        result="Defeat",
        samples=[sample],
        engagements=[],
        curve=[],
        out_json=out_json,
        out_md=out_md,
        upgrade_timeline=timeline,
    )
    assert report["all_upgrades"] == ["ZERGLINGMOVEMENTSPEED", "GLIALRECONSTITUTION"]
    assert report["upgrade_timeline"][1]["t_fmt"] == "04:00"
    text = out_md.read_text(encoding="utf-8")
    assert "## Upgrades" in text
    assert "GLIALRECONSTITUTION" in text


def test_report_stores_composition_timeline(tmp_path):
    from tools.analyze_teacher_replay import write_report

    sample = _sample(0.0)
    timeline = [
        composition_timeline_row(
            0.0,
            [_unit("DRONE", 1), _unit("LARVA", 2), _unit("OVERLORD", 3), _unit("HATCHERY", 4)],
        ),
        composition_timeline_row(
            30.0,
            [_unit("DRONE", 1), _unit("OVERSEER", 5), _unit("SPAWNINGPOOL", 6)],
        ),
    ]
    out_json = tmp_path / "composition.json"
    out_md = tmp_path / "composition.md"
    report = write_report(
        replay_path=tmp_path / "composition.SC2Replay",
        result="Defeat",
        samples=[sample],
        engagements=[],
        curve=[],
        out_json=out_json,
        out_md=out_md,
        composition_timeline=timeline,
    )
    stored = report["composition_timeline"]
    assert stored[0]["units"]["DRONE"] == 1
    assert stored[0]["units"]["LARVA"] == 1
    assert stored[0]["units"]["OVERLORD"] == 1
    assert stored[0]["units"]["HATCHERY"] == 1
    assert stored[1]["t"] == 30.0
    assert stored[1]["units"]["OVERSEER"] == 1
    assert stored[1]["units"]["SPAWNINGPOOL"] == 1
    text = out_md.read_text(encoding="utf-8")
    assert "Composition (every 30 in-game seconds)" in text
    assert "OVERSEER" in text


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


def test_unit_position_row_records_move_target():
    unit = SimpleNamespace(
        tag=7,
        type_id=SimpleNamespace(name="ZERGLING"),
        position=SimpleNamespace(x=96.24, y=158.01),
        orders=[
            SimpleNamespace(
                ability=SimpleNamespace(name="MOVE"),
                target=SimpleNamespace(x=124.0, y=160.0),
            )
        ],
    )
    row = unit_position_row(unit)
    assert row is not None
    assert row["type"] == "ZERGLING"
    assert row["x"] == 96.2
    assert row["y"] == 158.0
    assert row["orders"] == [{"ability": "MOVE", "target": [124.0, 160.0]}]


def test_position_snapshot_keeps_army_and_enemy_structures():
    ling = SimpleNamespace(
        tag=7,
        type_id=SimpleNamespace(name="ZERGLING"),
        position=SimpleNamespace(x=96.0, y=158.0),
        orders=[],
    )
    drone = SimpleNamespace(
        tag=8,
        type_id=SimpleNamespace(name="DRONE"),
        position=SimpleNamespace(x=120.0, y=40.0),
        orders=[],
    )
    hall = SimpleNamespace(
        tag=9,
        type_id=SimpleNamespace(name="COMMANDCENTER"),
        position=SimpleNamespace(x=124.0, y=160.0),
        orders=[],
    )
    marine = SimpleNamespace(
        tag=10,
        type_id=SimpleNamespace(name="MARINE"),
        position=SimpleNamespace(x=120.0, y=154.0),
        orders=[],
    )
    snap = position_snapshot(
        112.0,
        own_units=[ling, drone],
        enemy_units=[marine],
        enemy_structures=[hall],
        enemy_main=(124.0, 160.0),
        own_start=(124.0, 48.0),
    )
    assert snap["t_fmt"] == "01:52"
    assert [u["type"] for u in snap["own_army"]] == ["ZERGLING"]
    assert snap["enemy_units"][0]["type"] == "MARINE"
    assert snap["enemy_units"][0]["x"] == 120.0
    assert snap["enemy_structures"][0]["type"] == "COMMANDCENTER"
    assert snap["enemy_main"] == [124.0, 160.0]


def test_collect_map_landmarks_records_starts_ramps_and_expansions():
    ramp_enemy = SimpleNamespace(
        top_center=SimpleNamespace(x=118.0, y=150.0),
        bottom_center=SimpleNamespace(x=112.0, y=144.0),
    )
    ramp_own = SimpleNamespace(
        top_center=SimpleNamespace(x=120.0, y=56.0),
        bottom_center=SimpleNamespace(x=116.0, y=62.0),
    )
    bot = SimpleNamespace(
        start_location=SimpleNamespace(x=124.0, y=48.0),
        enemy_start_locations=[SimpleNamespace(x=124.0, y=160.0)],
        _expansion_positions_list=[
            SimpleNamespace(x=96.0, y=158.0),
            SimpleNamespace(x=124.0, y=160.0),
            SimpleNamespace(x=124.0, y=48.0),
        ],
        game_info=SimpleNamespace(map_ramps=[ramp_enemy, ramp_own]),
    )
    marks = collect_map_landmarks(bot, enemy_main=(124.0, 160.0))
    assert marks["own_start"] == [124.0, 48.0]
    assert marks["enemy_starts"] == [[124.0, 160.0]]
    assert marks["enemy_main"] == [124.0, 160.0]
    assert [96.0, 158.0] in marks["expansions"]
    assert marks["enemy_main_ramp"]["top"] == [118.0, 150.0]
    assert marks["own_main_ramp"]["top"] == [120.0, 56.0]


def test_note_enemy_buildings_seen_keeps_last_position():
    seen = {}
    note_enemy_buildings_seen(
        seen,
        [{"tag": 9, "type": "COMMANDCENTER", "x": 124.0, "y": 160.0, "orders": []}],
        "01:52",
    )
    note_enemy_buildings_seen(
        seen,
        [{"tag": 9, "type": "ORBITALCOMMAND", "x": 124.0, "y": 160.0, "orders": []}],
        "03:10",
    )
    assert seen[9]["type"] == "ORBITALCOMMAND"
    assert seen[9]["first_seen"] == "01:52"
    assert seen[9]["last_seen"] == "03:10"


def test_detailed_report_writes_position_timeline(tmp_path):
    from tools.analyze_teacher_replay import write_report

    sample = Sample(
        t=112.0,
        loop=2500,
        own_army_n=6,
        enemy_combat_n=0,
        own_workers=12,
        own_bases=1,
        idle_workers=0,
        own_comp={"ZERGLING": 6},
        enemy_comp={},
        own_hp=210.0,
        enemy_hp=0.0,
        contact=False,
        local_own=0,
        local_enemy=0,
        near_structure_own=0,
        own_cx=96.0,
        own_cy=158.0,
        enemy_cx=None,
        enemy_cy=None,
        dist_to_enemy_main=28.0,
    )
    positions = [
        {
            "t": 112.0,
            "t_fmt": "01:52",
            "enemy_main": [124.0, 160.0],
            "own_army": [
                {"type": "ZERGLING", "x": 96.0, "y": 158.0, "orders": []},
                {"type": "ZERGLING", "x": 97.0, "y": 158.0, "orders": []},
            ],
        }
    ]
    out_json = tmp_path / "pos.json"
    out_md = tmp_path / "pos.md"
    report = write_report(
        replay_path=tmp_path / "pos.SC2Replay",
        result="Defeat",
        samples=[sample],
        engagements=[],
        curve=[],
        out_json=out_json,
        out_md=out_md,
        position_timeline=positions,
        map_landmarks={
            "own_start": [124.0, 48.0],
            "enemy_starts": [[124.0, 160.0]],
            "enemy_main": [124.0, 160.0],
            "own_main_ramp": {"top": [120.0, 56.0], "bottom": [116.0, 62.0]},
            "enemy_main_ramp": {"top": [118.0, 150.0], "bottom": [112.0, 144.0]},
            "expansions": [[96.0, 158.0], [124.0, 160.0]],
            "ramps": [],
        },
        enemy_buildings_seen=[
            {
                "type": "COMMANDCENTER",
                "x": 124.0,
                "y": 160.0,
                "first_seen": "01:52",
                "last_seen": "03:10",
            }
        ],
    )
    assert report["position_timeline"][0]["own_army"][0]["x"] == 96.0
    assert report["map_landmarks"]["enemy_main_ramp"]["top"] == [118.0, 150.0]
    text = out_md.read_text(encoding="utf-8")
    assert "Unit positions (detailed)" in text
    assert "96.5,158.0" in text
    assert "Map landmarks" in text
    assert "Enemy buildings seen" in text
    assert "COMMANDCENTER" in text


def test_parse_combat_windows_accept_seconds_and_clock():
    assert parse_replay_time("125.5") == 125.5
    assert parse_replay_time("02:05") == 125.0
    assert parse_combat_window("02:05-02:40") == (125.0, 160.0)
    assert parse_combat_window("10-20") == (10.0, 20.0)
    assert time_in_combat_windows(130.0, [(125.0, 160.0)]) is True
    assert time_in_combat_windows(200.0, [(125.0, 160.0)]) is False


def test_heavy_loss_windows_select_large_army_losses():
    heavy = Engagement(
        start_t=125.0,
        end_t=160.0,
        start_loop=1,
        end_loop=2,
        own_n_start=20,
        own_n_peak=20,
        own_n_end=6,
        enemy_n_start=8,
        enemy_n_peak=8,
        own_comp_start={"ZERGLING": 20},
        enemy_comp_start={"MARINE": 8},
        own_comp_peak={"ZERGLING": 20},
        enemy_comp_peak={"MARINE": 8},
        own_hp_lost=420.0,
        enemy_hp_lost=40.0,
        underdog_frac=0.0,
        siege_while_army_frac=0.0,
        samples=10,
    )
    light = Engagement(
        start_t=300.0,
        end_t=310.0,
        start_loop=3,
        end_loop=4,
        own_n_start=12,
        own_n_peak=12,
        own_n_end=11,
        enemy_n_start=2,
        enemy_n_peak=2,
        own_comp_start={"ZERGLING": 12},
        enemy_comp_start={"MARINE": 2},
        own_comp_peak={"ZERGLING": 12},
        enemy_comp_peak={"MARINE": 2},
        own_hp_lost=35.0,
        enemy_hp_lost=70.0,
        underdog_frac=0.0,
        siege_while_army_frac=0.0,
        samples=4,
    )
    assert engagement_is_heavy_loss(heavy) is True
    assert engagement_is_heavy_loss(light) is False
    windows = heavy_loss_windows([heavy, light])
    assert len(windows) == 1
    assert windows[0]["engagement"] == 1
    assert windows[0]["start_t"] == 123.0
    assert windows[0]["end_t"] == 162.0
    chosen = combat_windows_from_report(
        {
            "engagements": [
                {
                    "start_t": 125.0,
                    "end_t": 160.0,
                    "own_hp_lost": 420.0,
                    "own_n_start": 20,
                    "own_n_end": 6,
                }
            ]
        },
        engagement_indices=[1],
    )
    assert chosen == [(123.0, 162.0)]


def test_combat_unit_row_records_fight_state():
    unit = SimpleNamespace(
        tag=7,
        type_id=SimpleNamespace(name="ROACH"),
        position=SimpleNamespace(x=40.0, y=50.0),
        orders=[],
        health=80.0,
        health_max=145.0,
        shield=0.0,
        shield_max=0.0,
        energy=0.0,
        energy_max=0.0,
        weapon_cooldown=0.7,
        weapon_ready=False,
        cloak=SimpleNamespace(name="NotCloaked"),
        is_cloaked=False,
        is_revealed=False,
        is_burrowed=True,
        is_flying=False,
        is_visible=True,
        is_hallucination=False,
        is_detector=False,
        is_attacking=True,
        is_moving=False,
        is_idle=False,
        engaged_target_tag=99,
        facing=1.2,
        armor=1.0,
        attack_upgrade_level=1,
        armor_upgrade_level=0,
        shield_upgrade_level=0,
        ground_range=4.0,
        air_range=0.0,
        buffs=[SimpleNamespace(name="TUNNELING")],
    )
    row = combat_unit_row(unit, side="own")
    assert row is not None
    assert row["health"] == 80.0
    assert row["weapon_cooldown"] == 0.7
    assert row["burrowed"] is True
    assert row["energy"] == 0.0
    assert row["engaged_target_tag"] == 99
    assert row["buffs"] == ["TUNNELING"]
    assert "attack_upgrade" not in row
    assert "armor_upgrade" not in row
    assert "shield_upgrade" not in row


def test_enemy_upgrade_detection_keeps_first_seen_time():
    seen = {}
    marine = SimpleNamespace(
        type_id=SimpleNamespace(name="MARINE"),
        is_visible=True,
        is_flying=False,
        is_structure=False,
        attack_upgrade_level=1,
        armor_upgrade_level=0,
        shield_upgrade_level=0,
        health_max=55.0,
    )
    hidden = SimpleNamespace(
        type_id=SimpleNamespace(name="MARINE"),
        is_visible=False,
        is_flying=False,
        is_structure=False,
        attack_upgrade_level=3,
        armor_upgrade_level=2,
        shield_upgrade_level=0,
        health_max=55.0,
    )
    note_enemy_upgrade_detections(seen, [hidden], 40.0)
    assert seen == {}
    note_enemy_upgrade_detections(seen, [marine], 80.0)
    later = SimpleNamespace(
        type_id=SimpleNamespace(name="MARINE"),
        is_visible=True,
        is_flying=False,
        is_structure=False,
        attack_upgrade_level=1,
        armor_upgrade_level=1,
        shield_upgrade_level=0,
        health_max=55.0,
    )
    note_enemy_upgrade_detections(seen, [later], 120.0)
    assert seen["infantry weapons+1"]["t"] == 80.0
    assert seen["infantry weapons+1"]["unit"] == "MARINE"
    assert seen["combat shield"]["t"] == 80.0
    assert seen["infantry armor+1"]["t"] == 120.0
    assert "infantry weapons+3" not in seen


def test_combat_frame_and_disappearances():
    ling = SimpleNamespace(
        tag=7,
        type_id=SimpleNamespace(name="ZERGLING"),
        is_worker=False,
        is_structure=False,
        position=SimpleNamespace(x=10.0, y=12.0),
        orders=[],
        health=35.0,
        health_max=35.0,
    )
    marine = SimpleNamespace(
        tag=8,
        type_id=SimpleNamespace(name="MARINE"),
        position=SimpleNamespace(x=14.0, y=12.0),
        orders=[],
        health=45.0,
        health_max=45.0,
    )
    first = combat_frame(
        10.0,
        224,
        own_units=[ling],
        own_structures=[],
        enemy_units=[marine],
        enemy_structures=[],
    )
    second = combat_frame(
        10.2,
        228,
        own_units=[],
        own_structures=[],
        enemy_units=[marine],
        enemy_structures=[],
    )
    assert first["own"][0]["type"] == "ZERGLING"
    assert first["enemy"][0]["health"] == 45.0
    gone = note_combat_disappearances(first, second)
    assert gone[0]["tag"] == 7
    assert gone[0]["health"] == 35.0
    assert first["effects"] == []
    assert first["liberator_sieges"] == []


def test_combat_frame_records_effects_and_liberator_siege():
    liberator = SimpleNamespace(
        tag=21,
        type_id=SimpleNamespace(name="LIBERATORAG"),
        position=SimpleNamespace(x=30.0, y=40.0),
        orders=[],
        health=180.0,
        health_max=180.0,
        passengers_tags={3, 4},
        cargo_used=2,
        detect_range=0.0,
        radar_range=0.0,
        is_powered=False,
    )
    bile = SimpleNamespace(
        id=SimpleNamespace(name="RAVAGERCORROSIVEBILECP"),
        alliance=SimpleNamespace(name="Enemy"),
        owner=2,
        is_mine=False,
        is_enemy=True,
        radius=1.5,
        positions=[SimpleNamespace(x=31.0, y=41.0)],
    )
    zone = SimpleNamespace(
        id=SimpleNamespace(name="LIBERATORTARGETMORPHPERSISTENT"),
        alliance=SimpleNamespace(name="Enemy"),
        owner=2,
        is_mine=False,
        is_enemy=True,
        radius=5.0,
        positions=[SimpleNamespace(x=36.0, y=40.0)],
    )
    storm = SimpleNamespace(
        id=SimpleNamespace(name="PSISTORMPERSISTENT"),
        alliance=SimpleNamespace(name="Enemy"),
        owner=2,
        is_mine=False,
        is_enemy=True,
        radius=1.5,
        positions=[SimpleNamespace(x=28.0, y=39.0)],
    )
    scan = SimpleNamespace(
        id=SimpleNamespace(name="SCANNERSWEEP"),
        alliance=SimpleNamespace(name="Enemy"),
        owner=2,
        is_mine=False,
        is_enemy=True,
        radius=13.0,
        positions=[SimpleNamespace(x=30.0, y=40.0)],
    )
    frame = combat_frame(
        12.0,
        268,
        own_units=[],
        own_structures=[],
        enemy_units=[liberator],
        enemy_structures=[],
        effects=[bile, zone, storm, scan],
        power_sources=[
            SimpleNamespace(
                position=SimpleNamespace(x=20.0, y=20.0),
                radius=6.5,
                unit_tag=55,
            )
        ],
    )
    names = {row["name"] for row in frame["effects"]}
    assert names == {
        "RAVAGERCORROSIVEBILECP",
        "LIBERATORTARGETMORPHPERSISTENT",
        "PSISTORMPERSISTENT",
        "SCANNERSWEEP",
    }
    bile_row = next(row for row in frame["effects"] if row["name"] == "RAVAGERCORROSIVEBILECP")
    assert bile_row["positions"] == [[31.0, 41.0]]
    assert bile_row["radius"] == 1.5
    siege = frame["liberator_sieges"][0]
    assert siege["tag"] == 21
    assert siege["x"] == 30.0
    assert siege["y"] == 40.0
    assert siege["zone_positions"] == [[36.0, 40.0]]
    assert siege["zone_radius"] == 5.0
    assert frame["enemy"][0]["sieged"] is True
    assert frame["enemy"][0]["passenger_tags"] == [3, 4] or set(frame["enemy"][0]["passenger_tags"]) == {3, 4}
    assert frame["power_sources"][0]["tag"] == 55
    assert combat_effect_row(bile)["name"] == "RAVAGERCORROSIVEBILECP"


def test_report_lists_heavy_loss_followup(tmp_path):
    from tools.analyze_teacher_replay import write_report

    sample = Sample(
        t=125.0,
        loop=2800,
        own_army_n=20,
        enemy_combat_n=8,
        own_workers=12,
        own_bases=1,
        idle_workers=0,
        own_comp={"ZERGLING": 20},
        enemy_comp={"MARINE": 8},
        own_hp=700.0,
        enemy_hp=360.0,
        contact=True,
        local_own=20,
        local_enemy=8,
        near_structure_own=0,
        own_cx=96.0,
        own_cy=158.0,
        enemy_cx=100.0,
        enemy_cy=158.0,
        dist_to_enemy_main=20.0,
    )
    engagement = Engagement(
        start_t=125.0,
        end_t=160.0,
        start_loop=1,
        end_loop=2,
        own_n_start=20,
        own_n_peak=20,
        own_n_end=6,
        enemy_n_start=8,
        enemy_n_peak=8,
        own_comp_start={"ZERGLING": 20},
        enemy_comp_start={"MARINE": 8},
        own_comp_peak={"ZERGLING": 20},
        enemy_comp_peak={"MARINE": 8},
        own_hp_lost=420.0,
        enemy_hp_lost=40.0,
        underdog_frac=0.0,
        siege_while_army_frac=0.0,
        samples=10,
    )
    out_json = tmp_path / "loss.json"
    out_md = tmp_path / "loss.md"
    report = write_report(
        replay_path=tmp_path / "loss.SC2Replay",
        result="Defeat",
        samples=[sample],
        engagements=[engagement],
        curve=[],
        out_json=out_json,
        out_md=out_md,
    )
    assert report["heavy_loss_windows"][0]["engagement"] == 1
    text = out_md.read_text(encoding="utf-8")
    assert "Heavy army losses" in text
    assert "--combat --from-report" in text


def _eco_unit(**kwargs):
    pos = kwargs.pop("position", (0.0, 0.0))
    unit = SimpleNamespace(
        tag=kwargs.pop("tag", 1),
        type_id=SimpleNamespace(name=kwargs.pop("name", "DRONE")),
        position=SimpleNamespace(x=float(pos[0]), y=float(pos[1])),
        orders=kwargs.pop("orders", []),
        order_target=kwargs.pop("order_target", None),
        is_gathering=kwargs.pop("is_gathering", False),
        is_returning=kwargs.pop("is_returning", False),
        is_idle=kwargs.pop("is_idle", False),
        is_moving=kwargs.pop("is_moving", False),
        is_carrying_minerals=kwargs.pop("is_carrying_minerals", False),
        is_carrying_vespene=kwargs.pop("is_carrying_vespene", False),
        is_ready=kwargs.pop("is_ready", True),
        buffs=kwargs.pop("buffs", []),
        mineral_contents=kwargs.pop("mineral_contents", None),
        vespene_contents=kwargs.pop("vespene_contents", None),
        assigned_harvesters=kwargs.pop("assigned_harvesters", 0),
        ideal_harvesters=kwargs.pop("ideal_harvesters", 3),
    )
    for key, value in kwargs.items():
        setattr(unit, key, value)

    def distance_to(other):
        ox = float(getattr(getattr(other, "position", other), "x", 0.0))
        oy = float(getattr(getattr(other, "position", other), "y", 0.0))
        return ((unit.position.x - ox) ** 2 + (unit.position.y - oy) ** 2) ** 0.5

    unit.distance_to = distance_to
    return unit


def _eco_snapshot(workers, state, t=10.0, minerals=None, extractors=None, halls=None):
    hall = _eco_unit(tag=100, name="HATCHERY", position=(10.0, 10.0))
    patch = _eco_unit(
        tag=200,
        name="MINERALFIELD",
        position=(14.0, 10.0),
        mineral_contents=900,
    )
    extractor = _eco_unit(
        tag=300,
        name="EXTRACTOR",
        position=(8.0, 12.0),
        vespene_contents=1800,
        assigned_harvesters=2,
        ideal_harvesters=3,
    )
    return economy_snapshot(
        t,
        100,
        workers=workers,
        townhalls=halls or [hall],
        minerals=minerals or [patch],
        extractors=extractors or [extractor],
        geysers=[],
        minerals_bank=250,
        vespene_bank=80,
        supply_used=20,
        supply_cap=28,
        mineral_income=640.0,
        gas_income=120.0,
        state=state,
    )


def test_economy_saturation_counts_speed_mining_move():
    state = new_economy_state()
    gather = _eco_unit(
        tag=7,
        position=(14.0, 10.0),
        order_target=200,
        is_gathering=True,
        orders=[SimpleNamespace(ability=SimpleNamespace(name="HARVEST_GATHER"), target=200)],
    )
    first = _eco_snapshot([gather], state, t=10.0)
    assert first["bases"][0]["mineral_workers"] == 1
    assert first["bases"][0]["seat_capacity"] == 2
    assert first["bases"][0]["saturation"] == 0.5
    moving = _eco_unit(
        tag=7,
        position=(13.0, 10.0),
        order_target=None,
        is_moving=True,
        orders=[SimpleNamespace(ability=SimpleNamespace(name="MOVE"), target=None)],
    )
    second = _eco_snapshot([moving], state, t=10.4)
    assert second["worker_rows"][0]["work_target"] == 200
    assert second["worker_rows"][0]["role"] == "minerals"
    assert second["bases"][0]["mineral_workers"] == 1
    assert second["mineral_workers"] == 1


def test_economy_counts_gas_workers_including_return():
    state = new_economy_state()
    miner = _eco_unit(
        tag=8,
        position=(8.0, 12.0),
        order_target=300,
        is_gathering=True,
    )
    returning = _eco_unit(
        tag=9,
        position=(9.0, 11.0),
        is_returning=True,
        is_carrying_vespene=True,
        buffs=[SimpleNamespace(name="CARRYVESPENEGEYSERGAS")],
    )
    sample = _eco_snapshot([miner, returning], state, t=12.0)
    assert sample["gas_workers"] == 2
    assert sample["extractors"][0]["workers"] == 2
    assert sample["extractors"][0]["remaining"] == 1800
    assert sample["extractors"][0]["assigned_harvesters"] == 2
    amounts = {row["tag"]: row["carry_amount"] for row in sample["worker_rows"]}
    assert amounts[9] == 4


def test_economy_records_remaining_minerals_and_carry_amount():
    state = new_economy_state()
    carrier = _eco_unit(
        tag=11,
        position=(12.0, 10.0),
        order_target=200,
        is_returning=True,
        is_carrying_minerals=True,
        buffs=[SimpleNamespace(name="CARRYMINERALFIELDMINERALS")],
    )
    rich = _eco_unit(
        tag=12,
        position=(12.5, 10.0),
        is_carrying_minerals=True,
        buffs=[SimpleNamespace(name="CARRYHIGHYIELDMINERALFIELDMINERALS")],
    )
    sample = _eco_snapshot([carrier, rich], state, t=14.0)
    assert sample["patches"][0]["remaining"] == 900
    amounts = {row["tag"]: row["carry_amount"] for row in sample["worker_rows"]}
    assert amounts[11] == 5
    assert amounts[12] == 7
    assert worker_carry_info(carrier)["carry_kind"] == "minerals"
    assert sample["mineral_income_per_min"] == 640.0
    assert sample["gas_income_per_min"] == 120.0


def test_economy_marks_worker_that_carries_and_never_returns():
    state = new_economy_state()
    stuck = _eco_unit(
        tag=15,
        position=(20.0, 20.0),
        is_carrying_minerals=True,
        is_returning=False,
        is_moving=False,
        buffs=[SimpleNamespace(name="CARRYMINERALFIELDMINERALS")],
    )
    _eco_snapshot([stuck], state, t=20.0)
    _eco_snapshot([stuck], state, t=25.0)
    periods = finalize_economy_stuck(state, 25.0)
    assert periods
    assert periods[0]["tag"] == 15
    assert periods[0]["reason"] == "carrying_not_returning"
    assert periods[0]["start_t"] == 20.0
    assert periods[0]["end_t"] == 25.0


def test_economy_window_parsing():
    assert parse_economy_window("04:00-06:30") == (240.0, 390.0)
    assert parse_economy_window("10-20") == (10.0, 20.0)
    assert time_in_economy_windows(250.0, [(240.0, 390.0)]) is True
    assert time_in_economy_windows(10.0, None) is True
    assert time_in_economy_windows(500.0, [(240.0, 390.0)]) is False


def test_economy_markdown_stays_summary_only():
    state = new_economy_state()
    worker = _eco_unit(
        tag=77,
        position=(14.0, 10.0),
        order_target=200,
        is_gathering=True,
    )
    sample = _eco_snapshot([worker], state, t=30.0)
    text = "\n".join(economy_markdown_lines([sample], []))
    assert "mineral income/min" in text
    assert "saturation at start" in text
    assert "gas at start" in text
    assert "remaining at start" in text
    assert "Stuck workers" in text
    assert "worker_rows" not in text
    assert "\"tag\": 77" not in text
    assert "carry_amount" not in text
