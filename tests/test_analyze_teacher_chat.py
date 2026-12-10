"""Teacher chat parsing / diagnosis for replay analysis (no SC2)."""

from __future__ import annotations

from types import SimpleNamespace

from tools.analyze_teacher_replay import (
    ChatEvent,
    Engagement,
    Sample,
    collect_state_chat,
    diagnose_chat,
    parse_teacher_chat,
    parse_teacher_combat_chat,
    summarize_chat,
    write_report,
)
from pathlib import Path


def test_parse_combat_chat_dive():
    msg = (
        "ling_rush ATTACK at (130,26) full pack dive — diving main for workers"
    )
    p = parse_teacher_combat_chat(msg)
    assert p is not None
    assert p["strategy"] == "ling_rush"
    assert p["command"] == "ATTACK"
    assert p["x"] == 130 and p["y"] == 26
    assert p["full_pack_dive"] is True
    assert p["reason_key"] == "ling_worker_pressure"


def test_parse_combat_chat_ling_flood_continue_main():
    from tools.analyze_teacher_replay import parse_teacher_chat

    p = parse_teacher_chat(
        "ling_rush ATTACK at (100,100) full pack dive — flooding main after FE cleared"
    )
    assert p is not None
    assert p["reason_key"] == "ling_flood_continue_main"


def test_parse_combat_chat_ling_flood_expanded():
    msg = (
        "ling_rush ATTACK at (80,50) full pack dive — "
        "flooding natural (enemy expanded)"
    )
    p = parse_teacher_combat_chat(msg)
    assert p is not None
    assert p["full_pack_dive"] is True
    assert p["reason_key"] == "ling_flood_expanded"


def test_parse_combat_chat_runby():
    msg = (
        "ling_rush DEFEND at (80,50) tip 2 rest forward — "
        "run-by (2 scout + off-path pack)"
    )
    p = parse_teacher_chat(msg)
    assert p is not None
    assert p["command"] == "DEFEND"
    assert p["tip"] == 2
    assert p["rest_forward"] is True
    assert p["full_pack_dive"] is False
    assert p["reason_key"] == "ling_runby_split"


def test_parse_strategy_switch_chat():
    p = parse_teacher_chat("switch → roach_contain")
    assert p is not None
    assert p["kind"] == "strategy_switch"
    assert p["to"] == "roach_contain"


def test_parse_hard_defense_intent_chat():
    p = parse_teacher_chat(
        "hard defense → tech switch (race=Protoss army={ZEALOT:1})"
    )
    assert p is not None
    assert p["kind"] == "intent_event"
    assert p["event"] == "hard_defense"
    assert p["race"] == "Protoss"


def test_parse_enemy_roach_warren_intent_chat():
    p = parse_teacher_chat(
        "enemy Roach Warren spotted → roach_transition"
    )
    assert p is not None
    assert p["kind"] == "intent_event"
    assert p["event"] == "enemy_roach_warren"


def test_parse_army_crushed_and_timing_wave_chat():
    crushed = parse_teacher_chat("army crushed → tech switch (race=Terran)")
    assert crushed is not None
    assert crushed["event"] == "army_crushed"
    wave = parse_teacher_chat(
        "timing wave sent (peak_ready=8) — tech switches armed"
    )
    assert wave is not None
    assert wave["event"] == "timing_wave_sent"
    assert wave["peak_ready"] == 8


def test_parse_no_placement_and_no_builder_chat():
    nest = parse_teacher_chat("no placement → BANELINGNEST")
    assert nest is not None
    assert nest["kind"] == "build_fail"
    assert nest["fail"] == "placement"
    assert nest["structure"] == "BANELINGNEST"
    assert nest["reason_key"] == "no_placement_banelingnest"

    warren = parse_teacher_chat("no builder → ROACHWARREN")
    assert warren is not None
    assert warren["kind"] == "build_fail"
    assert warren["fail"] == "builder"
    assert warren["structure"] == "ROACHWARREN"


def test_parse_bo_block_and_baneling_morph_chat():
    third = parse_teacher_chat(
        "block HATCHERY 3rd — finish warren/Roach ball/Lair first"
    )
    assert third is not None
    assert third["kind"] == "bo_block"
    assert third["body"].upper().startswith("HATCHERY")
    assert "3rd" in third["body"].lower() or "3RD" in third["body"].upper()

    morph = parse_teacher_chat(
        "baneling morph issued 0/4 (nest up, bank ok, ability_id=4119)"
    )
    assert morph is not None
    assert morph["kind"] == "bo_block"
    assert morph["reason_key"] == "baneling_morph_issued_zero"
    assert morph["ability_id"] == 4119


def test_chat_third_hatch_blocked_flag():
    events = [
        ChatEvent(
            t=400.0,
            loop=9000,
            player_id=1,
            message=(
                "block HATCHERY 3rd — finish warren/Roach ball/Lair first"
            ),
        ),
    ]
    summary = summarize_chat(events)
    flags = diagnose_chat(summary, samples=[], engagements=[])
    assert "chat_third_hatch_blocked" in flags


def test_chat_nest_placement_fail_flag():
    events = [
        ChatEvent(
            t=150.0,
            loop=3000,
            player_id=1,
            message="no placement → BANELINGNEST",
        ),
    ]
    summary = summarize_chat(events)
    flags = diagnose_chat(summary, samples=[], engagements=[])
    assert "chat_nest_placement_fail" in flags


def test_summarize_chat_transitions_and_redive_flag():
    events = [
        ChatEvent(
            t=90.0,
            loop=2000,
            player_id=1,
            message=(
                "ling_rush ATTACK at (100,100) full pack dive — "
                "diving main for workers"
            ),
        ),
        ChatEvent(
            t=110.0,
            loop=2500,
            player_id=1,
            message=(
                "ling_rush DEFEND at (80,50) tip 2 rest forward — "
                "run-by (2 scout + off-path pack)"
            ),
        ),
        ChatEvent(
            t=140.0,
            loop=3000,
            player_id=1,
            message=(
                "ling_rush ATTACK at (100,100) full pack dive — "
                "diving main for workers"
            ),
        ),
    ]
    summary = summarize_chat(events)
    assert summary["teacher_combat_count"] == 3
    assert len(summary["transitions"]) >= 2
    flags = diagnose_chat(summary, samples=[], engagements=[])
    assert "chat_redive_after_runby" in flags


def test_chat_missing_during_fights_flag():
    eng = Engagement(
        start_t=60.0,
        end_t=80.0,
        start_loop=1000,
        end_loop=1500,
        own_n_start=12,
        own_n_peak=12,
        own_n_end=4,
        enemy_n_start=3,
        enemy_n_peak=5,
        own_comp_start={"ZERGLING": 12},
        enemy_comp_start={"ZEALOT": 1},
        own_comp_peak={"ZERGLING": 12},
        enemy_comp_peak={"ZEALOT": 1},
        own_hp_lost=200.0,
        enemy_hp_lost=50.0,
        underdog_frac=0.0,
        siege_while_army_frac=0.0,
        samples=5,
    )
    summary = summarize_chat([])
    flags = diagnose_chat(summary, samples=[], engagements=[eng])
    assert "chat_missing_during_fights" in flags


def test_chat_tip12_blocks_roach_push_flag():
    """L20: tip-12 expo harass while Roach wave / upgrades are ready."""
    events = [
        ChatEvent(
            t=400.0,
            loop=9000,
            player_id=1,
            message=(
                "roach_contain ATTACK at (80,50) tip 12 — harassing expo"
            ),
        )
    ]
    summary = summarize_chat(events)
    samples = [
        Sample(
            t=400.0,
            loop=9000,
            own_army_n=40,
            enemy_combat_n=5,
            own_workers=30,
            own_bases=2,
            idle_workers=0,
            own_comp={"ROACH": 40},
            enemy_comp={"ZEALOT": 5},
            own_hp=4000.0,
            enemy_hp=500.0,
            contact=False,
            local_own=40,
            local_enemy=0,
            near_structure_own=0,
            own_cx=50.0,
            own_cy=50.0,
            enemy_cx=None,
            enemy_cy=None,
            dist_to_enemy_main=40.0,
            upgrades=("TUNNELINGCLAWS", "GLIALRECONSTITUTION"),
        )
    ]
    flags = diagnose_chat(summary, samples=samples, engagements=[])
    assert "chat_tip12_blocks_roach_push" in flags


def test_chat_tip12_ok_before_roach_wave():
    events = [
        ChatEvent(
            t=200.0,
            loop=4000,
            player_id=1,
            message=(
                "roach_contain ATTACK at (80,50) tip 12 — harassing expo"
            ),
        )
    ]
    summary = summarize_chat(events)
    samples = [
        Sample(
            t=200.0,
            loop=4000,
            own_army_n=14,
            enemy_combat_n=2,
            own_workers=20,
            own_bases=2,
            idle_workers=0,
            own_comp={"ZERGLING": 14},
            enemy_comp={"ZEALOT": 2},
            own_hp=500.0,
            enemy_hp=200.0,
            contact=False,
            local_own=14,
            local_enemy=0,
            near_structure_own=0,
            own_cx=50.0,
            own_cy=50.0,
            enemy_cx=None,
            enemy_cy=None,
            dist_to_enemy_main=40.0,
            upgrades=(),
        )
    ]
    flags = diagnose_chat(summary, samples=samples, engagements=[])
    assert "chat_tip12_blocks_roach_push" not in flags


def test_chat_roach_push_recalled_vs_air_flag():
    """L34: PUSH → home_under_attack with Roaches + Mutas (Ultralove)."""
    events = [
        ChatEvent(
            t=500.0,
            loop=11200,
            player_id=1,
            message=(
                "roach_transition ATTACK at (100,50) — pushing main"
            ),
        ),
        ChatEvent(
            t=540.0,
            loop=12100,
            player_id=1,
            message=(
                "roach_transition DEFEND at (20,20) — defending home"
            ),
        ),
    ]
    summary = summarize_chat(events)
    samples = [
        Sample(
            t=540.0,
            loop=12100,
            own_army_n=40,
            enemy_combat_n=8,
            own_workers=30,
            own_bases=2,
            idle_workers=0,
            own_comp={"ROACH": 40},
            enemy_comp={"MUTALISK": 8},
            own_hp=4000.0,
            enemy_hp=800.0,
            contact=False,
            local_own=40,
            local_enemy=0,
            near_structure_own=0,
            own_cx=50.0,
            own_cy=50.0,
            enemy_cx=None,
            enemy_cy=None,
            dist_to_enemy_main=40.0,
            upgrades=("TUNNELINGCLAWS", "BURROW"),
        )
    ]
    flags = diagnose_chat(summary, samples=samples, engagements=[])
    assert "chat_roach_push_recalled_vs_air" in flags


def test_chat_home_defend_without_prior_push_ok():
    """Home DEFEND alone is fine — L34 flag needs a prior PUSH chat line."""
    events = [
        ChatEvent(
            t=300.0,
            loop=6700,
            player_id=1,
            message="roach_transition DEFEND at (20,20) — defending home",
        )
    ]
    summary = summarize_chat(events)
    samples = [
        Sample(
            t=300.0,
            loop=6700,
            own_army_n=40,
            enemy_combat_n=8,
            own_workers=30,
            own_bases=2,
            idle_workers=0,
            own_comp={"ROACH": 40},
            enemy_comp={"MUTALISK": 8},
            own_hp=4000.0,
            enemy_hp=800.0,
            contact=False,
            local_own=40,
            local_enemy=0,
            near_structure_own=0,
            own_cx=20.0,
            own_cy=20.0,
            enemy_cx=None,
            enemy_cy=None,
            dist_to_enemy_main=80.0,
            upgrades=("TUNNELINGCLAWS",),
        )
    ]
    flags = diagnose_chat(summary, samples=samples, engagements=[])
    assert "chat_roach_push_recalled_vs_air" not in flags


def test_collect_state_chat_reads_python_sc2_messages():
    state = SimpleNamespace(
        chat=[
            SimpleNamespace(player_id=1, message="switch → roach_contain"),
            SimpleNamespace(player_id=2, message="gg"),
        ]
    )
    ev = collect_state_chat(state, t=12.5, loop=280)
    assert len(ev) == 2
    assert ev[0].message.startswith("switch")


def test_analyze_post_switch_drone_before_expand_flags():
    """After contain switch: drones on 1-base before Hatch → flags."""
    from tools.analyze_teacher_replay import analyze_post_switch_expand

    events = [
        ChatEvent(
            t=127.0,
            loop=2800,
            player_id=1,
            message="switch → roach_contain",
        )
    ]
    summary = summarize_chat(events)
    # 10 → 13 drones over ~50s on 1-base, gas still on, then expand.
    samples = []
    for i, (t, drones, gas) in enumerate(
        [
            (127.0, 10, 1),
            (140.0, 11, 1),
            (155.0, 12, 1),
            (165.0, 13, 1),
            (175.0, 13, 1),
            (180.0, 12, 1),  # bases flip next
        ]
    ):
        samples.append(
            Sample(
                t=t,
                loop=int(t * 22.4),
                own_army_n=12,
                enemy_combat_n=1,
                own_workers=drones,
                own_bases=1 if t < 180.0 else 2,
                idle_workers=0,
                own_comp={"ZERGLING": 12},
                enemy_comp={"ZEALOT": 1},
                own_hp=400.0,
                enemy_hp=100.0,
                contact=False,
                local_own=12,
                local_enemy=0,
                near_structure_own=0,
                own_cx=50.0,
                own_cy=50.0,
                enemy_cx=None,
                enemy_cy=None,
                dist_to_enemy_main=40.0,
                workers_on_gas=gas,
                structures={"HATCHERY": 1 if t < 180.0 else 2, "EXTRACTOR": 1},
            )
        )
    # Fix last sample as 2-base expand moment.
    samples[-1] = Sample(
        t=180.0,
        loop=int(180.0 * 22.4),
        own_army_n=12,
        enemy_combat_n=1,
        own_workers=12,
        own_bases=2,
        idle_workers=0,
        own_comp={"ZERGLING": 12},
        enemy_comp={"ZEALOT": 1},
        own_hp=400.0,
        enemy_hp=100.0,
        contact=False,
        local_own=12,
        local_enemy=0,
        near_structure_own=0,
        own_cx=50.0,
        own_cy=50.0,
        enemy_cx=None,
        enemy_cy=None,
        dist_to_enemy_main=40.0,
        workers_on_gas=1,
        structures={"HATCHERY": 2, "EXTRACTOR": 1},
    )
    flags, detail = analyze_post_switch_expand(summary, samples)
    assert detail["switch_to"] == "roach_contain"
    assert detail["drones_gained_1base"] >= 2
    assert detail["peak_drones_1base"] == 13
    assert "post_switch_drone_before_expand" in flags
    assert "post_switch_drone_overshoot" in flags
    assert "post_switch_gas_before_expand" in flags


def test_analyze_post_switch_clean_expand_no_flags():
    from tools.analyze_teacher_replay import analyze_post_switch_expand

    summary = summarize_chat(
        [
            ChatEvent(
                t=100.0,
                loop=2000,
                player_id=1,
                message="switch → roach_transition",
            )
        ]
    )
    samples = [
        Sample(
            t=t,
            loop=int(t * 22.4),
            own_army_n=10,
            enemy_combat_n=0,
            own_workers=workers,
            own_bases=bases,
            idle_workers=0,
            own_comp={"ZERGLING": 10},
            enemy_comp={},
            own_hp=350.0,
            enemy_hp=0.0,
            contact=False,
            local_own=10,
            local_enemy=0,
            near_structure_own=0,
            own_cx=50.0,
            own_cy=50.0,
            enemy_cx=None,
            enemy_cy=None,
            dist_to_enemy_main=40.0,
            workers_on_gas=0,
            structures={"HATCHERY": bases, "EXTRACTOR": 1},
        )
        for t, workers, bases in (
            (100.0, 12, 1),
            (110.0, 12, 1),
            (115.0, 12, 2),  # expand quickly, no drone growth
        )
    ]
    flags, detail = analyze_post_switch_expand(summary, samples)
    assert detail["drones_gained_1base"] == 0
    assert flags == []


def test_analyze_post_switch_pause_at_twelve_is_not_a_stall():
    """PRE_EXPAND 10→12 while banking Hatch must not flag drone-before-expand."""
    from tools.analyze_teacher_replay import analyze_post_switch_expand

    summary = summarize_chat(
        [
            ChatEvent(
                t=100.0,
                loop=2000,
                player_id=1,
                message="switch → roach_transition",
            )
        ]
    )
    samples = [
        Sample(
            t=t,
            loop=int(t * 22.4),
            own_army_n=10,
            enemy_combat_n=0,
            own_workers=workers,
            own_bases=bases,
            idle_workers=0,
            own_comp={"ZERGLING": 10},
            enemy_comp={},
            own_hp=350.0,
            enemy_hp=0.0,
            contact=False,
            local_own=10,
            local_enemy=0,
            near_structure_own=0,
            own_cx=50.0,
            own_cy=50.0,
            enemy_cx=None,
            enemy_cy=None,
            dist_to_enemy_main=40.0,
            workers_on_gas=0,
            structures={"HATCHERY": bases, "EXTRACTOR": 1},
        )
        for t, workers, bases in (
            (100.0, 10, 1),
            (120.0, 11, 1),
            (140.0, 12, 1),
            (145.0, 12, 2),
        )
    ]
    flags, detail = analyze_post_switch_expand(summary, samples)
    assert detail["drones_gained_1base"] == 2
    assert detail["peak_drones_1base"] == 12
    assert "post_switch_drone_before_expand" not in flags
    assert "post_switch_drone_overshoot" not in flags


def test_write_report_includes_chat_section(tmp_path: Path):
    events = [
        ChatEvent(
            t=90.0,
            loop=2000,
            player_id=1,
            message=(
                "ling_rush ATTACK at (100,100) full pack dive — "
                "diving main for workers"
            ),
        )
    ]
    sample = Sample(
        t=90.0,
        loop=2000,
        own_army_n=12,
        enemy_combat_n=0,
        own_workers=14,
        own_bases=1,
        idle_workers=0,
        own_comp={"ZERGLING": 12},
        enemy_comp={},
        own_hp=400.0,
        enemy_hp=0.0,
        contact=False,
        local_own=12,
        local_enemy=0,
        near_structure_own=0,
        own_cx=50.0,
        own_cy=50.0,
        enemy_cx=None,
        enemy_cy=None,
        dist_to_enemy_main=40.0,
    )
    out_json = tmp_path / "r.json"
    out_md = tmp_path / "r.md"
    report = write_report(
        replay_path=Path("fake.SC2Replay"),
        result="Victory",
        samples=[sample],
        engagements=[],
        curve=[],
        out_json=out_json,
        out_md=out_md,
        chat_events=events,
    )
    assert report["chat"]["teacher_combat_count"] == 1
    md = out_md.read_text(encoding="utf-8")
    assert "## Teacher chat (combat intent)" in md
    assert "diving main for workers" in md or "ling_worker_pressure" in md
