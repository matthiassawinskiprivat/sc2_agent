"""Contract tests for goal-conditioned economy planner."""

from src.teacher.economy_planner import (
    MacroPreference,
    MilestoneStatus,
    clamp_gas_for_mineral_recovery,
    drone_cap,
    milestone_status,
    optimal_gas_workers,
    plan_economy,
    plan_economy_for_strategy,
)
from src.teacher.milestones import (
    ROACH_TRANSITION_PIPELINE,
    Milestone,
    pipeline_for,
)
from src.teacher.world_state import WorldState


def test_optimal_gas_for_lair_prefers_three_on_gas():
    # Need 100 gas, 150 minerals, 19 workers, 1 extractor → 3 gas.
    g = optimal_gas_workers(
        minerals=50,
        vespene=0,
        cost_m=150,
        cost_g=100,
        workers=19,
        extractor_slots=3,
    )
    assert g == 3


def test_optimal_gas_zero_when_only_minerals_needed():
    g = optimal_gas_workers(
        minerals=0,
        vespene=200,
        cost_m=150,
        cost_g=100,
        workers=19,
        extractor_slots=6,
    )
    assert g == 0


def test_drone_cap_scales_with_bases_and_gas():
    assert drone_cap(1, 1) == 19
    assert drone_cap(2, 2) == 38
    assert drone_cap(3, 3) == 57


def test_lair_pending_continues_to_expand():
    """Lair started counts as done — contain BO expands without waiting for morph."""
    from src.teacher.milestones import ROACH_CONTAIN_PIPELINE

    world = WorldState(
        minerals=350,
        vespene=50,
        larva=3,
        supply_left=10,
        unit_counts={"DRONE": 19, "ROACH": 8},
        structure_counts={
            "HATCHERY": 1,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
            "ROACHWARREN": 1,
        },
        pending_counts={"LAIR": 1},
        townhall_count=1,
    )
    intent = plan_economy(
        world,
        ROACH_CONTAIN_PIPELINE,
        under_threat=False,
        army_tech_ready=True,
        alternate_tick=0,
    )
    assert intent.primary_id == "expand_natural"
    assert intent.macro_preference == MacroPreference.PRIMARY


def test_lair_pending_still_drones_after_expand_started():
    """Pending lair does not idle larva once natural is started (refill to eco stop)."""
    world = WorldState(
        minerals=200,
        vespene=50,
        larva=3,
        supply_left=10,
        # Under EXPAND_SATURATE_DRONES while Roach ball incomplete → refill drone.
        unit_counts={"DRONE": 18, "ROACH": 2},
        structure_counts={
            "HATCHERY": 1,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
            "ROACHWARREN": 1,
        },
        pending_counts={"HATCHERY": 1, "LAIR": 1},
        game_pending_counts={"HATCHERY": 1, "LAIR": 1},
        townhall_count=1,
    )
    intent = plan_economy(
        world,
        ROACH_TRANSITION_PIPELINE,
        under_threat=False,
        army_tech_ready=True,
        alternate_tick=0,
    )
    # Warren started → SATURATE is DONE; primary advances to the Roach ball.
    assert intent.primary_id == "army_20"
    assert intent.drone_cap == 20
    assert intent.macro_preference == MacroPreference.DRONE
    assert intent.gas_workers == 3


def test_expand_does_not_block_drones_under_cap():
    """After Lair, MINERAL_SATURATE pumps to full 16/base + gas seats."""
    world = WorldState(
        minerals=400,
        vespene=100,
        larva=4,
        supply_left=20,
        # Ball + Lair done; still under 16*2+3*2=38 → saturate_minerals.
        unit_counts={"DRONE": 33, "ROACH": 20},
        structure_counts={
            "HATCHERY": 2,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 2,
            "ROACHWARREN": 1,
            "LAIR": 1,
        },
        townhall_count=2,
    )
    intent = plan_economy_for_strategy(
        world, "roach_transition", army_tech_ready=True, alternate_tick=0
    )
    assert intent is not None
    assert intent.primary_id == "saturate_minerals"
    # Second extractor already started → dual-gas sticky → 16*2+3*2=38.
    assert intent.drone_cap == 38
    assert intent.macro_preference == MacroPreference.DRONE


def test_mineral_saturate_soft_done_unlocks_glial_when_dual_bank_floats():
    """
    Resource efficiency: huge dual bank must not wait for perfect 16/base.

    Ultralove Protoss Power loss: ~2890/1668 at 10:00 with Lair + warren while
    MINERAL_SATURATE forced DRONE-only — Glial never started, gas sat unused.
    """
    from src.teacher.milestones import ROACH_CONTAIN_PIPELINE

    world = WorldState(
        minerals=2700,
        vespene=1600,
        larva=4,
        supply_left=20,
        unit_counts={"DRONE": 23, "ROACH": 20, "QUEEN": 2},
        structure_counts={
            "HATCHERY": 1,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 3,
            "ROACHWARREN": 1,
            "LAIR": 1,
        },
        townhall_count=2,
    )
    intent = plan_economy(world, ROACH_CONTAIN_PIPELINE, army_tech_ready=True)
    assert intent.primary_id == "glial"
    assert intent.macro_preference == MacroPreference.PRIMARY
    assert milestone_status(
        world, next(m for m in ROACH_CONTAIN_PIPELINE.milestones if m.id == "glial")
    ) == MilestoneStatus.AFFORDABLE


def test_army_floor_interleave_can_pick_army():
    """After saturate+tech, army COMPOSE below floor → ARMY on odd tick."""
    world = WorldState(
        minerals=200,
        vespene=50,
        larva=3,
        supply_left=10,
        unit_counts={"DRONE": 35, "ROACH": 2},
        structure_counts={
            "HATCHERY": 2,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
            "ROACHWARREN": 1,
            "LAIR": 1,
        },
        townhall_count=2,
        upgrades={"GLIALRECONSTITUTION"},
    )
    intent = plan_economy(
        world,
        ROACH_TRANSITION_PIPELINE,
        army_tech_ready=True,
        alternate_tick=1,  # odd → army when below floor
    )
    assert intent.primary_id == "army_20"
    assert intent.macro_preference == MacroPreference.ARMY


def test_under_threat_prefers_army():
    world = WorldState(
        minerals=400,
        vespene=100,
        larva=4,
        supply_left=20,
        unit_counts={"DRONE": 20, "ROACH": 2},
        structure_counts={
            "HATCHERY": 1,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 2,
            "ROACHWARREN": 1,
            "LAIR": 1,
        },
        townhall_count=1,
        upgrades={"GLIALRECONSTITUTION"},
    )
    intent = plan_economy(
        world,
        ROACH_TRANSITION_PIPELINE,
        under_threat=True,
        army_tech_ready=True,
        alternate_tick=0,
    )
    assert intent.macro_preference == MacroPreference.ARMY


def test_gas_workers_drop_when_banked_for_pending_lair():
    world = WorldState(
        minerals=100,
        vespene=300,
        larva=2,
        unit_counts={"DRONE": 19},
        structure_counts={
            "HATCHERY": 1,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 2,
            "ROACHWARREN": 1,
        },
        pending_counts={"LAIR": 1},
        townhall_count=1,
    )
    intent = plan_economy(world, ROACH_TRANSITION_PIPELINE, army_tech_ready=True)
    # Lair pending with fat gas bank — should not keep max gas forever.
    assert intent.gas_workers <= 3


def test_pipelines_registered():
    assert pipeline_for("roach_transition") is not None
    assert pipeline_for("roach_contain") is not None
    assert pipeline_for("ling_rush") is None
    pipe = pipeline_for("roach_transition")
    assert pipe.max_extractors == 2
    assert pipe.milestones[0].id == "expand_natural"
    assert pipe.milestones[1].kind == "SATURATE"
    assert any(m.id == "army_20" and m.count == 20 for m in pipe.milestones)
    ids = [m.id for m in pipe.milestones]
    assert ids.index("army_20") < ids.index("lair")
    assert ids.index("lair") < ids.index("saturate_minerals")
    assert ids.index("saturate_minerals") < ids.index("glial")
    assert ids.index("glial") < ids.index("burrow")
    assert ids.index("burrow") < ids.index("claws")
    assert "army_40" not in ids


def test_mineral_saturate_after_lair_before_upgrades():
    """After 20 Roaches + Lair: fill 16/base before Glial (dual gas kept)."""
    world = WorldState(
        minerals=400,
        vespene=200,
        larva=4,
        supply_left=30,
        unit_counts={"DRONE": 24, "QUEEN": 2, "ROACH": 20},
        structure_counts={
            "HATCHERY": 2,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 2,
            "ROACHWARREN": 1,
            "LAIR": 1,
        },
        townhall_count=2,
    )
    intent = plan_economy(
        world, ROACH_TRANSITION_PIPELINE, army_tech_ready=True, alternate_tick=0
    )
    assert intent.primary_id == "saturate_minerals"
    assert intent.drone_cap == 38  # 16*2 + 3*2
    assert intent.macro_preference == MacroPreference.DRONE
    assert intent.gas_workers == 6

    full = WorldState(
        minerals=400,
        vespene=200,
        larva=4,
        supply_left=30,
        unit_counts={"DRONE": 38, "QUEEN": 2, "ROACH": 20},
        structure_counts={
            "HATCHERY": 2,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 2,
            "ROACHWARREN": 1,
            "LAIR": 1,
        },
        townhall_count=2,
    )
    full_intent = plan_economy(
        full, ROACH_TRANSITION_PIPELINE, army_tech_ready=True, alternate_tick=0
    )
    assert full_intent.primary_id == "glial"


def test_expand_primary_forces_zero_gas_workers():
    """Natural Hatch is minerals-only — no gas while expanding."""
    world = WorldState(
        minerals=100,
        vespene=50,
        larva=3,
        supply_left=10,
        unit_counts={"DRONE": 16, "QUEEN": 1},
        structure_counts={
            "HATCHERY": 1,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
        },
        townhall_count=1,
    )
    intent = plan_economy(
        world, ROACH_TRANSITION_PIPELINE, army_tech_ready=False, alternate_tick=0
    )
    assert intent.primary_id == "expand_natural"
    assert intent.gas_workers == 0


def test_pre_natural_never_mines_gas_even_with_vespene_bank():
    """Switch often leaves ~100 gas — still pull off until natural started."""
    world = WorldState(
        minerals=280,
        vespene=100,
        larva=3,
        supply_left=10,
        unit_counts={"DRONE": 14, "QUEEN": 1, "ZERGLING": 8},
        structure_counts={
            "HATCHERY": 1,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
        },
        townhall_count=1,
    )
    intent = plan_economy(
        world, ROACH_TRANSITION_PIPELINE, army_tech_ready=True, alternate_tick=0
    )
    assert intent.gas_workers == 0
    assert intent.primary_id == "expand_natural"


def test_pre_expand_pauses_drones_at_twelve_and_banks():
    """At 12 drones and <300 minerals: bank for Hatch, do not keep droning."""
    world = WorldState(
        minerals=200,
        vespene=40,
        larva=4,
        supply_left=10,
        unit_counts={"DRONE": 12, "QUEEN": 1},
        structure_counts={
            "HATCHERY": 1,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
        },
        townhall_count=1,
        expansion_slots=8,
    )
    intent = plan_economy(
        world, ROACH_TRANSITION_PIPELINE, army_tech_ready=False, alternate_tick=0
    )
    assert intent.primary_id == "expand_natural"
    assert intent.drone_cap == 12
    assert intent.macro_preference == MacroPreference.NONE
    assert intent.gas_workers == 0


def test_pre_expand_makes_drones_below_twelve():
    world = WorldState(
        minerals=150,
        vespene=0,
        larva=3,
        supply_left=8,
        unit_counts={"DRONE": 10, "QUEEN": 1},
        structure_counts={
            "HATCHERY": 1,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
        },
        townhall_count=1,
    )
    intent = plan_economy(
        world, ROACH_TRANSITION_PIPELINE, army_tech_ready=False, alternate_tick=0
    )
    assert intent.macro_preference == MacroPreference.DRONE
    assert intent.drone_cap == 12


def test_pre_expand_counts_pending_drones_toward_cap():
    """11 ready + 1 pending must not queue another drone (overshoot to 13)."""
    world = WorldState(
        minerals=200,
        vespene=0,
        larva=4,
        supply_left=10,
        unit_counts={"DRONE": 11, "QUEEN": 1},
        pending_counts={"DRONE": 1},
        structure_counts={
            "HATCHERY": 1,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
        },
        townhall_count=1,
        expansion_slots=8,
    )
    intent = plan_economy(
        world, ROACH_TRANSITION_PIPELINE, army_tech_ready=False, alternate_tick=0
    )
    assert intent.drone_cap == 12
    assert intent.macro_preference == MacroPreference.NONE
    assert intent.gas_workers == 0


def test_pre_expand_cap_holds_when_expand_latch_marks_saturate():
    """Issued Hatch (not in-game) must not open a 16+ drone SATURATE cap."""
    from src.teacher.milestones import ROACH_CONTAIN_PIPELINE

    world = WorldState(
        minerals=220,
        vespene=40,
        larva=4,
        supply_left=12,
        unit_counts={"DRONE": 12, "QUEEN": 1},
        structure_counts={
            "HATCHERY": 1,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
        },
        issued_counts={"HATCHERY": 1},
        pending_counts={"HATCHERY": 1},  # combined total sees it
        game_pending_counts={},  # not started in game yet
        townhall_count=1,
        expansion_slots=8,
    )
    assert world.townhalls_started() == 1
    assert world.townhalls_committed() >= 2
    intent = plan_economy(
        world, ROACH_CONTAIN_PIPELINE, army_tech_ready=False, alternate_tick=0
    )
    assert intent.drone_cap == 12
    assert intent.gas_workers == 0
    assert intent.macro_preference == MacroPreference.NONE


def test_pre_expand_takes_hatch_at_three_hundred():
    world = WorldState(
        minerals=300,
        vespene=0,
        larva=2,
        supply_left=8,
        unit_counts={"DRONE": 12, "QUEEN": 1},
        structure_counts={
            "HATCHERY": 1,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
        },
        townhall_count=1,
        expansion_slots=8,
    )
    intent = plan_economy(
        world, ROACH_TRANSITION_PIPELINE, army_tech_ready=False, alternate_tick=0
    )
    assert intent.macro_preference == MacroPreference.PRIMARY
    assert intent.primary_id == "expand_natural"


def test_one_base_high_drones_does_not_lookahead_warren():
    """
    Ling-rush often leaves 19+ drones. Saturate must not skip to warren
    while the natural is still missing — that built warren before expand.
    """
    from src.teacher.economy_planner import active_primary_lookahead
    from src.teacher.kernel import TeacherKernel
    from src.teacher.strategy import make_switcher
    from src.agent.commands import CommandType

    world = WorldState(
        minerals=200,  # warren affordable, hatch not yet
        vespene=100,
        larva=4,
        supply_left=20,
        unit_counts={"DRONE": 22, "QUEEN": 1, "ZERGLING": 30},
        structure_counts={
            "HATCHERY": 1,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
        },
        townhall_count=1,
        expansion_slots=8,
        game_loop=2000,
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
    )
    primary, lookahead = active_primary_lookahead(world, ROACH_TRANSITION_PIPELINE)
    assert primary is not None and primary.id == "expand_natural"
    assert lookahead is None or lookahead.id == "saturate"
    assert lookahead is None or lookahead.id != "warren"

    intent = plan_economy(
        world, ROACH_TRANSITION_PIPELINE, army_tech_ready=False, alternate_tick=0
    )
    assert intent.primary_id == "expand_natural"
    assert intent.lookahead_id != "warren"
    assert intent.macro_preference != MacroPreference.LOOKAHEAD_BUILD

    kernel = TeacherKernel(switcher=make_switcher("roach_transition"))
    result = kernel.step(world)
    if result.macro is not None and result.macro.command_type == CommandType.BUILD:
        assert result.macro.unit_type_id.name != "ROACHWARREN"
        assert result.macro.unit_type_id.name != "LAIR"


def test_saturate_forces_drones_before_warren():
    world = WorldState(
        minerals=400,
        vespene=120,
        larva=4,
        supply_left=20,
        unit_counts={"DRONE": 18},
        structure_counts={
            "HATCHERY": 2,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
        },
        townhall_count=2,
    )
    # Cap = EXPAND_SATURATE_DRONES; primary = saturate → DRONE, not warren/gas.
    intent = plan_economy(
        world, ROACH_TRANSITION_PIPELINE, army_tech_ready=False, alternate_tick=0
    )
    assert intent.primary_id == "saturate"
    assert intent.macro_preference == MacroPreference.DRONE
    assert intent.drone_cap == 20
    assert intent.gas_workers == 0


def test_roach_ball_holds_drone_cap_at_expand_saturate_stop():
    """At 20 drones with warren, larva go to Roaches — not full 16/base flood."""
    world = WorldState(
        minerals=400,
        vespene=50,
        larva=4,
        supply_left=30,
        unit_counts={"DRONE": 20, "QUEEN": 2, "ROACH": 4},
        structure_counts={
            "HATCHERY": 2,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
            "ROACHWARREN": 1,
        },
        townhall_count=2,
    )
    intent = plan_economy(
        world, ROACH_TRANSITION_PIPELINE, army_tech_ready=True, alternate_tick=0
    )
    assert intent.primary_id == "army_20"
    assert intent.drone_cap == 20
    assert intent.macro_preference != MacroPreference.DRONE


def test_saturate_keeps_gas_zero_until_warren_phase():
    """EXPAND_SATURATE_DRONES done → warren primary (150/0); gas opens for Roaches."""
    # Warren needs minerals only; WARREN phase still fills opening gas for Roaches.
    waiting = WorldState(
        minerals=400,
        vespene=0,
        larva=4,
        supply_left=20,
        unit_counts={"DRONE": 20, "QUEEN": 2},
        structure_counts={
            "HATCHERY": 2,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
        },
        townhall_count=2,
    )
    intent = plan_economy(
        waiting, ROACH_TRANSITION_PIPELINE, army_tech_ready=False, alternate_tick=0
    )
    assert intent.primary_id == "warren"
    assert intent.macro_preference == MacroPreference.PRIMARY
    assert intent.gas_workers == 3

    # Already have spare gas → still keep gas workers for upcoming Roaches
    # (do not surplus-pull to 0 just because warren itself costs 0 gas).
    ready = WorldState(
        minerals=400,
        vespene=100,
        larva=4,
        supply_left=20,
        unit_counts={"DRONE": 32, "QUEEN": 2},
        structure_counts={
            "HATCHERY": 2,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
        },
        townhall_count=2,
    )
    ready_intent = plan_economy(
        ready, ROACH_TRANSITION_PIPELINE, army_tech_ready=False, alternate_tick=0
    )
    assert ready_intent.primary_id == "warren"
    assert ready_intent.lookahead_id == "army_20"
    assert ready_intent.macro_preference == MacroPreference.PRIMARY
    assert ready_intent.gas_workers == 3


def test_warren_affordable_with_zero_gas_bank():
    """AI Arena: Roach Warren is 150/0 — build as soon as minerals allow after saturate."""
    from src.teacher.milestones import milestone_cost

    assert milestone_cost("ROACHWARREN") == (150, 0)
    world = WorldState(
        minerals=150,
        vespene=0,
        larva=4,
        supply_left=20,
        unit_counts={"DRONE": 20, "QUEEN": 2},
        structure_counts={
            "HATCHERY": 2,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
        },
        townhall_count=2,
    )
    intent = plan_economy(
        world, ROACH_TRANSITION_PIPELINE, army_tech_ready=False, alternate_tick=0
    )
    assert intent.primary_id == "warren"
    assert intent.macro_preference == MacroPreference.PRIMARY
    assert intent.gas_workers == 3
    assert intent.drone_cap == 20


def test_warren_banked_does_not_pull_gas_before_roach_ball():
    """Regression: spare gas after warren must not yank drones off gas (Roaches need it)."""
    world = WorldState(
        minerals=200,
        vespene=100,
        larva=4,
        supply_left=30,
        unit_counts={"DRONE": 35, "QUEEN": 2, "ROACH": 0},
        structure_counts={
            "HATCHERY": 2,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
            "ROACHWARREN": 1,
        },
        townhall_count=2,
    )
    intent = plan_economy(
        world, ROACH_TRANSITION_PIPELINE, army_tech_ready=True, alternate_tick=0
    )
    assert intent.primary_id == "army_20"
    assert intent.gas_workers == 3


def test_warren_started_exits_saturate_even_under_mineral_cap():
    """
    Live bug: warren morph spent a drone (19 < 20) kept SATURATE primary →
    drone flood + gas undersat. Warren started must complete SATURATE.
    """
    world = WorldState(
        minerals=300,
        vespene=0,
        larva=4,
        supply_left=20,
        unit_counts={"DRONE": 19, "QUEEN": 2, "ROACH": 0},
        structure_counts={
            "HATCHERY": 2,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
            "ROACHWARREN": 1,
        },
        townhall_count=2,
    )
    intent = plan_economy(
        world, ROACH_TRANSITION_PIPELINE, army_tech_ready=True, alternate_tick=0
    )
    assert intent.primary_id == "army_20"
    assert intent.gas_workers == 3


def test_mid_saturate_never_mines_gas_for_warren():
    """Regression: do not open gas / warren before EXPAND_SATURATE_DRONES."""
    from src.teacher.bo_phase import RoachTransitionPhase, roach_transition_phase
    from src.teacher.kernel import TeacherKernel
    from src.teacher.strategy import make_switcher

    world = WorldState(
        minerals=400,
        vespene=0,
        larva=4,
        supply_left=20,
        unit_counts={"DRONE": 18, "QUEEN": 2},
        structure_counts={
            "HATCHERY": 2,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
        },
        townhall_count=2,
        game_loop=3000,
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
    )
    assert roach_transition_phase(world) == RoachTransitionPhase.SATURATE
    intent = plan_economy(
        world, ROACH_TRANSITION_PIPELINE, army_tech_ready=False, alternate_tick=0
    )
    assert intent.primary_id == "saturate"
    assert intent.gas_workers == 0
    assert intent.drone_cap == 20

    kernel = TeacherKernel(switcher=make_switcher("roach_transition"))
    result = kernel.step(world)
    assert result.economy_intent is not None
    assert result.economy_intent.gas_workers == 0
    gas = [
        c
        for c in result.standing
        if c.command_type.name == "MINE_GAS"
    ]
    assert gas and gas[0].worker_count == 0
    if result.macro is not None and result.macro.command_type.name == "BUILD":
        assert result.macro.unit_type_id.name != "ROACHWARREN"


def test_milestone_status_lair_pending_counts_as_done():
    """Started morphs must not block the pipeline."""
    world = WorldState(
        structure_counts={"HATCHERY": 1},
        pending_counts={"LAIR": 1},
        townhall_count=1,
    )
    ms = Milestone("lair", "HAVE", unit="LAIR", count=1, cost_minerals=150, cost_vespene=100)
    assert milestone_status(world, ms) == MilestoneStatus.DONE


def test_expand_started_unlocks_saturate_without_ready_natural():
    """Pending natural → expand done; BO saturates / techs while Hatch morphs."""
    world = WorldState(
        minerals=400,
        vespene=120,
        larva=4,
        supply_left=20,
        unit_counts={"DRONE": 18, "QUEEN": 1},
        structure_counts={
            "HATCHERY": 1,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
        },
        pending_counts={"HATCHERY": 1},
        game_pending_counts={"HATCHERY": 1},
        townhall_count=1,
    )
    intent = plan_economy(
        world, ROACH_TRANSITION_PIPELINE, army_tech_ready=False, alternate_tick=0
    )
    assert intent.primary_id == "saturate"
    assert intent.macro_preference == MacroPreference.DRONE
    assert intent.drone_cap == 20  # EXPAND_SATURATE_DRONES; gas waits for warren


def test_kernel_applies_gas_and_drone_macro():
    from src.agent.commands import CommandType
    from src.teacher.kernel import TeacherKernel
    from src.teacher.strategy import make_switcher

    switcher = make_switcher("roach_transition")
    kernel = TeacherKernel(switcher=switcher)
    world = WorldState(
        minerals=400,
        vespene=80,
        larva=4,
        supply_left=20,
        unit_counts={"DRONE": 22, "ROACH": 8, "QUEEN": 2},
        structure_counts={
            "HATCHERY": 2,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 2,
            "ROACHWARREN": 1,
            "LAIR": 1,
        },
        townhall_count=2,
        upgrades={"GLIALRECONSTITUTION"},
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        game_loop=1000,
    )
    result = kernel.step(world)
    assert result.economy_intent is not None
    gas = [
        c
        for c in result.standing
        if c.command_type == CommandType.MINE_GAS
    ]
    assert len(gas) == 1
    assert gas[0].worker_count == result.economy_intent.gas_workers
    if result.economy_intent.macro_preference == MacroPreference.DRONE:
        assert result.macro is not None
        assert result.macro.unit_type_id.name == "DRONE"


def test_clamp_gas_for_mineral_recovery_g19():
    assert clamp_gas_for_mineral_recovery(4, 3) == 0
    assert clamp_gas_for_mineral_recovery(9, 6) == 0
    assert clamp_gas_for_mineral_recovery(10, 6) == 4  # reserve 6 minerals
    assert clamp_gas_for_mineral_recovery(20, 3) == 3


def test_e6_critical_drones_prefer_drone_rebuild():
    """E6: after militia wipe, refill drones (and gas=0) before army/upgrades."""
    world = WorldState(
        minerals=50,
        vespene=80,
        larva=4,
        supply_left=20,
        unit_counts={"DRONE": 4, "QUEEN": 2, "ROACH": 0},
        structure_counts={
            "HATCHERY": 2,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
            "ROACHWARREN": 1,
        },
        townhall_count=2,
        army_crushed=True,
        under_threat=False,
    )
    intent = plan_economy(
        world, ROACH_TRANSITION_PIPELINE, army_tech_ready=True, alternate_tick=0
    )
    assert intent.gas_workers == 0
    assert intent.macro_preference == MacroPreference.DRONE


def test_e6_crushed_rebuilds_drones_then_army_before_research():
    """E6: at drone cap with crushed ball, army beats affordable RESEARCH."""
    world = WorldState(
        minerals=200,
        vespene=200,
        larva=4,
        supply_left=40,
        # Cap ~38; army below floor; Glial is next after mineral sat.
        unit_counts={"DRONE": 38, "QUEEN": 2, "ROACH": 20},
        structure_counts={
            "HATCHERY": 2,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 2,
            "ROACHWARREN": 1,
            "LAIR": 1,
        },
        townhall_count=2,
        army_crushed=True,
    )
    intent = plan_economy(
        world, ROACH_TRANSITION_PIPELINE, army_tech_ready=True, alternate_tick=0
    )
    assert intent.primary_id == "glial"
    assert intent.macro_preference == MacroPreference.ARMY
