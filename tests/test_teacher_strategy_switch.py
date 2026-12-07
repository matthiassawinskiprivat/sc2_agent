"""Strategy switcher + forced wall flag — no SC2 process."""

from src.teacher.kernel import TeacherKernel
from src.teacher.scout import ScoutBlackboard
from src.teacher.strategy import make_switcher
from src.teacher.world_state import WorldState
from src.agent.commands import CommandType


def test_force_wall_switches_to_bane_transition():
    switcher = make_switcher("ling_rush")
    scout = ScoutBlackboard(force_enemy_walled=True, enemy_race="Terran")
    kernel = TeacherKernel(switcher=switcher, scout=scout)

    world = WorldState(
        minerals=200,
        supply_left=8,
        unit_counts={"DRONE": 16},
        structure_counts={"HATCHERY": 1, "SPAWNINGPOOL": 1},
        game_loop=1000,
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
    )
    result = kernel.step(world)
    assert result.switched_to == "bane_transition"
    assert result.strategy == "bane_transition"


def test_army_crushed_protoss_switches_to_roach():
    switcher = make_switcher("ling_rush")
    scout = ScoutBlackboard(
        army_crushed=True,
        enemy_race="Protoss",
        timing_wave_sent=True,
    )
    kernel = TeacherKernel(switcher=switcher, scout=scout)
    world = WorldState(game_loop=1000, unit_counts={"DRONE": 16})
    result = kernel.step(world)
    assert result.switched_to == "roach_transition"
    assert result.strategy == "roach_transition"


def test_enemy_expanded_does_not_abort_ling_timing():
    """Seeing / killing an expo must not leave the ling timing for roach eco."""
    switcher = make_switcher("ling_rush")
    scout = ScoutBlackboard(enemy_expanded=True, enemy_race="Protoss")
    kernel = TeacherKernel(switcher=switcher, scout=scout)
    world = WorldState(game_loop=1000, unit_counts={"DRONE": 14, "ZERGLING": 2})
    result = kernel.step(world)
    assert result.switched_to is None
    assert result.strategy == "ling_rush"


def test_enemy_expanded_blocks_hard_defense_roach_switch():
    switcher = make_switcher("ling_rush")
    scout = ScoutBlackboard(
        enemy_expanded=True,
        enemy_hard_defense=True,
        enemy_race="Protoss",
    )
    kernel = TeacherKernel(switcher=switcher, scout=scout)
    result = kernel.step(WorldState(game_loop=1000, unit_counts={"DRONE": 14}))
    assert result.switched_to is None
    assert result.strategy == "ling_rush"


def test_enemy_expanded_blocks_army_crushed_roach_switch():
    switcher = make_switcher("ling_rush")
    scout = ScoutBlackboard(
        enemy_expanded=True,
        army_crushed=True,
        timing_wave_sent=True,
        enemy_race="Protoss",
    )
    kernel = TeacherKernel(switcher=switcher, scout=scout)
    result = kernel.step(WorldState(game_loop=1000, unit_counts={"DRONE": 14}))
    assert result.switched_to is None
    assert result.strategy == "ling_rush"


def test_army_crushed_terran_switches_to_bane():
    switcher = make_switcher("ling_rush")
    scout = ScoutBlackboard(
        army_crushed=True,
        enemy_race="Terran",
        timing_wave_sent=True,
    )
    kernel = TeacherKernel(switcher=switcher, scout=scout)
    world = WorldState(game_loop=1000, unit_counts={"DRONE": 16})
    result = kernel.step(world)
    assert result.switched_to == "bane_transition"


def test_switch_cooldown_prevents_thrash():
    switcher = make_switcher("ling_rush")
    # Shorten cooldown for the test via active strategy field.
    switcher.strategies["ling_rush"].switch_cooldown_loops = 100
    scout = ScoutBlackboard(force_enemy_walled=True, enemy_race="Terran")
    kernel = TeacherKernel(switcher=switcher, scout=scout)

    world = WorldState(game_loop=10, unit_counts={"DRONE": 16})
    r1 = kernel.step(world)
    assert r1.switched_to == "bane_transition"

    # Force back to ling_rush and try again within cooldown window.
    switcher.force_switch("ling_rush", game_loop=10)
    scout.force_enemy_walled = True
    world2 = WorldState(game_loop=50, unit_counts={"DRONE": 16})
    r2 = kernel.step(world2)
    assert r2.switched_to is None
    assert r2.strategy == "ling_rush"

    world3 = WorldState(game_loop=200, unit_counts={"DRONE": 16})
    r3 = kernel.step(world3)
    assert r3.switched_to == "bane_transition"


def test_roach_strategy_expands_natural_before_warren():
    """1-base transition: natural Hatch before warren / extra gas."""
    switcher = make_switcher("roach_transition")
    kernel = TeacherKernel(switcher=switcher)
    world = WorldState(
        minerals=300,
        vespene=0,
        supply_left=10,
        unit_counts={"DRONE": 18, "QUEEN": 1},
        structure_counts={"HATCHERY": 1, "SPAWNINGPOOL": 1, "EXTRACTOR": 1},
        townhall_count=1,
        expansion_slots=8,
        game_loop=2000,
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
    )
    result = kernel.step(world)
    assert result.strategy == "roach_transition"
    assert result.macro is not None
    assert result.macro.command_type in (CommandType.BUILD, CommandType.EXPAND)
    assert result.macro.unit_type_id is not None
    assert result.macro.unit_type_id.name == "HATCHERY"


def test_roach_transition_continues_while_natural_pending():
    """Pending natural unlocks 2-base eco — do not idle waiting for Hatch ready."""
    switcher = make_switcher("roach_transition")
    kernel = TeacherKernel(switcher=switcher)
    world = WorldState(
        minerals=400,
        vespene=120,
        larva=4,
        supply_left=20,
        unit_counts={"DRONE": 18, "QUEEN": 1, "ZERGLING": 20},
        structure_counts={"HATCHERY": 1, "SPAWNINGPOOL": 1, "EXTRACTOR": 1},
        # In-game morphing Hatch (not a speculative walk-to-build latch).
        game_pending_counts={"HATCHERY": 1},
        pending_counts={"HATCHERY": 1},
        townhall_count=1,  # ready only; started = 2
        expansion_slots=8,
        game_loop=2000,
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
    )
    from src.teacher.goals import gaps_from_strategy

    gaps = gaps_from_strategy(world, switcher.strategies["roach_transition"].goals)
    assert any(g.unit == "ROACHWARREN" for g in gaps)
    result = kernel.step(world)
    assert result.economy_intent is not None
    assert result.economy_intent.primary_id == "saturate"
    # Still saturating drones — not stuck on expand wait.
    if result.macro is not None and result.macro.command_type == CommandType.TRAIN:
        assert result.macro.unit_type_id.name in ("DRONE", "QUEEN")


def test_roach_transition_never_trains_zerglings():
    """Low gas after warren → drones/wait, never ling fallback."""
    switcher = make_switcher("roach_transition")
    kernel = TeacherKernel(switcher=switcher)
    world = WorldState(
        minerals=400,
        vespene=0,
        larva=8,
        supply_left=30,
        unit_counts={"DRONE": 35, "QUEEN": 2, "ROACH": 2, "ZERGLING": 30},
        structure_counts={
            "HATCHERY": 2,
            "LAIR": 1,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
            "ROACHWARREN": 1,
        },
        townhall_count=2,
        expansion_slots=8,
        upgrades={"GLIALRECONSTITUTION"},
        game_loop=16,
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
    )
    result = kernel.step(world)
    if result.macro is not None and result.macro.command_type == CommandType.TRAIN:
        assert result.macro.unit_type_id.name != "ZERGLING"


def test_roach_transition_expands_when_minerals_banked():
    """1-base always expands natural; saturated 2-base + larva → Roaches."""
    switcher = make_switcher("roach_transition")
    kernel = TeacherKernel(switcher=switcher)
    one_base = dict(
        minerals=450,
        vespene=200,
        supply_left=20,
        unit_counts={"DRONE": 22, "QUEEN": 1, "ZERGLING": 20},
        structure_counts={
            "HATCHERY": 1,
            "LAIR": 1,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
            "ROACHWARREN": 1,
        },
        townhall_count=1,
        expansion_slots=8,
        enemy_expansion_slots=1,
        game_loop=3000,
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        enemy_army_counts={"STALKER": 4},
        upgrades={"GLIALRECONSTITUTION"},
        queen_max_energy=0.0,
    )
    # Natural is primary even with larva — eco before army on 1 base.
    with_larva = kernel.step(WorldState(**one_base, larva=30))
    assert with_larva.macro is not None
    assert with_larva.macro.command_type in (CommandType.BUILD, CommandType.EXPAND)
    assert with_larva.macro.unit_type_id.name == "HATCHERY"

    saturated = dict(
        minerals=450,
        vespene=200,
        supply_left=20,
        unit_counts={"DRONE": 35, "QUEEN": 2, "ROACH": 8},
        structure_counts={
            "HATCHERY": 2,
            "LAIR": 1,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
            "ROACHWARREN": 1,
        },
        townhall_count=2,
        expansion_slots=8,
        enemy_expansion_slots=1,
        game_loop=3000,
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        enemy_army_counts={"STALKER": 4},
        upgrades={"GLIALRECONSTITUTION"},
        queen_max_energy=0.0,
    )
    army = kernel.step(WorldState(**saturated, larva=30))
    assert army.macro is not None
    assert army.macro.command_type == CommandType.TRAIN
    assert army.macro.unit_type_id.name == "ROACH"


def test_roach_transition_expand_beats_inject_when_larva_empty():
    """Regression: Queen energy must not permanently block Hatch after transition."""
    from src.agent.commands import INJECT_ENERGY_COST

    switcher = make_switcher("roach_transition")
    kernel = TeacherKernel(switcher=switcher)
    world = WorldState(
        minerals=450,
        vespene=0,  # cannot produce Roaches
        supply_left=20,
        larva=0,
        unit_counts={"DRONE": 22, "QUEEN": 1, "ZERGLING": 10},
        structure_counts={
            "HATCHERY": 1,
            "LAIR": 1,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 2,
            "ROACHWARREN": 1,
        },
        townhall_count=1,
        expansion_slots=8,
        enemy_expansion_slots=1,
        upgrades={"GLIALRECONSTITUTION"},
        queen_max_energy=float(INJECT_ENERGY_COST) + 10.0,
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
    )
    result = kernel.step(world)
    assert result.macro is not None
    assert result.macro.command_type in (CommandType.BUILD, CommandType.EXPAND)
    assert result.macro.unit_type_id.name == "HATCHERY"


def test_roach_transition_drone_cap_scales_with_bases():
    """Do not keep training toward 80 drones on a single saturated hatch."""
    switcher = make_switcher("roach_transition")
    kernel = TeacherKernel(switcher=switcher)
    world = WorldState(
        minerals=2000,
        vespene=0,
        larva=10,
        supply_left=40,
        unit_counts={"DRONE": 22, "QUEEN": 1},
        structure_counts={
            "HATCHERY": 1,
            "LAIR": 1,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
            "ROACHWARREN": 1,
        },
        townhall_count=1,
        expansion_slots=8,
        enemy_expansion_slots=1,
        upgrades={"GLIALRECONSTITUTION"},
        queen_max_energy=0.0,
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
    )
    result = kernel.step(world)
    # Cap reached on 1 base → expand (or supply), never another drone.
    if result.macro is not None and result.macro.command_type == CommandType.TRAIN:
        assert result.macro.unit_type_id.name != "DRONE"


def test_roach_transition_trains_roaches_with_banked_resources():
    """Regression: 2k/1k + larva must TRAIN Roaches, not inject/expand forever."""
    switcher = make_switcher("roach_transition")
    kernel = TeacherKernel(switcher=switcher)
    world = WorldState(
        minerals=2000,
        vespene=1000,
        larva=30,
        supply_left=40,
        # At/above planner drone_cap so macro prefers army.
        unit_counts={"DRONE": 40, "QUEEN": 2, "ROACH": 8},
        structure_counts={
            "HATCHERY": 2,
            "LAIR": 1,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 2,
            "ROACHWARREN": 1,
        },
        townhall_count=2,
        expansion_slots=8,
        enemy_expansion_slots=2,
        queen_max_energy=50.0,  # inject would win if not larva-gated
        upgrades={"GLIALRECONSTITUTION"},
        enemy_army_counts={"STALKER": 8},
        game_loop=4000,
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
    )
    result = kernel.step(world)
    assert result.macro is not None
    assert result.macro.command_type == CommandType.TRAIN
    assert result.macro.unit_type_id.name == "ROACH"


def test_roach_transition_trains_second_queen_after_natural():
    switcher = make_switcher("roach_transition")
    kernel = TeacherKernel(switcher=switcher)
    world = WorldState(
        minerals=200,
        vespene=0,  # Roaches unaffordable — Queen gap must still fill
        larva=2,
        supply_left=10,
        unit_counts={"DRONE": 30, "QUEEN": 1, "ZERGLING": 12},
        structure_counts={
            "HATCHERY": 2,
            "LAIR": 1,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 2,
            "ROACHWARREN": 1,
        },
        townhall_count=2,
        upgrades={"GLIALRECONSTITUTION"},
        game_loop=4000,
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
    )
    result = kernel.step(world)
    assert result.macro is not None
    assert result.macro.command_type == CommandType.TRAIN
    assert result.macro.unit_type_id is not None
    assert result.macro.unit_type_id.name == "QUEEN"


def test_action_log_records_macro():
    switcher = make_switcher("ling_rush")
    kernel = TeacherKernel(switcher=switcher)
    world = WorldState(
        minerals=200,
        supply_left=8,
        unit_counts={"DRONE": 16},
        structure_counts={"HATCHERY": 1},
        game_loop=100,
    )
    result = kernel.step(world)
    assert result.macro_gap is not None
    assert len(kernel.action_log.entries) >= 1
    assert kernel.action_log.entries[-1].goal_id == result.macro_gap.goal_id
