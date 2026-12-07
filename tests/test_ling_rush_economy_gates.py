"""Ling rush: drones/queen after speed beat infinite Ling compose."""

from src.teacher.goals import gaps_from_strategy
from src.teacher.priority import select_gaps
from src.teacher.strategy import load_strategies
from src.teacher.world_state import WorldState


def test_drones_rebuild_only_after_timing_wave():
    goals = load_strategies()["ling_rush"].goals
    # Before 12 lings: army still wins (do not delay the timing).
    early = WorldState(
        minerals=100,
        larva=10,
        supply_left=20,
        unit_counts={"DRONE": 9, "ZERGLING": 8, "OVERLORD": 2},
        structure_counts={"HATCHERY": 1, "SPAWNINGPOOL": 1, "EXTRACTOR": 1},
        pending_upgrades={"ZERGLINGMOVEMENTSPEED"},
        townhall_count=1,
    )
    sel_early = select_gaps(gaps_from_strategy(early, goals))
    assert sel_early.macro is not None
    assert sel_early.macro.unit == "ZERGLING"

    # After 12 lings: rebuild drones before infinite flood.
    late = WorldState(
        minerals=100,
        larva=10,
        supply_left=20,
        unit_counts={"DRONE": 9, "ZERGLING": 20, "OVERLORD": 2},
        structure_counts={"HATCHERY": 1, "SPAWNINGPOOL": 1, "EXTRACTOR": 1},
        pending_upgrades={"ZERGLINGMOVEMENTSPEED"},
        townhall_count=1,
    )
    sel_late = select_gaps(gaps_from_strategy(late, goals))
    assert sel_late.macro is not None
    assert sel_late.macro.unit == "DRONE"


def test_queen_after_six_lings_beats_army():
    goals = load_strategies()["ling_rush"].goals
    world = WorldState(
        minerals=200,
        larva=3,
        supply_left=10,
        unit_counts={"DRONE": 14, "ZERGLING": 12, "OVERLORD": 2},
        structure_counts={"HATCHERY": 1, "SPAWNINGPOOL": 1, "EXTRACTOR": 1},
        pending_upgrades={"ZERGLINGMOVEMENTSPEED"},
        townhall_count=1,
    )
    gaps = gaps_from_strategy(world, goals)
    sel = select_gaps(gaps)
    assert sel.macro is not None
    assert sel.macro.unit == "QUEEN"


def test_ling_rush_skips_drone_goals_when_enemy_expanded():
    """L5 FE: flood Lings (Queens/expand OK) — do not rebuild/saturate drones."""
    goals = load_strategies()["ling_rush"].goals
    world = WorldState(
        minerals=400,
        larva=10,
        supply_left=20,
        unit_counts={"DRONE": 9, "ZERGLING": 20, "OVERLORD": 2, "QUEEN": 1},
        structure_counts={"HATCHERY": 1, "SPAWNINGPOOL": 1, "EXTRACTOR": 1},
        pending_upgrades={"ZERGLINGMOVEMENTSPEED"},
        townhall_count=1,
        enemy_expanded=True,
    )
    sel = select_gaps(gaps_from_strategy(world, goals))
    assert sel.macro is not None
    assert sel.macro.unit == "ZERGLING"
    assert sel.macro.unit != "DRONE"


def test_world_meets_enemy_expanded_gate():
    world = WorldState(enemy_expanded=True)
    assert world.meets({"enemy_expanded": True})
    assert not world.meets({"enemy_expanded": False})
    world_clear = WorldState(enemy_expanded=False)
    assert world_clear.meets({"enemy_expanded": False})
    assert not world_clear.meets({"enemy_expanded": True})
