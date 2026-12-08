"""Ling-rush build-order gaps: extractor → pool → speed → lings (no early drones)."""

from src.agent.commands import CommandType
from src.teacher.goals import gaps_from_strategy
from src.teacher.priority import select_gaps
from src.teacher.strategy import make_switcher
from src.teacher.world_state import WorldState


def _ling_goals():
    return make_switcher("ling_rush").active.goals


def test_early_game_builds_extractor_not_drones():
    """Opening minerals go to gas — do not train drones before the rush."""
    world = WorldState(
        minerals=80,
        supply_left=2,
        supply_cap=14,
        unit_counts={"DRONE": 12, "OVERLORD": 1},
        structure_counts={"HATCHERY": 1},
        larva=3,
    )
    gaps = gaps_from_strategy(world, _ling_goals())
    sel = select_gaps(gaps)
    assert sel.macro is not None
    assert sel.macro.kind == "BUILD"
    assert sel.macro.unit == "EXTRACTOR"
    assert not any(g.unit == "DRONE" and g.kind == "TRAIN" for g in gaps)


def test_no_extractor_before_75_minerals():
    world = WorldState(
        minerals=50,
        supply_left=2,
        unit_counts={"DRONE": 12, "OVERLORD": 1},
        structure_counts={"HATCHERY": 1},
        larva=3,
    )
    gaps = gaps_from_strategy(world, _ling_goals())
    assert not any(g.unit == "EXTRACTOR" for g in gaps)


def test_pool_after_extractor_pending():
    world = WorldState(
        minerals=200,
        supply_left=0,
        unit_counts={"DRONE": 12, "OVERLORD": 1},
        structure_counts={"HATCHERY": 1},
        pending_counts={"EXTRACTOR": 1},
        larva=2,
    )
    gaps = gaps_from_strategy(world, _ling_goals())
    assert any(g.unit == "SPAWNINGPOOL" and g.kind == "BUILD" for g in gaps)


def test_pool_macro_beats_extractor_once_extractor_pending():
    world = WorldState(
        minerals=150,
        supply_left=0,
        unit_counts={"DRONE": 12, "OVERLORD": 1},
        pending_counts={"EXTRACTOR": 1},
        structure_counts={"HATCHERY": 1},
        larva=0,
    )
    gaps = gaps_from_strategy(world, _ling_goals())
    sel = select_gaps(gaps)
    assert sel.macro is not None
    assert sel.macro.kind == "BUILD"
    assert sel.macro.unit == "SPAWNINGPOOL"


def test_gas_workers_after_extractor_ready():
    world = WorldState(
        minerals=50,
        vespene=0,
        supply_left=0,
        unit_counts={"DRONE": 12, "OVERLORD": 1},
        structure_counts={"HATCHERY": 1, "EXTRACTOR": 1, "SPAWNINGPOOL": 1},
        larva=1,
    )
    gaps = gaps_from_strategy(world, _ling_goals())
    gas = [g for g in gaps if g.kind == "MINE_GAS"]
    assert gas
    goals = {g.id: g for g in _ling_goals()}
    active = [g for g in gas if goals[g.goal_id].worker_count == 3]
    assert len(active) == 1


def test_speed_when_gas_banked():
    world = WorldState(
        minerals=100,
        vespene=100,
        supply_left=4,
        unit_counts={"DRONE": 12, "OVERLORD": 1},
        structure_counts={"HATCHERY": 1, "EXTRACTOR": 1, "SPAWNINGPOOL": 1},
        larva=2,
    )
    gaps = gaps_from_strategy(world, _ling_goals())
    assert any(
        g.kind == "RESEARCH" and g.upgrade == "ZERGLINGMOVEMENTSPEED" for g in gaps
    )


def test_no_overlord_before_pool_started():
    world = WorldState(
        minerals=200,
        supply_left=0,
        unit_counts={"DRONE": 12, "OVERLORD": 1},
        structure_counts={"HATCHERY": 1},
        pending_counts={"EXTRACTOR": 1},
        larva=2,
    )
    gaps = gaps_from_strategy(world, _ling_goals())
    # Pool is the macro; second OL waits until pool is at least started.
    assert not any(g.unit == "OVERLORD" for g in gaps)


def test_first_overlord_as_soon_as_pool_started():
    world = WorldState(
        minerals=100,
        supply_left=0,
        unit_counts={"DRONE": 12, "OVERLORD": 1},
        structure_counts={"HATCHERY": 1, "EXTRACTOR": 1},
        pending_counts={"SPAWNINGPOOL": 1},
        larva=2,
    )
    gaps = gaps_from_strategy(world, _ling_goals())
    sel = select_gaps(gaps)
    assert sel.macro is not None
    assert sel.macro.unit == "OVERLORD"


def test_after_pool_macro_is_lings_or_supply_not_drones():
    world = WorldState(
        minerals=100,
        vespene=0,
        supply_left=8,
        unit_counts={"DRONE": 12, "OVERLORD": 2},
        structure_counts={"HATCHERY": 1, "EXTRACTOR": 1, "SPAWNINGPOOL": 1},
        larva=3,
    )
    gaps = gaps_from_strategy(world, _ling_goals())
    sel = select_gaps(gaps)
    assert sel.macro is not None
    assert sel.macro.unit in ("ZERGLING", "OVERLORD")
    assert sel.macro.unit != "DRONE"


def test_attack_standing_at_six_lings():
    world = WorldState(
        minerals=50,
        supply_left=10,
        unit_counts={"DRONE": 12, "OVERLORD": 2, "ZERGLING": 6},
        structure_counts={"HATCHERY": 1, "EXTRACTOR": 1, "SPAWNINGPOOL": 1},
        larva=1,
        upgrades={"ZERGLINGMOVEMENTSPEED"},
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
    )
    gaps = gaps_from_strategy(world, _ling_goals())
    assert any(g.kind == "ATTACK" for g in gaps)


def test_timing_attack_waits_for_six_lings_but_early_dive_is_open():
    """Speed+6 unlocks the timed wave; early_expo_scout also needs ≥6 (L32)."""
    world = WorldState(
        minerals=50,
        supply_left=10,
        unit_counts={"DRONE": 12, "OVERLORD": 2, "ZERGLING": 5},
        structure_counts={"HATCHERY": 1, "EXTRACTOR": 1, "SPAWNINGPOOL": 1},
        larva=1,
        upgrades={"ZERGLINGMOVEMENTSPEED"},
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
    )
    gaps = gaps_from_strategy(world, _ling_goals())
    # 5 lings: neither early scout nor timed wave yet.
    assert not any(g.goal_id == "early_expo_scout" and g.kind == "ATTACK" for g in gaps)
    assert not any(g.goal_id == "attack" for g in gaps)

    world6 = WorldState(
        minerals=50,
        supply_left=10,
        unit_counts={"DRONE": 12, "OVERLORD": 2, "ZERGLING": 6},
        structure_counts={"HATCHERY": 1, "EXTRACTOR": 1, "SPAWNINGPOOL": 1},
        larva=1,
        upgrades={"ZERGLINGMOVEMENTSPEED"},
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
    )
    gaps6 = gaps_from_strategy(world6, _ling_goals())
    assert any(g.goal_id == "early_expo_scout" and g.kind == "ATTACK" for g in gaps6)
    assert any(g.goal_id == "attack" for g in gaps6)


def test_drones_saturate_only_after_speed_started():
    world = WorldState(
        minerals=400,
        vespene=50,
        supply_left=20,
        unit_counts={"DRONE": 12, "OVERLORD": 3, "ZERGLING": 20},
        structure_counts={"HATCHERY": 1, "EXTRACTOR": 1, "SPAWNINGPOOL": 1},
        pending_upgrades={"ZERGLINGMOVEMENTSPEED"},
        larva=2,
    )
    gaps = gaps_from_strategy(world, _ling_goals())
    assert any(g.unit == "DRONE" and g.kind == "TRAIN" for g in gaps)


def test_early_expo_scout_opens_with_six_lings():
    """L32: ATTACK gate on the enemy main opens at ≥6 Lings (not the first egg)."""
    world_few = WorldState(
        minerals=50,
        supply_left=10,
        unit_counts={"DRONE": 12, "OVERLORD": 2, "ZERGLING": 2},
        structure_counts={"HATCHERY": 1, "EXTRACTOR": 1, "SPAWNINGPOOL": 1},
        larva=1,
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        enemy_natural=(90.0, 70.0),
    )
    gaps_few = gaps_from_strategy(world_few, _ling_goals())
    assert not any(
        g.goal_id == "early_expo_scout" and g.kind == "ATTACK" for g in gaps_few
    )

    world = WorldState(
        minerals=50,
        supply_left=10,
        unit_counts={"DRONE": 12, "OVERLORD": 2, "ZERGLING": 6},
        structure_counts={"HATCHERY": 1, "EXTRACTOR": 1, "SPAWNINGPOOL": 1},
        larva=1,
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        enemy_natural=(90.0, 70.0),
    )
    gaps = gaps_from_strategy(world, _ling_goals())
    assert any(g.goal_id == "early_expo_scout" and g.kind == "ATTACK" for g in gaps)
