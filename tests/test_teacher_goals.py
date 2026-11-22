"""GapPlanner / Have-rebuild / priority selection — no SC2 process."""

from src.teacher.goals import Goal, GoalType, gaps_from_strategy
from src.teacher.priority import select_gaps
from src.teacher.strategy import load_strategies, make_switcher
from src.teacher.world_state import WorldState


def test_have_pool_gap_when_missing():
    world = WorldState(
        unit_counts={"DRONE": 16},
        structure_counts={},
        supply_left=8,
    )
    goals = [
        Goal(
            id="pool",
            type=GoalType.HAVE,
            unit="SPAWNINGPOOL",
            count=1,
            after={"ready": {"DRONE": 14}},
            priority=15,
        )
    ]
    gaps = gaps_from_strategy(world, goals)
    assert len(gaps) == 1
    assert gaps[0].kind == "BUILD"
    assert gaps[0].unit == "SPAWNINGPOOL"
    assert gaps[0].deficit == 1


def test_have_pool_no_gap_when_ready_or_pending():
    goals = [
        Goal(id="pool", type=GoalType.HAVE, unit="SPAWNINGPOOL", count=1, priority=15)
    ]
    ready = WorldState(structure_counts={"SPAWNINGPOOL": 1})
    assert gaps_from_strategy(ready, goals) == []

    pending = WorldState(pending_counts={"SPAWNINGPOOL": 1})
    assert gaps_from_strategy(pending, goals) == []


def test_rebuild_pool_after_destroyed():
    """Have() is a stock goal — destroyed pool reopens the BUILD gap."""
    goals = [
        Goal(id="pool", type=GoalType.HAVE, unit="SPAWNINGPOOL", count=1, priority=15)
    ]
    with_pool = WorldState(structure_counts={"SPAWNINGPOOL": 1})
    assert gaps_from_strategy(with_pool, goals) == []

    destroyed = WorldState(structure_counts={})
    gaps = gaps_from_strategy(destroyed, goals)
    assert len(gaps) == 1
    assert gaps[0].kind == "BUILD"
    assert gaps[0].unit == "SPAWNINGPOOL"


def test_after_blocks_until_prereq():
    world = WorldState(unit_counts={"DRONE": 10})
    goals = [
        Goal(
            id="pool",
            type=GoalType.HAVE,
            unit="SPAWNINGPOOL",
            count=1,
            after={"ready": {"DRONE": 14}},
            priority=15,
        )
    ]
    assert gaps_from_strategy(world, goals) == []


def test_supply_buffer_gap():
    world = WorldState(supply_left=0, unit_counts={"DRONE": 16})
    goals = [Goal(id="supply", type=GoalType.SUPPLY_BUFFER, min_left=2, priority=0)]
    gaps = gaps_from_strategy(world, goals)
    assert gaps[0].kind == "SUPPLY"
    assert gaps[0].unit == "OVERLORD"


def test_priority_prefers_supply_over_lings():
    world = WorldState(
        supply_left=0,
        unit_counts={"DRONE": 16},
        structure_counts={"SPAWNINGPOOL": 1},
        larva=3,
    )
    goals = [
        Goal(id="supply", type=GoalType.SUPPLY_BUFFER, min_left=2, priority=0),
        Goal(
            id="lings",
            type=GoalType.HAVE,
            unit="ZERGLING",
            count=12,
            after={"ready": {"SPAWNINGPOOL": 1}},
            priority=30,
        ),
        Goal(id="mine", type=GoalType.MINE_ALL, priority=80),
    ]
    gaps = gaps_from_strategy(world, goals)
    sel = select_gaps(gaps)
    assert sel.macro is not None
    assert sel.macro.kind == "SUPPLY"
    assert any(g.kind == "MINE" for g in sel.standing)


def test_ling_rush_yaml_loads():
    strategies = load_strategies()
    assert "ling_rush" in strategies
    assert "roach_transition" in strategies
    assert any(g.unit == "SPAWNINGPOOL" for g in strategies["ling_rush"].goals)


def test_ling_rush_early_game_gap_is_drones_or_pool():
    switcher = make_switcher("ling_rush")
    world = WorldState(
        minerals=50,
        supply_left=4,
        unit_counts={"DRONE": 12, "OVERLORD": 1},
        structure_counts={"HATCHERY": 1},
        larva=2,
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
    )
    gaps = gaps_from_strategy(world, switcher.active.goals)
    kinds = {g.kind for g in gaps}
    assert "TRAIN" in kinds or "BUILD" in kinds
    units = {g.unit for g in gaps if g.unit}
    assert "DRONE" in units or "SPAWNINGPOOL" in units or "OVERLORD" in units
