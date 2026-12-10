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
    world = WorldState(
        supply_left=0,
        minerals=300,
        larva=3,
        unit_counts={"DRONE": 16},
        structure_counts={"SPAWNINGPOOL": 1},
    )
    goals = [Goal(id="supply", type=GoalType.SUPPLY_BUFFER, min_left=2, priority=0)]
    gaps = gaps_from_strategy(world, goals)
    assert gaps[0].kind == "SUPPLY"
    assert gaps[0].unit == "OVERLORD"
    assert gaps[0].deficit >= 1


def test_priority_prefers_supply_over_lings():
    world = WorldState(
        supply_left=0,
        minerals=400,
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
    assert "bane_transition" in strategies
    assert any(g.unit == "SPAWNINGPOOL" for g in strategies["ling_rush"].goals)
    assert any(g.unit == "BANELINGNEST" for g in strategies["bane_transition"].goals)
    roach_army = next(
        g
        for g in strategies["roach_transition"].goals
        if g.type.name == "COMPOSE"
    )
    assert roach_army.units == ("ROACH",)
    assert "ZERGLING" not in roach_army.units
    assert not any(
        "ZERGLING" in (g.units or ())
        for g in strategies["roach_transition"].goals
        if g.type.name == "COMPOSE"
    )
    assert any(g.unit == "LAIR" for g in strategies["roach_transition"].goals)
    assert any(
        g.type.name == "RESEARCH" and g.upgrade == "GLIALRECONSTITUTION"
        for g in strategies["roach_transition"].goals
    )
    # Opening gas first; 2nd on mineral bank > 500 (general rule; no third gas).
    extractor_goals = [
        g
        for g in strategies["roach_transition"].goals
        if g.unit == "EXTRACTOR"
    ]
    assert extractor_goals
    assert max(int(g.count) for g in extractor_goals) == 2
    second = next(g for g in extractor_goals if int(g.count) == 2)
    assert second.when.get("minerals_gte") == 501
    lair = next(g for g in strategies["roach_transition"].goals if g.unit == "LAIR")
    assert lair.after.get("ready", {}).get("ROACH") == 20
    burrow = next(
        g
        for g in strategies["roach_transition"].goals
        if g.upgrade == "BURROW"
    )
    assert burrow.after.get("ready", {}).get("LAIR") == 1
    assert burrow.after.get("ready", {}).get("ROACH") is None
    gas_goals = [
        g
        for g in strategies["roach_transition"].goals
        if g.type.name == "MINE_GAS"
    ]
    # Gas quota is owned by economy_planner; YAML only keeps a placeholder.
    assert gas_goals
    assert any(
        g.type.name == "COMPOSE" and "BANELING" in g.units
        for g in strategies["bane_transition"].goals
    )
    # Drone saturation is planner-owned for roach_transition (no YAML DRONE goals).
    assert not any(
        g.unit == "DRONE" for g in strategies["roach_transition"].goals
    )
    assert any(g.unit == "DRONE" and g.count == 20 for g in strategies["bane_transition"].goals)
    assert any(
        g.type.name == "EXPAND_MAP" for g in strategies["roach_transition"].goals
    )
    assert any(
        g.unit == "QUEEN" and g.count_from == "HATCHERY"
        for g in strategies["roach_transition"].goals
    )
    assert any(
        g.type.name == "EXPAND_MAP" for g in strategies["bane_transition"].goals
    )
    assert any(
        g.unit == "QUEEN" and g.count_from == "HATCHERY"
        for g in strategies["bane_transition"].goals
    )


def test_compose_picks_baneling_vs_marines():
    from src.teacher.goals import Goal, GoalType, gaps_from_strategy

    world = WorldState(
        minerals=200,
        vespene=100,
        larva=3,
        supply_left=20,
        unit_counts={"ZERGLING": 20, "DRONE": 19},
        structure_counts={"SPAWNINGPOOL": 1, "BANELINGNEST": 1, "HATCHERY": 1},
        enemy_army_counts={"MARINE": 8, "MARAUDER": 2},
        upgrades={"CENTRIFICALHOOKS"},  # L40: morph free after Hooks
    )
    goals = [
        Goal(
            id="army",
            type=GoalType.COMPOSE,
            units=("BANELING", "ZERGLING"),
            priority=29,
        )
    ]
    gaps = gaps_from_strategy(world, goals)
    assert len(gaps) == 1
    assert gaps[0].unit == "BANELING"
    assert gaps[0].kind == "MORPH"


def test_compose_picks_ling_vs_marauders():
    world = WorldState(
        minerals=200,
        vespene=100,
        larva=3,
        supply_left=20,
        unit_counts={"ZERGLING": 10, "DRONE": 19},
        structure_counts={"SPAWNINGPOOL": 1, "BANELINGNEST": 1, "HATCHERY": 1},
        enemy_army_counts={"MARAUDER": 6},
    )
    goals = [
        Goal(
            id="army",
            type=GoalType.COMPOSE,
            units=("BANELING", "ZERGLING"),
            priority=29,
        )
    ]
    gaps = gaps_from_strategy(world, goals)
    assert gaps[0].unit == "ZERGLING"


def test_compose_picks_roach_vs_stalkers():
    world = WorldState(
        minerals=300,
        vespene=100,
        larva=4,
        supply_left=20,
        unit_counts={"ZERGLING": 12, "DRONE": 19},
        structure_counts={"SPAWNINGPOOL": 1, "ROACHWARREN": 1, "HATCHERY": 1},
        enemy_army_counts={"STALKER": 5, "ZEALOT": 2},
    )
    goals = [
        Goal(
            id="army",
            type=GoalType.COMPOSE,
            units=("ROACH",),
            priority=29,
        )
    ]
    gaps = gaps_from_strategy(world, goals)
    assert gaps[0].unit == "ROACH"
    assert gaps[0].kind == "TRAIN"


def test_roach_transition_never_queues_lings_when_roaches_affordable():
    """After the switch, compose must not fall back to Zerglings."""
    switcher = make_switcher("roach_transition")
    world = WorldState(
        minerals=400,
        vespene=100,
        larva=5,
        supply_left=30,
        unit_counts={"DRONE": 19, "QUEEN": 1, "ZERGLING": 20},
        structure_counts={
            "HATCHERY": 1,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
            "ROACHWARREN": 1,
            "LAIR": 1,
        },
        enemy_army_counts={"ZEALOT": 6},  # lings would score well — still ban them
        game_loop=5000,
        upgrades={"GLIALRECONSTITUTION"},  # glial done so army can be macro
    )
    from src.teacher.goals import gaps_from_strategy
    from src.teacher.priority import select_gaps

    gaps = gaps_from_strategy(world, switcher.strategies["roach_transition"].goals)
    army_gaps = [g for g in gaps if g.goal_id == "army"]
    assert army_gaps
    assert army_gaps[0].unit == "ROACH"
    assert all(g.unit != "ZERGLING" for g in gaps if g.kind in ("TRAIN", "MORPH"))
    sel = select_gaps(gaps)
    # Expand/queen may win on priority; if army is macro it must be Roach.
    if sel.macro is not None and sel.macro.goal_id == "army":
        assert sel.macro.unit == "ROACH"


def test_ling_rush_early_game_gap_is_extractor():
    switcher = make_switcher("ling_rush")
    world = WorldState(
        minerals=80,
        supply_left=2,
        unit_counts={"DRONE": 12, "OVERLORD": 1},
        structure_counts={"HATCHERY": 1},
        larva=2,
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
    )
    gaps = gaps_from_strategy(world, switcher.active.goals)
    units = {g.unit for g in gaps if g.unit}
    assert "EXTRACTOR" in units
    assert "DRONE" not in units
    assert "OVERLORD" not in units
    assert "SPAWNINGPOOL" not in units
