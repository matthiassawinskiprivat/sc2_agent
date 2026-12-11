"""Dynamic Overlord count from larva / bank / next unit."""

from __future__ import annotations

from src.teacher.goals import Goal, GoalType, gaps_from_strategy
from src.teacher.modules.commands_from_gaps import command_from_macro_gap
from src.teacher.supply import (
    MAX_SUPPLY_CAP,
    infer_next_army_unit,
    overlord_cap_headroom,
    overlords_to_build,
)
from src.teacher.world_state import WorldState
from sc2.ids.unit_typeid import UnitTypeId


def test_infer_next_unit_from_tech():
    assert (
        infer_next_army_unit(WorldState(structure_counts={"ROACHWARREN": 1}))
        == "ROACH"
    )
    assert (
        infer_next_army_unit(WorldState(structure_counts={"SPAWNINGPOOL": 1}))
        == "ZERGLING"
    )
    assert infer_next_army_unit(WorldState()) == "DRONE"


def test_no_overlords_when_supply_covers_larva_dump():
    world = WorldState(
        minerals=400,
        vespene=100,
        larva=3,
        supply_left=20,
        structure_counts={"ROACHWARREN": 1, "SPAWNINGPOOL": 1},
    )
    assert overlords_to_build(world, min_left=4) == 0


def test_queues_multiple_overlords_ahead_of_roach_dump():
    """8 larva + Roach bank + low supply → several OLs, not a single trickle."""
    world = WorldState(
        minerals=2000,
        vespene=500,
        larva=8,
        supply_left=2,
        structure_counts={"ROACHWARREN": 1, "SPAWNINGPOOL": 1},
        pending_counts={},
    )
    n = overlords_to_build(world, min_left=4)
    assert n >= 2
    assert n <= 4


def test_counts_pending_overlords_toward_buffer():
    world = WorldState(
        minerals=2000,
        vespene=500,
        larva=8,
        supply_left=2,
        structure_counts={"ROACHWARREN": 1},
        pending_counts={"OVERLORD": 2},  # +16 supply incoming
    )
    # With 2 pending, may need fewer (or zero) new OLs than with none.
    with_pending = overlords_to_build(world, min_left=4)
    world_no = WorldState(
        minerals=2000,
        vespene=500,
        larva=8,
        supply_left=2,
        structure_counts={"ROACHWARREN": 1},
        pending_counts={},
    )
    without = overlords_to_build(world_no, min_left=4)
    assert with_pending < without


def test_supply_gap_deficit_matches_calculation():
    world = WorldState(
        minerals=1500,
        vespene=400,
        larva=8,
        supply_left=0,
        structure_counts={"ROACHWARREN": 1, "SPAWNINGPOOL": 1},
    )
    goals = [Goal(id="supply", type=GoalType.SUPPLY_BUFFER, min_left=4, priority=0)]
    gaps = gaps_from_strategy(world, goals)
    assert gaps
    assert gaps[0].kind == "SUPPLY"
    assert gaps[0].deficit == overlords_to_build(world, min_left=4)
    assert gaps[0].deficit >= 2


def test_supply_command_uses_deficit_count():
    world = WorldState(minerals=500, larva=3, supply_left=0)
    from src.teacher.goals import Gap

    gap = Gap(
        goal_id="supply",
        kind="SUPPLY",
        unit="OVERLORD",
        deficit=3,
        priority=0,
    )
    cmd = command_from_macro_gap(gap, world)
    assert cmd is not None
    assert cmd.unit_type_id == UnitTypeId.OVERLORD
    assert cmd.count == 3


def test_cannot_queue_overlords_without_minerals():
    world = WorldState(
        minerals=50,
        vespene=400,
        larva=8,
        supply_left=0,
        structure_counts={"ROACHWARREN": 1},
    )
    assert overlords_to_build(world, min_left=4) == 0


def test_no_overlords_when_supply_cap_at_200():
    """Once the SC2 supply ceiling is reached, stop training Overlords."""
    world = WorldState(
        minerals=2000,
        vespene=500,
        larva=8,
        supply_cap=MAX_SUPPLY_CAP,
        supply_left=40,
        supply_used=160,
        structure_counts={"ROACHWARREN": 1, "SPAWNINGPOOL": 1},
    )
    assert overlord_cap_headroom(world) == 0
    assert overlords_to_build(world, min_left=4) == 0
    goals = [Goal(id="supply", type=GoalType.SUPPLY_BUFFER, min_left=4, priority=0)]
    assert gaps_from_strategy(world, goals) == []


def test_no_overlords_when_pending_fills_cap():
    """Pending cocoons that will hit 200 also block new Overlords."""
    world = WorldState(
        minerals=2000,
        vespene=500,
        larva=8,
        supply_cap=184,  # +2×8 pending → 200
        supply_left=2,
        pending_counts={"OVERLORD": 2},
        structure_counts={"ROACHWARREN": 1},
    )
    assert overlord_cap_headroom(world) == 0
    assert overlords_to_build(world, min_left=4) == 0


def test_overlords_clamp_to_cap_headroom():
    """Near the ceiling, only queue OLs that still raise the cap."""
    world = WorldState(
        minerals=2000,
        vespene=500,
        larva=8,
        supply_cap=192,  # room for one more OL (+8 → 200)
        supply_left=0,
        pending_counts={},
        structure_counts={"ROACHWARREN": 1},
    )
    assert overlord_cap_headroom(world) == 1
    assert overlords_to_build(world, min_left=4) == 1


def _supply_blocked_contain_world(**overrides) -> WorldState:
    """Post-Glial contain state matching the Magannatha supply block."""
    base = dict(
        minerals=1195,
        vespene=664,
        larva=28,
        supply_used=169,
        supply_cap=170,
        supply_left=1,
        unit_counts={"DRONE": 73, "ROACH": 35, "QUEEN": 3, "OVERLORD": 18},
        structure_counts={
            "HATCHERY": 2,
            "LAIR": 1,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 6,
            "ROACHWARREN": 1,
        },
        pending_counts={"HATCHERY": 1},
        game_pending_counts={"HATCHERY": 1},
        townhall_count=3,
        upgrades={"GLIALRECONSTITUTION", "OVERLORDSPEED", "ZERGLINGMOVEMENTSPEED"},
        pending_upgrades=set(),
        mineral_bank_gas_latched=True,
        expansion_slots=8,
        game_loop=8400,
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
    )
    base.update(overrides)
    return WorldState(**base)


def test_needed_overlords_keep_macro_over_extra_extractor():
    """Supply-blocked bank: needed Overlords beat the extra-extractor override.

    Magannatha contain sat at 169/170 while Burrow was affordable. Extra gas
    replaced both the Overlord train and research, the extractor never started,
    and minerals climbed past 1500 until a Hatch finished.
    """
    from src.teacher.kernel import TeacherKernel
    from src.teacher.strategy import make_switcher

    world = _supply_blocked_contain_world()
    kernel = TeacherKernel(switcher=make_switcher("roach_contain"))
    result = kernel.step(world)
    assert result.macro_gap is not None
    assert result.macro_gap.kind == "SUPPLY"
    assert result.macro is not None
    assert result.macro.command_type.name == "TRAIN"
    assert result.macro.unit_type_id == UnitTypeId.OVERLORD
    assert int(result.macro.count or 0) >= 1


def test_extra_extractor_still_builds_when_supply_is_comfortable():
    """G14: with supply left for the next dump, the bank extractor still wins."""
    from src.teacher.kernel import TeacherKernel
    from src.teacher.strategy import make_switcher

    world = _supply_blocked_contain_world(
        minerals=1500,
        vespene=200,
        larva=4,
        supply_used=120,
        supply_cap=160,
        supply_left=40,
        unit_counts={"DRONE": 40, "QUEEN": 2, "ROACH": 25},
        structure_counts={
            "HATCHERY": 2,
            "LAIR": 1,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
            "ROACHWARREN": 1,
        },
        pending_counts={},
        game_pending_counts={},
        townhall_count=2,
    )
    kernel = TeacherKernel(switcher=make_switcher("roach_contain"))
    result = kernel.step(world)
    assert result.macro is not None
    assert result.macro.command_type.name == "BUILD"
    assert result.macro.unit_type_id.name == "EXTRACTOR"


def test_have_overlord_gap_stops_at_supply_cap():
    """Fixed HAVE Overlord goals must not keep training past the 200 cap."""
    world = WorldState(
        minerals=2000,
        larva=4,
        supply_cap=MAX_SUPPLY_CAP,
        supply_left=50,
        unit_counts={"OVERLORD": 10},
    )
    goals = [
        Goal(
            id="more_ols",
            type=GoalType.HAVE,
            unit="OVERLORD",
            count=20,
            priority=5,
        )
    ]
    assert gaps_from_strategy(world, goals) == []
