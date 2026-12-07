"""Baneling transition: Nest before army; inject is standing."""

from src.agent.commands import CommandType, INJECT_ENERGY_COST
from src.teacher.goals import gaps_from_strategy
from src.teacher.kernel import TeacherKernel
from src.teacher.priority import select_gaps
from src.teacher.strategy import load_strategies, make_switcher
from src.teacher.world_state import WorldState


def test_baneling_nest_beats_army_compose():
    """Regression: nest and army shared prio 14 → army won alphabetically."""
    goals = load_strategies()["bane_transition"].goals
    world = WorldState(
        minerals=200,
        vespene=100,
        larva=10,
        supply_left=20,
        unit_counts={"DRONE": 19, "QUEEN": 1, "ZERGLING": 20},
        structure_counts={
            "HATCHERY": 1,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
        },
        townhall_count=1,
        queen_max_energy=0.0,
    )
    gaps = gaps_from_strategy(world, goals)
    sel = select_gaps(gaps)
    assert sel.macro is not None
    assert sel.macro.kind == "BUILD"
    assert sel.macro.unit == "BANELINGNEST"


def test_bane_inject_is_standing_not_macro():
    goals = load_strategies()["bane_transition"].goals
    world = WorldState(
        minerals=50,
        vespene=0,
        larva=0,
        supply_left=10,
        unit_counts={"DRONE": 16, "QUEEN": 1, "ZERGLING": 12},
        structure_counts={
            "HATCHERY": 1,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
            "BANELINGNEST": 1,
        },
        townhall_count=1,
        queen_max_energy=float(INJECT_ENERGY_COST) + 5.0,
        expansion_slots=0,
    )
    gaps = gaps_from_strategy(world, goals)
    sel = select_gaps(gaps)
    assert any(g.kind == "INJECT" for g in sel.standing)
    assert sel.macro is None or sel.macro.kind != "INJECT"


def test_kernel_emits_standing_inject_on_bane():
    switcher = make_switcher("bane_transition")
    kernel = TeacherKernel(switcher=switcher)
    world = WorldState(
        minerals=50,
        vespene=50,
        larva=0,
        supply_left=10,
        unit_counts={"DRONE": 16, "QUEEN": 1, "ZERGLING": 12},
        structure_counts={
            "HATCHERY": 1,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
            "BANELINGNEST": 1,
        },
        townhall_count=1,
        queen_max_energy=float(INJECT_ENERGY_COST) + 5.0,
        expansion_slots=0,
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
    )
    result = kernel.step(world)
    assert any(c.command_type == CommandType.INJECT for c in result.standing)
