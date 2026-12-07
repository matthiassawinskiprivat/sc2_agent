"""Ling-rush must NOT build Baneling Nest / dual-gas before the timing."""

from sc2.ids.upgrade_id import UpgradeId

from src.teacher.goals import gaps_from_strategy
from src.teacher.priority import select_gaps
from src.teacher.strategy import load_strategies
from src.teacher.world_state import WorldState


def test_ling_rush_no_nest_or_dual_gas_during_timing():
    """After speed with <100 lings: army/drones — not nest or 2nd gas."""
    goals = load_strategies()["ling_rush"].goals
    world = WorldState(
        minerals=200,
        vespene=100,
        larva=8,
        supply_left=20,
        unit_counts={
            "DRONE": 14,
            "ZERGLING": 20,
            "QUEEN": 1,
            "OVERLORD": 3,
        },
        structure_counts={
            "HATCHERY": 1,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
        },
        upgrades={UpgradeId.ZERGLINGMOVEMENTSPEED.name},
        townhall_count=1,
        queen_max_energy=0.0,
    )
    gaps = gaps_from_strategy(world, goals)
    units = {g.unit for g in gaps if g.unit}
    assert "BANELINGNEST" not in units
    assert "EXTRACTOR" not in {
        g.unit for g in gaps if g.kind == "BUILD" and g.goal_id == "extractors_dual_home"
    }
    # Dual-gas BUILD gap must stay closed (need ZERGLING:100).
    dual = [g for g in gaps if g.goal_id == "extractors_dual_home"]
    assert dual == []


def test_ling_rush_dual_gas_opens_at_100_lings():
    goals = load_strategies()["ling_rush"].goals
    world = WorldState(
        minerals=200,
        vespene=50,
        larva=3,
        supply_left=10,
        unit_counts={
            "DRONE": 16,
            "ZERGLING": 100,
            "QUEEN": 1,
            "OVERLORD": 5,
        },
        structure_counts={
            "HATCHERY": 1,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
        },
        upgrades={UpgradeId.ZERGLINGMOVEMENTSPEED.name},
        townhall_count=1,
        queen_max_energy=0.0,
    )
    gaps = gaps_from_strategy(world, goals)
    sel = select_gaps(gaps)
    assert sel.macro is not None
    # Nest is gone from ling_rush; dual gas or warren should win over army.
    assert sel.macro.unit in ("EXTRACTOR", "ROACHWARREN")
