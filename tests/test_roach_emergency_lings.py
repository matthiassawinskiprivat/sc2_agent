"""L58: emergency Zerglings when a Roach strategy is raided before Roaches exist."""

from __future__ import annotations

from src.teacher.economy_planner import roach_defense_needs_emergency_lings
from src.teacher.world_state import WorldState


def _world(**kwargs) -> WorldState:
    defaults = dict(
        minerals=120,
        vespene=0,
        larva=4,
        supply_left=12,
        unit_counts={"DRONE": 20, "QUEEN": 1},
        structure_counts={
            "HATCHERY": 2,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
        },
        townhall_count=2,
        under_threat=True,
    )
    defaults.update(kwargs)
    return WorldState(**defaults)


def test_roach_raid_trains_emergency_lings_before_warren():
    world = _world()
    assert roach_defense_needs_emergency_lings(world, "roach_transition")
    assert roach_defense_needs_emergency_lings(world, "roach_contain")
    assert not roach_defense_needs_emergency_lings(world, "ling_rush")
    world.under_threat = False
    assert not roach_defense_needs_emergency_lings(world, "roach_transition")


def test_roach_raid_prefers_affordable_roaches():
    world = _world(
        minerals=150,
        vespene=50,
        structure_counts={
            "HATCHERY": 2,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
            "ROACHWARREN": 1,
        },
    )
    assert not roach_defense_needs_emergency_lings(world, "roach_transition")
    world.vespene = 10
    assert roach_defense_needs_emergency_lings(world, "roach_transition")


def test_roach_raid_stops_emergency_lings_at_floor():
    world = _world(unit_counts={"DRONE": 20, "QUEEN": 1, "ZERGLING": 8})
    assert not roach_defense_needs_emergency_lings(world, "roach_transition")
    world.unit_counts = {"DRONE": 20, "QUEEN": 1, "ROACH": 4}
    assert not roach_defense_needs_emergency_lings(world, "roach_transition")
    world.unit_counts = {"DRONE": 16, "QUEEN": 1}
    world.minerals = 40
    assert not roach_defense_needs_emergency_lings(world, "roach_transition")
