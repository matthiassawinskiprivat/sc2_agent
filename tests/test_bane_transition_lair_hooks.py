"""bane_transition: Lair + Centrifugal Hooks gaps after nest / lair ready."""

from src.teacher.goals import gaps_from_strategy
from src.teacher.strategy import load_strategies
from src.teacher.world_state import WorldState


def _base_world(**kwargs):
    defaults = dict(
        minerals=400,
        vespene=200,
        larva=10,
        supply_left=20,
        unit_counts={"DRONE": 19, "QUEEN": 1, "ZERGLING": 12},
        structure_counts={
            "HATCHERY": 1,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 2,
            "BANELINGNEST": 1,
        },
        townhall_count=1,
        queen_max_energy=0.0,
        expansion_slots=0,
    )
    defaults.update(kwargs)
    return WorldState(**defaults)


def test_bane_transition_emits_lair_gap_when_nest_ready():
    goals = load_strategies()["bane_transition"].goals
    world = _base_world()
    gaps = gaps_from_strategy(world, goals)
    lair = [g for g in gaps if g.kind == "BUILD" and g.unit == "LAIR"]
    assert lair, "expected LAIR have-gap after Baneling Nest is ready"
    assert lair[0].deficit >= 1


def test_bane_transition_emits_centrificalhooks_when_lair_ready():
    goals = load_strategies()["bane_transition"].goals
    world = _base_world(
        structure_counts={
            "HATCHERY": 0,
            "LAIR": 1,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 2,
            "BANELINGNEST": 1,
        },
        townhall_count=1,
    )
    gaps = gaps_from_strategy(world, goals)
    research = [
        g
        for g in gaps
        if g.kind == "RESEARCH" and g.upgrade == "CENTRIFICALHOOKS"
    ]
    assert research, "expected CENTRIFICALHOOKS research gap with ready Lair"
    # Lair already present — no further LAIR build gap.
    assert not any(g.unit == "LAIR" for g in gaps if g.kind == "BUILD")
