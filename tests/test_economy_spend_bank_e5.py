"""E5: spend floating minerals on army / expand for larva; leave tech reserve."""

from src.teacher.economy_planner import (
    MacroPreference,
    active_primary_lookahead,
    minerals_for_army_spend,
    plan_economy,
    tech_mineral_reserve,
)
from src.teacher.goals import gaps_from_strategy
from src.teacher.milestones import BANE_TRANSITION_PIPELINE
from src.teacher.priority import select_gaps
from src.teacher.strategy import load_strategies
from src.teacher.world_state import WorldState


def test_expand_map_yields_to_lings_when_larva_available():
    """Live bug: expand_map priority 12 starved compose while larva sat."""
    goals = load_strategies()["ling_rush"].goals
    world = WorldState(
        minerals=3000,
        larva=6,
        supply_left=40,
        unit_counts={
            "DRONE": 22,
            "ZERGLING": 40,
            "OVERLORD": 10,
            "QUEEN": 2,
        },
        structure_counts={
            "HATCHERY": 2,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
        },
        pending_upgrades={"ZERGLINGMOVEMENTSPEED"},
        upgrades={"ZERGLINGMOVEMENTSPEED"},
        townhall_count=2,
        expansion_slots=8,
        enemy_expansion_slots=2,
    )
    sel = select_gaps(gaps_from_strategy(world, goals))
    assert sel.macro is not None
    assert sel.macro.unit == "ZERGLING"
    assert sel.macro.kind == "TRAIN"


def test_expand_map_wins_when_larva_empty_and_banked():
    """E5: no larva + mineral bank → expand for more inject seats."""
    goals = load_strategies()["ling_rush"].goals
    world = WorldState(
        minerals=3000,
        larva=0,
        supply_left=40,
        unit_counts={
            "DRONE": 22,
            "ZERGLING": 40,
            "OVERLORD": 10,
            "QUEEN": 2,
        },
        structure_counts={
            "HATCHERY": 2,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
        },
        pending_upgrades={"ZERGLINGMOVEMENTSPEED"},
        upgrades={"ZERGLINGMOVEMENTSPEED"},
        townhall_count=2,
        expansion_slots=8,
        enemy_expansion_slots=2,
    )
    sel = select_gaps(gaps_from_strategy(world, goals))
    assert sel.macro is not None
    assert sel.macro.kind == "EXPAND"
    assert sel.macro.unit == "HATCHERY"


def test_bane_waiting_lair_gas_still_spends_lings():
    """Waiting on Lair gas with a mineral float → ARMY, leave 150 reserved."""
    world = WorldState(
        minerals=3000,
        vespene=40,  # Lair needs 100 gas — WAITING
        larva=5,
        supply_left=30,
        unit_counts={"DRONE": 16, "ZERGLING": 20, "OVERLORD": 8, "QUEEN": 2},
        structure_counts={
            "HATCHERY": 2,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
            "BANELINGNEST": 1,
        },
        townhall_count=2,
        expansion_slots=6,
        enemy_expansion_slots=2,
    )
    intent = plan_economy(
        world,
        BANE_TRANSITION_PIPELINE,
        under_threat=False,
        army_tech_ready=True,
        alternate_tick=1,
    )
    assert intent.primary_id == "lair"
    primary, _ = active_primary_lookahead(world, BANE_TRANSITION_PIPELINE)
    assert tech_mineral_reserve(world, primary) == 150
    assert minerals_for_army_spend(world, primary) == 3000 - 150
    assert intent.macro_preference == MacroPreference.ARMY


def test_larva_starved_bank_expands():
    """E5: larva 0 + bank after Hooks → EXPAND_BANK for more larva."""
    world = WorldState(
        minerals=2000,
        vespene=200,
        larva=0,
        supply_left=20,
        unit_counts={"DRONE": 22, "ZERGLING": 40, "BANELING": 10, "OVERLORD": 12},
        structure_counts={
            "HATCHERY": 2,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 2,
            "BANELINGNEST": 1,
            "LAIR": 1,
        },
        upgrades={"CENTRIFICALHOOKS", "ZERGLINGMOVEMENTSPEED"},
        townhall_count=2,
        expansion_slots=8,
        enemy_expansion_slots=2,
    )
    intent = plan_economy(
        world,
        BANE_TRANSITION_PIPELINE,
        under_threat=False,
        army_tech_ready=True,
        alternate_tick=0,
    )
    assert intent.macro_preference == MacroPreference.EXPAND_BANK
