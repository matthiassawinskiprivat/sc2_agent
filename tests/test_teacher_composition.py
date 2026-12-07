"""Matchup compose scoring — no SC2 process."""

from src.teacher.composition import matchup_score, pick_compose_unit, unit_producible
from src.teacher.world_state import WorldState


def test_baneling_scores_higher_vs_marines_than_lings():
    enemy = {"MARINE": 10}
    assert matchup_score("BANELING", enemy) > matchup_score("ZERGLING", enemy)


def test_ling_scores_higher_vs_marauders_than_baneling():
    enemy = {"MARAUDER": 8}
    assert matchup_score("ZERGLING", enemy) > matchup_score("BANELING", enemy)


def test_roach_scores_higher_vs_stalkers_than_lings():
    enemy = {"STALKER": 6}
    assert matchup_score("ROACH", enemy) > matchup_score("ZERGLING", enemy)


def test_pick_requires_tech_and_resources():
    world = WorldState(
        minerals=200,
        vespene=0,
        larva=3,
        supply_left=10,
        unit_counts={"ZERGLING": 20},
        structure_counts={"SPAWNINGPOOL": 1, "BANELINGNEST": 1},
        enemy_army_counts={"MARINE": 8},
    )
    # No gas → cannot morph baneling; fall back to ling.
    assert unit_producible(world, "BANELING") is False
    assert pick_compose_unit(world, ["BANELING", "ZERGLING"]) == "ZERGLING"
