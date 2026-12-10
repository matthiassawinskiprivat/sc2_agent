"""L44: midgame strategies open Hydra Den when enemy_air is latched."""

from __future__ import annotations

from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2

from src.agent.commands import Command, CommandType
from src.teacher.economy_planner import EconomyIntent, MacroPreference
from src.teacher.goals import Gap, gaps_from_strategy
from src.teacher.kernel import _preserve_urgent_yaml_macro, apply_economy_intent
from src.teacher.milestones import ROACH_TRANSITION_PIPELINE
from src.teacher.priority import select_gaps
from src.teacher.strategy import load_strategies
from src.teacher.world_state import WorldState


def _army_tech_world(**overrides) -> WorldState:
    base = dict(
        minerals=600,
        vespene=200,
        larva=6,
        supply_left=40,
        unit_counts={
            "DRONE": 30,
            "ROACH": 22,
            "QUEEN": 2,
            "OVERLORD": 6,
        },
        structure_counts={
            "HATCHERY": 1,
            "LAIR": 1,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 2,
            "ROACHWARREN": 1,
        },
        townhall_count=2,
        upgrades={"GLIALRECONSTITUTION"},
        enemy_air=True,
        enemy_army_counts={"VOIDRAY": 3},
        own_start=(10.0, 10.0),
    )
    base.update(overrides)
    return WorldState(**base)


def test_roach_transition_hydra_den_vs_air():
    goals = load_strategies()["roach_transition"].goals
    world = _army_tech_world()
    sel = select_gaps(gaps_from_strategy(world, goals))
    assert sel.macro is not None
    assert sel.macro.unit == "HYDRALISKDEN"


def test_roach_contain_hydra_den_vs_air():
    goals = load_strategies()["roach_contain"].goals
    world = _army_tech_world()
    sel = select_gaps(gaps_from_strategy(world, goals))
    assert sel.macro is not None
    assert sel.macro.unit == "HYDRALISKDEN"


def test_bane_transition_hydra_den_vs_air():
    goals = load_strategies()["bane_transition"].goals
    world = _army_tech_world(
        unit_counts={
            "DRONE": 20,
            "ZERGLING": 40,
            "BANELING": 10,
            "QUEEN": 2,
            "OVERLORD": 6,
        },
        structure_counts={
            "HATCHERY": 1,
            "LAIR": 1,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 2,
            "BANELINGNEST": 1,
        },
        upgrades={"CENTRIFICALHOOKS"},
    )
    sel = select_gaps(gaps_from_strategy(world, goals))
    assert sel.macro is not None
    assert sel.macro.unit == "HYDRALISKDEN"


def test_roach_hydra_den_skipped_without_air():
    goals = load_strategies()["roach_transition"].goals
    world = _army_tech_world(enemy_air=False, enemy_army_counts={})
    gaps = gaps_from_strategy(world, goals)
    assert not any(g.unit == "HYDRALISKDEN" for g in gaps)


def test_economy_preserves_hydra_den_over_army():
    """ARMY preference must not wipe a selected Hydra Den BUILD (L44)."""
    world = _army_tech_world()
    gap = Gap(
        goal_id="hydra_den",
        kind="BUILD",
        unit="HYDRALISKDEN",
        deficit=1,
        priority=9,
    )
    den_cmd = Command(
        command_type=CommandType.BUILD,
        unit_type_id=UnitTypeId.HYDRALISKDEN,
        target_pos=Point2((10.0, 10.0)),
    )
    intent = EconomyIntent(
        gas_workers=6,
        drone_cap=38,
        army_floor=20,
        macro_preference=MacroPreference.ARMY,
        want_extractor=False,
        primary_id="army_20",
        lookahead_id=None,
    )
    macro, _standing = apply_economy_intent(
        world,
        ROACH_TRANSITION_PIPELINE,
        intent,
        den_cmd,
        [],
        gap,
    )
    assert macro is not None
    assert macro.command_type == CommandType.BUILD
    assert macro.unit_type_id == UnitTypeId.HYDRALISKDEN


def test_preserve_helper_keeps_den_over_glial_cmd():
    world = _army_tech_world()
    gap = Gap(
        goal_id="hydra_den",
        kind="BUILD",
        unit="HYDRALISKDEN",
        deficit=1,
        priority=9,
    )
    den_cmd = Command(
        command_type=CommandType.BUILD,
        unit_type_id=UnitTypeId.HYDRALISKDEN,
        target_pos=Point2((10.0, 10.0)),
    )
    glial = Command(command_type=CommandType.TRAIN, unit_type_id=UnitTypeId.ROACH)
    kept = _preserve_urgent_yaml_macro(world, gap, den_cmd, glial)
    assert kept is den_cmd
