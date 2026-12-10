"""ling_rush anti-air: bank-gated Lair → Hydra Den → Hydras vs enemy air."""

from __future__ import annotations

from unittest.mock import MagicMock

from src.teacher.composition import hydra_target_vs_air, pick_compose_unit
from src.teacher.goals import gaps_from_strategy
from src.teacher.modules.commands_from_gaps import commands_from_standing_gaps
from src.teacher.priority import select_gaps
from src.teacher.scout import _enemy_has_air_presence
from src.teacher.strategy import load_strategies
from src.teacher.world_state import WorldState


def test_world_meets_enemy_air_gate():
    world = WorldState(enemy_air=True)
    assert world.meets({"enemy_air": True})
    assert not world.meets({"enemy_air": False})


def test_hydra_target_scales_with_air_and_floors():
    assert hydra_target_vs_air({}, enemy_air=True) == 8
    assert hydra_target_vs_air({}, enemy_air=False) == 0
    # 4 Phoenix → 8 hydras (2 each); floor still 8.
    assert hydra_target_vs_air({"PHOENIX": 4}, enemy_air=True) == 8
    # 6 Void Rays → 18.
    assert hydra_target_vs_air({"VOIDRAY": 6}, enemy_air=True) == 18
    # Cap at 30.
    assert hydra_target_vs_air({"CARRIER": 8}, enemy_air=True) == 30


def test_enemy_air_detects_stargate_starport_or_void_ray():
    assert _enemy_has_air_presence(MagicMock(), {"STARGATE"}, {})
    assert _enemy_has_air_presence(MagicMock(), {"STARPORT"}, {})
    assert _enemy_has_air_presence(MagicMock(), {"SPIRE"}, {})
    assert _enemy_has_air_presence(MagicMock(), set(), {"VOIDRAY": 1})
    assert _enemy_has_air_presence(MagicMock(), set(), {"MUTALISK": 2})
    assert not _enemy_has_air_presence(MagicMock(), set(), {"ZEALOT": 2})


def test_ling_rush_hydra_den_only_with_bank_and_air():
    goals = load_strategies()["ling_rush"].goals

    no_air = WorldState(
        minerals=800,
        vespene=200,
        larva=4,
        supply_left=20,
        unit_counts={"DRONE": 20, "ZERGLING": 20, "QUEEN": 1},
        structure_counts={
            "HATCHERY": 2,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 2,
            "LAIR": 1,
        },
        upgrades={"ZERGLINGMOVEMENTSPEED"},
        townhall_count=2,
        enemy_air=False,
    )
    gaps = gaps_from_strategy(no_air, goals)
    assert not any(g.unit == "HYDRALISKDEN" for g in gaps)

    poor = WorldState(
        minerals=200,
        vespene=200,
        larva=4,
        supply_left=20,
        unit_counts={"DRONE": 20, "ZERGLING": 20, "QUEEN": 1},
        structure_counts={
            "HATCHERY": 2,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 2,
            "LAIR": 1,
        },
        upgrades={"ZERGLINGMOVEMENTSPEED"},
        townhall_count=2,
        enemy_air=True,
    )
    gaps_poor = gaps_from_strategy(poor, goals)
    assert not any(g.unit == "HYDRALISKDEN" for g in gaps_poor)

    banked = WorldState(
        minerals=600,
        vespene=200,
        larva=4,
        supply_left=40,
        unit_counts={
            "DRONE": 20,
            "ZERGLING": 20,
            "QUEEN": 1,
            "OVERLORD": 6,
        },
        structure_counts={
            "HATCHERY": 2,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 2,
            "LAIR": 1,
        },
        upgrades={"ZERGLINGMOVEMENTSPEED"},
        townhall_count=2,
        enemy_air=True,
    )
    sel = select_gaps(gaps_from_strategy(banked, goals))
    assert sel.macro is not None
    assert sel.macro.unit == "HYDRALISKDEN"


def test_ling_rush_hydras_scale_and_beat_ling_compose():
    goals = load_strategies()["ling_rush"].goals
    world = WorldState(
        minerals=800,
        vespene=300,
        larva=6,
        supply_left=40,
        unit_counts={
            "DRONE": 22,
            "ZERGLING": 30,
            "QUEEN": 2,
            "HYDRALISK": 2,
            "OVERLORD": 8,
        },
        structure_counts={
            "HATCHERY": 2,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 2,
            "LAIR": 1,
            "HYDRALISKDEN": 1,
        },
        upgrades={"ZERGLINGMOVEMENTSPEED"},
        townhall_count=2,
        enemy_air=True,
        enemy_army_counts={"VOIDRAY": 4},
    )
    gaps = gaps_from_strategy(world, goals)
    hydra = next(g for g in gaps if g.goal_id == "hydras_anti_air")
    # 4 VR × 3 = 12 target; have 2 → deficit 10.
    assert hydra.deficit == 10
    sel = select_gaps(gaps)
    assert sel.macro is not None
    assert sel.macro.unit == "HYDRALISK"


def test_ling_rush_anti_air_gas_beats_zero_quota():
    goals = load_strategies()["ling_rush"].goals
    goals_by_id = {g.id: g for g in goals}
    world = WorldState(
        minerals=600,
        vespene=50,
        larva=2,
        supply_left=10,
        unit_counts={"DRONE": 20, "ZERGLING": 20},
        structure_counts={
            "HATCHERY": 2,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 2,
            "LAIR": 1,
        },
        upgrades={"ZERGLINGMOVEMENTSPEED"},
        townhall_count=2,
        enemy_air=True,
        own_start=(10.0, 10.0),
    )
    gaps = gaps_from_strategy(world, goals)
    cmds = commands_from_standing_gaps(gaps, world, goals_by_id=goals_by_id)
    gas = [c for c in cmds if c.command_type.name == "MINE_GAS"]
    assert gas and int(gas[0].worker_count or 0) == 6


def test_compose_prefers_hydra_vs_phoenix():
    world = WorldState(
        minerals=400,
        vespene=200,
        larva=4,
        supply_left=20,
        structure_counts={"HYDRALISKDEN": 1, "SPAWNINGPOOL": 1},
        enemy_army_counts={"PHOENIX": 3},
    )
    assert pick_compose_unit(world, ["HYDRALISK", "ZERGLING"]) == "HYDRALISK"
