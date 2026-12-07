"""Roach transition: Lair morph + Glial research; attack waits for speed."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from sc2.ids.ability_id import AbilityId
from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2

from src.agent.commands import CommandType
from src.runtime.mining_controller import NoOpMiningController
from src.teacher.executor import TeacherExecutor
from src.teacher.goals import gaps_from_strategy
from src.teacher.kernel import TeacherKernel
from src.teacher.strategy import make_switcher
from src.teacher.world_state import WorldState


def _hatch(*, tag: int = 1):
    h = MagicMock()
    h.tag = tag
    h.type_id = UnitTypeId.HATCHERY
    h.position = Point2((20.0, 20.0))
    h.return_value = "morph_lair"
    return h


@pytest.mark.asyncio
async def test_executor_morphs_hatchery_to_lair():
    hatch = _hatch()
    townhalls = MagicMock()
    townhalls.ready = [hatch]
    bot = SimpleNamespace(
        townhalls=townhalls,
        structures=MagicMock(return_value=SimpleNamespace(amount=0)),
        already_pending=MagicMock(return_value=0),
        can_afford=MagicMock(return_value=True),
        do=MagicMock(),
        state=SimpleNamespace(game_loop=100),
        workers=[],
    )
    ex = TeacherExecutor(mining=NoOpMiningController())
    await ex._build(bot, UnitTypeId.LAIR)
    hatch.assert_called_once_with(AbilityId.UPGRADETOLAIR_LAIR)
    assert bot.do.call_count == 1
    assert UnitTypeId.LAIR.name in ex._build_issued_at


def test_roach_transition_researches_glial_after_lair():
    switcher = make_switcher("roach_transition")
    world = WorldState(
        minerals=200,
        vespene=150,
        larva=2,
        supply_left=20,
        unit_counts={"DRONE": 35, "QUEEN": 2, "ROACH": 20},
        structure_counts={
            "HATCHERY": 2,
            "LAIR": 1,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 2,
            "ROACHWARREN": 1,
        },
        townhall_count=2,
    )
    gaps = gaps_from_strategy(world, switcher.strategies["roach_transition"].goals)
    research = [g for g in gaps if g.kind == "RESEARCH"]
    assert research
    assert research[0].upgrade == "GLIALRECONSTITUTION"


def test_roach_transition_lair_waits_for_twenty_roaches():
    """After warren: mass 20 Roaches before Lair even with gas banked."""
    from src.teacher.economy_planner import MacroPreference, plan_economy
    from src.teacher.milestones import ROACH_TRANSITION_PIPELINE
    from src.teacher.priority import select_gaps

    switcher = make_switcher("roach_transition")
    world = WorldState(
        minerals=200,
        vespene=100,
        larva=3,
        supply_left=10,
        unit_counts={"DRONE": 35, "QUEEN": 2, "ROACH": 2},
        structure_counts={
            "HATCHERY": 2,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
            "ROACHWARREN": 1,
        },
        townhall_count=2,
    )
    gaps = gaps_from_strategy(world, switcher.strategies["roach_transition"].goals)
    assert not any(g.unit == "LAIR" for g in gaps)
    intent = plan_economy(world, ROACH_TRANSITION_PIPELINE, army_tech_ready=True)
    assert intent.primary_id == "army_20"
    assert intent.macro_preference == MacroPreference.ARMY
    sel = select_gaps(gaps)
    # YAML army compose may win macro; Lair must stay closed.
    assert sel.macro is None or sel.macro.unit != "LAIR"


def test_roach_transition_army_opens_without_glial():
    """Warren ready → Roach compose even before Glial (iter3 gas-stall fix)."""
    switcher = make_switcher("roach_transition")
    goals = switcher.strategies["roach_transition"].goals
    structs = {
        "HATCHERY": 2,
        "SPAWNINGPOOL": 1,
        "EXTRACTOR": 1,
        "ROACHWARREN": 1,
    }
    base = dict(
        minerals=400,
        vespene=50,
        larva=4,
        supply_left=20,
        structure_counts=structs,
        townhall_count=2,
        unit_counts={"DRONE": 35, "QUEEN": 2},
        enemy_army_counts={"STALKER": 4},
    )
    before = gaps_from_strategy(
        WorldState(**base, upgrades=set(), pending_upgrades=set()),
        goals,
    )
    assert any(g.goal_id == "army" and g.unit == "ROACH" for g in before)


def test_roach_transition_planner_drones_while_unsaturated():
    """YAML has no drone goals; SATURATE still pumps drones under EXPAND_SATURATE_DRONES."""
    from src.teacher.economy_planner import MacroPreference

    switcher = make_switcher("roach_transition")
    kernel = TeacherKernel(switcher=switcher)
    world = WorldState(
        minerals=400,
        vespene=50,
        larva=4,
        supply_left=20,
        # Cap = 20 — still unsaturated (no warren yet).
        unit_counts={"DRONE": 18, "QUEEN": 2, "ROACH": 0},
        structure_counts={
            "HATCHERY": 2,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
        },
        townhall_count=2,
        game_loop=2000,
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
    )
    goals = switcher.strategies["roach_transition"].goals
    assert not any(g.unit == "DRONE" for g in goals)
    result = kernel.step(world)
    assert result.economy_intent is not None
    assert result.economy_intent.primary_id == "saturate"
    assert result.economy_intent.drone_cap == 20
    assert result.economy_intent.gas_workers == 0
    assert result.economy_intent.macro_preference == MacroPreference.DRONE
    assert result.macro is not None
    assert result.macro.unit_type_id.name == "DRONE"


def test_roach_transition_pipeline_warren_before_army_before_lair():
    """Natural saturated → Warren, then 20 Roaches, then Lair."""
    from src.teacher.economy_planner import MacroPreference, plan_economy
    from src.teacher.milestones import ROACH_TRANSITION_PIPELINE

    world = WorldState(
        minerals=400,
        vespene=120,
        larva=2,
        supply_left=10,
        unit_counts={"DRONE": 35, "QUEEN": 2},
        structure_counts={
            "HATCHERY": 2,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
        },
        townhall_count=2,
    )
    intent = plan_economy(world, ROACH_TRANSITION_PIPELINE, army_tech_ready=False)
    assert intent.primary_id == "warren"
    assert intent.macro_preference == MacroPreference.PRIMARY
    switcher = make_switcher("roach_transition")
    gaps = gaps_from_strategy(world, switcher.strategies["roach_transition"].goals)
    assert any(g.unit == "ROACHWARREN" for g in gaps)
    assert not any(g.unit == "LAIR" for g in gaps)
    one_base = WorldState(
        minerals=400,
        vespene=120,
        unit_counts={"DRONE": 16, "QUEEN": 1},
        structure_counts={
            "HATCHERY": 1,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
        },
        townhall_count=1,
    )
    gaps_1 = gaps_from_strategy(
        one_base, switcher.strategies["roach_transition"].goals
    )
    assert not any(g.unit == "LAIR" for g in gaps_1)
    assert not any(g.unit == "ROACHWARREN" for g in gaps_1)


def test_roach_transition_lair_opens_after_twenty_roaches():
    """20 Roaches ready → Lair gap opens and planner prioritizes it."""
    from src.teacher.economy_planner import MacroPreference, plan_economy
    from src.teacher.milestones import ROACH_TRANSITION_PIPELINE
    from src.teacher.priority import select_gaps

    switcher = make_switcher("roach_transition")
    world = WorldState(
        minerals=400,
        vespene=120,
        larva=4,
        supply_left=20,
        unit_counts={"DRONE": 35, "QUEEN": 2, "ROACH": 20},
        structure_counts={
            "HATCHERY": 2,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
            "ROACHWARREN": 1,
        },
        townhall_count=2,
        upgrades=set(),
        pending_upgrades=set(),
    )
    intent = plan_economy(world, ROACH_TRANSITION_PIPELINE, army_tech_ready=True)
    assert intent.primary_id == "lair"
    assert intent.macro_preference == MacroPreference.PRIMARY
    gaps = gaps_from_strategy(world, switcher.strategies["roach_transition"].goals)
    assert any(g.unit == "LAIR" for g in gaps)
    sel = select_gaps(gaps)
    assert sel.macro is not None
    assert sel.macro.unit == "LAIR"


def test_roach_transition_glial_beats_army_when_lair_ready():
    """Ready Lair + no Glial after 20 Roaches → research (prio 11) beats army."""
    from src.teacher.priority import select_gaps

    switcher = make_switcher("roach_transition")
    world = WorldState(
        minerals=400,
        vespene=80,
        larva=4,
        supply_left=20,
        unit_counts={"DRONE": 35, "QUEEN": 2, "ROACH": 20},
        structure_counts={
            "HATCHERY": 2,
            "LAIR": 1,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 2,
            "ROACHWARREN": 1,
        },
        townhall_count=2,
        upgrades=set(),
        pending_upgrades=set(),
    )
    gaps = gaps_from_strategy(world, switcher.strategies["roach_transition"].goals)
    assert any(g.goal_id == "army" for g in gaps)  # open, but lower prio
    sel = select_gaps(gaps)
    assert sel.macro is not None
    assert sel.macro.kind == "RESEARCH"
    assert sel.macro.upgrade == "GLIALRECONSTITUTION"


def test_roach_transition_planner_prefers_upgrade_then_roaches_on_slack():
    """Affordable Glial is primary; waiting on Burrow spends larva on Roaches."""
    from src.teacher.economy_planner import MacroPreference, plan_economy
    from src.teacher.milestones import ROACH_TRANSITION_PIPELINE

    base = dict(
        larva=4,
        supply_left=30,
        unit_counts={"DRONE": 38, "QUEEN": 2, "ROACH": 22},
        structure_counts={
            "HATCHERY": 2,
            "LAIR": 1,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 2,
            "ROACHWARREN": 1,
        },
        townhall_count=2,
    )
    afford = plan_economy(
        WorldState(
            **base,
            minerals=150,
            vespene=100,
            upgrades=set(),
            pending_upgrades=set(),
        ),
        ROACH_TRANSITION_PIPELINE,
        army_tech_ready=True,
    )
    assert afford.primary_id == "glial"
    assert afford.macro_preference == MacroPreference.PRIMARY

    waiting = plan_economy(
        WorldState(
            **base,
            minerals=400,
            vespene=20,  # can't afford Burrow (100/100)
            upgrades={"GLIALRECONSTITUTION"},
            pending_upgrades=set(),
        ),
        ROACH_TRANSITION_PIPELINE,
        army_tech_ready=True,
    )
    assert waiting.primary_id == "burrow"
    assert waiting.macro_preference == MacroPreference.ARMY


def test_roach_transition_planner_interleaves_army_below_floor():
    """Saturated 2-base + warren → ARMY on odd interleave ticks before 20."""
    from src.teacher.economy_planner import MacroPreference

    switcher = make_switcher("roach_transition")
    kernel = TeacherKernel(switcher=switcher)
    world = WorldState(
        minerals=400,
        vespene=50,
        larva=4,
        supply_left=20,
        unit_counts={"DRONE": 35, "QUEEN": 2, "ROACH": 2},
        structure_counts={
            "HATCHERY": 2,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
            "ROACHWARREN": 1,
        },
        townhall_count=2,
        upgrades=set(),
        pending_upgrades=set(),
        enemy_army_counts={"STALKER": 4},
        game_loop=16,  # alternate_tick = 1 → army
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
    )
    result = kernel.step(world)
    assert result.economy_intent is not None
    assert result.economy_intent.primary_id == "army_20"
    assert result.economy_intent.macro_preference == MacroPreference.ARMY
    assert result.macro is not None
    assert result.macro.unit_type_id.name == "ROACH"


def test_roach_attack_opens_at_twenty_roaches():
    switcher = make_switcher("roach_transition")
    kernel = TeacherKernel(switcher=switcher)
    base = dict(
        minerals=400,
        vespene=200,
        larva=4,
        supply_left=30,
        structure_counts={
            "HATCHERY": 2,
            "LAIR": 1,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
            "ROACHWARREN": 1,
        },
        townhall_count=2,
        game_loop=8000,
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        upgrades={"GLIALRECONSTITUTION"},
        pending_upgrades=set(),
    )

    few = kernel.step(
        WorldState(**base, unit_counts={"DRONE": 35, "QUEEN": 2, "ROACH": 19})
    )
    assert all(c.command_type != CommandType.ATTACK for c in (few.standing or []))

    enough = kernel.step(
        WorldState(**base, unit_counts={"DRONE": 35, "QUEEN": 2, "ROACH": 20})
    )
    assert any(c.command_type == CommandType.ATTACK for c in (enough.standing or []))
