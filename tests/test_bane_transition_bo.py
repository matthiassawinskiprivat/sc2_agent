"""bane_transition BO phases, gas, and Lair-parallel contract."""

from __future__ import annotations

from src.teacher.bo_phase import (
    BaneTransitionPhase,
    bane_gas_workers,
    bane_transition_phase,
    enforce_bane_transition,
)
from src.teacher.economy_planner import (
    active_primary_lookahead,
    plan_economy_for_strategy,
)
from src.teacher.milestones import (
    BANE_TRANSITION_PIPELINE,
    EXPAND_SATURATE_DRONES,
)
from src.teacher.world_state import WorldState


def _world(**kwargs) -> WorldState:
    defaults = dict(
        minerals=200,
        vespene=50,
        larva=4,
        supply_left=20,
        unit_counts={"DRONE": 16, "QUEEN": 1, "ZERGLING": 12},
        structure_counts={
            "HATCHERY": 1,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
        },
        townhall_count=1,
        upgrades=set(),
        game_loop=3000,
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
    )
    defaults.update(kwargs)
    return WorldState(**defaults)


def test_bane_phase_expand_before_nest():
    """1-base after Terran switch → EXPAND before Baneling Nest (Magannatha)."""
    world = _world()
    assert bane_transition_phase(world) == BaneTransitionPhase.EXPAND
    primary, _ = active_primary_lookahead(world, BANE_TRANSITION_PIPELINE)
    assert primary is not None and primary.id == "expand_natural"


def test_bane_nest_minerals_reserved_against_drone_spend():
    """Waiting nest keeps 100 minerals; a drone may train only above that."""
    from src.teacher.economy_planner import (
        can_afford_after_tech_reserve,
        tech_mineral_reserve,
    )

    world = _world(
        minerals=90,
        vespene=60,
        structure_counts={
            "HATCHERY": 2,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
        },
        townhall_count=2,
    )
    primary, _ = active_primary_lookahead(world, BANE_TRANSITION_PIPELINE)
    assert primary is not None and primary.id == "nest"
    assert tech_mineral_reserve(world, primary) == 100
    assert not can_afford_after_tech_reserve(world, primary, 50)
    world.minerals = 150
    assert can_afford_after_tech_reserve(world, primary, 50)


def test_bane_rebuilds_army_before_extra_drones():
    """Before Hooks, a thin Ling/Baneling army beats filling more drones."""
    from src.teacher.economy_planner import MacroPreference, plan_economy

    world = _world(
        minerals=200,
        vespene=80,
        larva=6,
        unit_counts={"DRONE": 12, "QUEEN": 1, "ZERGLING": 4, "BANELING": 1},
        structure_counts={
            "HATCHERY": 2,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
            "BANELINGNEST": 1,
            "LAIR": 1,
        },
        townhall_count=2,
    )
    intent = plan_economy(
        world,
        BANE_TRANSITION_PIPELINE,
        under_threat=False,
        army_tech_ready=True,
        alternate_tick=0,
    )
    assert intent.macro_preference == MacroPreference.ARMY


def test_bane_defense_spends_larva_instead_of_banking_lair():
    """Under threat, Lair mineral reserve must not idle the army rebuild."""
    from src.teacher.economy_planner import tech_mineral_reserve

    world = _world(
        minerals=175,
        vespene=40,
        structure_counts={
            "HATCHERY": 2,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
            "BANELINGNEST": 1,
        },
        townhall_count=2,
        under_threat=True,
    )
    primary, _ = active_primary_lookahead(world, BANE_TRANSITION_PIPELINE)
    assert primary is not None and primary.id == "lair"
    assert tech_mineral_reserve(world, primary) == 0
    world.under_threat = False
    assert tech_mineral_reserve(world, primary) == 150


def test_bane_dump_keeps_nest_minerals():
    """E7 larva dump must not spend the waiting Baneling Nest's minerals."""
    import asyncio
    from types import SimpleNamespace
    from unittest.mock import MagicMock, patch

    from sc2.ids.unit_typeid import UnitTypeId

    from src.teacher.executor import TeacherExecutor

    larva_eggs = []
    for i in range(4):
        egg = MagicMock()
        egg.tag = 3000 + i
        egg.train = MagicMock(return_value=("train", i))
        larva_eggs.append(egg)

    bot = SimpleNamespace(
        minerals=90,
        vespene=80,
        supply_left=20,
        supply_cap=36,
        larva=larva_eggs,
        workers=[],
        structures=[],
        units=[],
        townhalls=MagicMock(exists=True),
        state=SimpleNamespace(game_loop=5000, upgrades=set()),
        do=MagicMock(),
        already_pending=lambda *_a, **_k: 0,
        can_afford=lambda *_a, **_k: True,
        _teacher_strategy="bane_transition",
    )
    world = _world(
        minerals=90,
        vespene=80,
        larva=4,
        unit_counts={"DRONE": 12, "QUEEN": 1, "ZERGLING": 20},
        structure_counts={
            "HATCHERY": 2,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
        },
        townhall_count=2,
    )
    ex = TeacherExecutor()

    async def _run():
        with patch(
            "src.teacher.world_state.world_state_from_bot", return_value=world
        ), patch(
            "src.teacher.bo_phase.executor_blocks_tech_pre_expand",
            return_value=False,
        ), patch(
            "src.teacher.bo_phase.executor_blocks_warren_pre_saturate",
            return_value=False,
        ):
            await ex._maybe_dump_bank_into_army(bot, None)

    asyncio.run(_run())
    assert not any(egg.train.called for egg in larva_eggs)


def test_bane_phase_nest_after_natural_started():
    world = _world(
        structure_counts={
            "HATCHERY": 2,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
        },
        townhall_count=2,
    )
    assert bane_transition_phase(world) == BaneTransitionPhase.PRE_NEST
    primary, _ = active_primary_lookahead(world, BANE_TRANSITION_PIPELINE)
    assert primary is not None and primary.id == "nest"


def test_bane_phase_lair_asap_without_waiting_for_drone_cap():
    """Lair phase with natural started even if drones << 20."""
    world = _world(
        unit_counts={"DRONE": 14, "QUEEN": 2, "ZERGLING": 8},
        structure_counts={
            "HATCHERY": 2,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
            "BANELINGNEST": 1,
        },
        townhall_count=2,
        minerals=150,
        vespene=100,
    )
    assert bane_transition_phase(world) == BaneTransitionPhase.LAIR
    primary, _ = active_primary_lookahead(world, BANE_TRANSITION_PIPELINE)
    assert primary is not None and primary.id == "lair"


def test_bane_gas_trio_through_expand():
    """G16: keep 3 gas drones through nest/expand — never pause for drones."""
    nest = _world(
        structure_counts={
            "HATCHERY": 1,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
            "BANELINGNEST": 1,
        },
        unit_counts={"DRONE": 18, "QUEEN": 1, "ZERGLING": 10},
        townhall_count=1,
    )
    assert bane_gas_workers(nest) == 3
    intent = plan_economy_for_strategy(nest, "bane_transition")
    assert intent is not None
    assert intent.gas_workers == 3


def test_bane_single_gas_until_hooks():
    """G17: single geyser through Lair/Hooks."""
    world = _world(
        minerals=600,
        vespene=80,
        unit_counts={"DRONE": 20, "QUEEN": 2, "ZERGLING": 20},
        structure_counts={
            "HATCHERY": 2,
            "LAIR": 1,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
            "BANELINGNEST": 1,
        },
        townhall_count=2,
    )
    assert bane_transition_phase(world) == BaneTransitionPhase.HOOKS
    intent = plan_economy_for_strategy(world, "bane_transition")
    assert intent is not None
    assert intent.want_extractor is False
    assert intent.gas_workers == 3


def test_bane_second_gas_after_hooks():
    """G18: second geyser + drone cap +3 after Hooks."""
    world = _world(
        minerals=600,
        vespene=200,
        unit_counts={"DRONE": 20, "QUEEN": 2, "ZERGLING": 30},
        structure_counts={
            "HATCHERY": 2,
            "LAIR": 1,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
            "BANELINGNEST": 1,
        },
        townhall_count=2,
        upgrades={"CENTRIFICALHOOKS"},
    )
    assert bane_transition_phase(world) == BaneTransitionPhase.ARMY
    intent = plan_economy_for_strategy(world, "bane_transition")
    assert intent is not None
    assert intent.want_extractor is True
    # Cap allows the +3 once the second extractor exists.
    world2 = _world(
        minerals=200,
        vespene=200,
        unit_counts={"DRONE": 20, "QUEEN": 2, "ZERGLING": 40},
        structure_counts={
            "HATCHERY": 2,
            "LAIR": 1,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 2,
            "BANELINGNEST": 1,
        },
        townhall_count=2,
        upgrades={"CENTRIFICALHOOKS"},
    )
    intent2 = plan_economy_for_strategy(world2, "bane_transition")
    assert intent2 is not None
    assert intent2.drone_cap >= int(EXPAND_SATURATE_DRONES) + 3
    assert intent2.gas_workers == 6


def test_bane_enforce_blocks_nest_before_expand():
    from src.agent.commands import Command, CommandType
    from sc2.ids.unit_typeid import UnitTypeId

    world = _world()  # 1-base, no nest
    assert bane_transition_phase(world) == BaneTransitionPhase.EXPAND
    nest = Command(
        command_type=CommandType.BUILD, unit_type_id=UnitTypeId.BANELINGNEST
    )
    gas, macro = enforce_bane_transition(world, gas_workers=3, macro=nest)
    assert gas == 3
    assert macro is None
    expand = Command(
        command_type=CommandType.EXPAND, unit_type_id=UnitTypeId.HATCHERY
    )
    gas2, macro2 = enforce_bane_transition(world, gas_workers=3, macro=expand)
    assert gas2 == 3
    assert macro2 is expand


def test_bane_pipeline_skips_blocking_saturate_before_lair():
    kinds = [m.kind for m in BANE_TRANSITION_PIPELINE.milestones]
    assert "SATURATE" not in kinds
    assert "MINERAL_SATURATE" not in kinds
    ids = [m.id for m in BANE_TRANSITION_PIPELINE.milestones]
    assert ids.index("lair") < ids.index("hooks")
    assert ids.index("expand_natural") < ids.index("lair")
