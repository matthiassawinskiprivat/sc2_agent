"""E8: rebuild destroyed core tech while bases + drones remain."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2

from src.agent.commands import Command, CommandType
from src.runtime.mining_controller import NoOpMiningController
from src.teacher.economy_planner import EconomyIntent, MacroPreference
from src.teacher.executor import TeacherExecutor
from src.teacher.goals import gaps_from_strategy
from src.teacher.kernel import apply_economy_intent
from src.teacher.milestones import ROACH_TRANSITION_PIPELINE
from src.teacher.priority import select_gaps
from src.teacher.strategy import load_strategies
from src.teacher.world_state import WorldState


def _two_base_midgame(**overrides) -> WorldState:
    """2 Hatch + drones + warren upgrades available — pool wiped."""
    base = dict(
        minerals=800,
        vespene=400,
        larva=8,
        supply_left=40,
        unit_counts={
            "DRONE": 24,
            "ROACH": 18,
            "QUEEN": 2,
            "OVERLORD": 6,
        },
        structure_counts={
            "HATCHERY": 1,
            "LAIR": 1,
            "EXTRACTOR": 2,
            "ROACHWARREN": 1,
            # SPAWNINGPOOL intentionally missing (destroyed).
        },
        townhall_count=2,
        upgrades=set(),
        pending_upgrades=set(),
        own_start=(10.0, 10.0),
    )
    base.update(overrides)
    return WorldState(**base)


def test_e8_destroyed_pool_beats_glial_and_army_macro():
    """ARMY preference must not wipe a selected pool BUILD after a raid (E8)."""
    world = _two_base_midgame()
    goals = load_strategies()["roach_transition"].goals
    sel = select_gaps(gaps_from_strategy(world, goals))
    assert sel.macro is not None
    assert sel.macro.unit == "SPAWNINGPOOL"
    assert sel.macro.kind == "BUILD"
    assert sel.macro.priority <= 4

    pool_cmd = Command(
        command_type=CommandType.BUILD,
        unit_type_id=UnitTypeId.SPAWNINGPOOL,
        target_pos=Point2((10.0, 10.0)),
    )
    intent = EconomyIntent(
        gas_workers=6,
        drone_cap=38,
        army_floor=20,
        macro_preference=MacroPreference.ARMY,
        want_extractor=False,
        primary_id="glial",
        lookahead_id=None,
    )
    macro, _standing = apply_economy_intent(
        world,
        ROACH_TRANSITION_PIPELINE,
        intent,
        pool_cmd,
        [],
        sel.macro,
    )
    assert macro is not None
    assert macro.command_type == CommandType.BUILD
    assert macro.unit_type_id == UnitTypeId.SPAWNINGPOOL


def test_e8_destroyed_warren_selected_over_research():
    """Wiped warren must win the macro slot over Glial RESEARCH gaps."""
    world = _two_base_midgame(
        structure_counts={
            "HATCHERY": 1,
            "LAIR": 1,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 2,
            # ROACHWARREN destroyed.
        },
        unit_counts={
            "DRONE": 24,
            "ROACH": 8,
            "QUEEN": 2,
            "OVERLORD": 6,
        },
    )
    goals = load_strategies()["roach_transition"].goals
    sel = select_gaps(gaps_from_strategy(world, goals))
    assert sel.macro is not None
    assert sel.macro.unit == "ROACHWARREN"
    assert sel.macro.kind == "BUILD"
    assert sel.macro.priority <= 4


def test_e8_once_lock_clears_when_structure_ready():
    """Successful once-builds must not keep ``_build_issued_at`` forever."""
    bot = SimpleNamespace(
        state=SimpleNamespace(game_loop=500),
        structures=lambda tid=None: SimpleNamespace(amount=1),
        already_pending=MagicMock(return_value=0),
    )
    ex = TeacherExecutor(mining=NoOpMiningController())
    ex._build_issued_at[UnitTypeId.SPAWNINGPOOL.name] = 0
    ex._sync_build_issued(bot)
    assert UnitTypeId.SPAWNINGPOOL.name not in ex._build_issued_at


def test_e8_destroyed_tech_not_faked_by_pending():
    """After destroy, sync + pending must not invent a fake in-flight pool."""
    class _StructQuery:
        def __init__(self, amount: int):
            self.amount = amount

    bot = SimpleNamespace(
        state=SimpleNamespace(game_loop=10_000),
        structures=lambda tid=None: _StructQuery(0),
        already_pending=MagicMock(return_value=0),
    )
    ex = TeacherExecutor(mining=NoOpMiningController())
    # Stale lock from the original pool that was later destroyed.
    ex._build_issued_at[UnitTypeId.SPAWNINGPOOL.name] = 0
    ex._sync_build_issued(bot)
    assert UnitTypeId.SPAWNINGPOOL.name not in ex._build_issued_at

    pending: dict = {}
    for name in ex._build_issued_at:
        pending[name] = 1
    world = WorldState(
        structure_counts={},
        pending_counts=pending,
        issued_counts=pending,
    )
    assert world.total("SPAWNINGPOOL") == 0
    goals = load_strategies()["roach_transition"].goals
    gaps = gaps_from_strategy(world, goals)
    assert any(g.unit == "SPAWNINGPOOL" and g.kind == "BUILD" for g in gaps)
