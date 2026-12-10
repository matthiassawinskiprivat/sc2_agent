"""E7: never float dual banks with idle larva that can buy army."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from sc2.ids.unit_typeid import UnitTypeId
from sc2.ids.upgrade_id import UpgradeId

from src.agent.commands import Command, CommandType
from src.teacher.composition import compose_deficit
from src.teacher.economy_planner import MacroPreference, plan_economy
from src.teacher.executor import TeacherExecutor
from src.teacher.milestones import ROACH_TRANSITION_PIPELINE
from src.teacher.world_state import WorldState


def test_compose_deficit_roach_zero_when_supply_blocked():
    world = WorldState(
        minerals=10000,
        vespene=6000,
        larva=12,
        supply_left=0,
        unit_counts={"DRONE": 50, "ROACH": 40},
        structure_counts={"ROACHWARREN": 1, "LAIR": 1, "HATCHERY": 3},
        townhall_count=3,
    )
    assert compose_deficit(world, "ROACH") == 0


def test_e7_floating_bank_with_larva_prefers_army_over_expand():
    """
    Live bug: 10k minerals + 6k gas + larva while EXPAND_BANK starved Roaches.

    Army already above floor and drones at cap — old planner only bank-expanded.
    """
    world = WorldState(
        minerals=10000,
        vespene=6000,
        larva=8,
        supply_left=40,
        unit_counts={"DRONE": 50, "ROACH": 30, "QUEEN": 3, "OVERLORD": 20},
        structure_counts={
            "HATCHERY": 3,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 4,
            "ROACHWARREN": 1,
            "LAIR": 1,
        },
        townhall_count=3,
        upgrades={
            "GLIALRECONSTITUTION",
            "BURROW",
            "TUNNELINGCLAWS",
        },
        expansion_slots=10,
        enemy_expansion_slots=3,
    )
    intent = plan_economy(
        world, ROACH_TRANSITION_PIPELINE, army_tech_ready=True, alternate_tick=0
    )
    assert intent.macro_preference == MacroPreference.ARMY


def test_e7_executor_dumps_army_after_research_macro():
    """RESEARCH occupies the macro slot — larva must still dump into Roaches."""
    larva_eggs = []
    for i in range(6):
        egg = MagicMock()
        egg.tag = 1000 + i
        egg.train = MagicMock(return_value=("train", i))
        larva_eggs.append(egg)

    bot = SimpleNamespace(
        minerals=10000,
        vespene=6000,
        supply_left=40,
        supply_cap=100,
        larva=larva_eggs,
        workers=[],
        structures=[],
        units=[],
        townhalls=MagicMock(exists=True),
        state=SimpleNamespace(game_loop=1000, upgrades=set()),
        do=MagicMock(),
        already_pending=lambda *_a, **_k: 0,
        can_afford=lambda *_a, **_k: True,
        _teacher_strategy="roach_transition",
    )

    world = WorldState(
        minerals=10000,
        vespene=6000,
        larva=6,
        supply_left=40,
        unit_counts={"DRONE": 40, "ROACH": 20},
        structure_counts={
            "HATCHERY": 2,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 2,
            "ROACHWARREN": 1,
            "LAIR": 1,
        },
        townhall_count=2,
    )
    macro = Command(
        command_type=CommandType.RESEARCH,
        upgrade_id=UpgradeId.GLIALRECONSTITUTION,
    )
    ex = TeacherExecutor()
    ex._research = AsyncMock()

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
            await ex._maybe_dump_bank_into_army(bot, macro)

    asyncio.run(_run())
    assert any(egg.train.called for egg in larva_eggs)
    trained = [
        egg.train.call_args[0][0] for egg in larva_eggs if egg.train.called
    ]
    assert trained and all(t == UnitTypeId.ROACH for t in trained)


def test_e7_ling_rush_compose_beats_ol_speed_when_banked():
    """ZvT live bug: OL-speed RESEARCH (prio 12) stranded 4k + idle larva."""
    from src.teacher.goals import gaps_from_strategy
    from src.teacher.priority import select_gaps
    from src.teacher.strategy import load_strategies

    goals = load_strategies()["ling_rush"].goals
    world = WorldState(
        minerals=4000,
        vespene=800,
        larva=8,
        supply_left=30,
        unit_counts={
            "DRONE": 28,
            "ZERGLING": 24,
            "OVERLORD": 12,
            "QUEEN": 1,
        },
        structure_counts={
            "HATCHERY": 2,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 2,
            "LAIR": 1,
        },
        upgrades={"ZERGLINGMOVEMENTSPEED"},
        townhall_count=2,
        expansion_slots=8,
        enemy_expansion_slots=2,
    )
    sel = select_gaps(gaps_from_strategy(world, goals))
    assert sel.macro is not None
    assert sel.macro.kind == "TRAIN"
    assert sel.macro.unit == "ZERGLING"
    assert sel.macro.priority <= 5


def test_e7_executor_dumps_lings_on_ling_rush_without_pipeline():
    """ling_rush has no economy pipeline — dump must still spend the bank."""
    larva_eggs = []
    for i in range(6):
        egg = MagicMock()
        egg.tag = 2000 + i
        egg.train = MagicMock(return_value=("train", i))
        larva_eggs.append(egg)

    bot = SimpleNamespace(
        minerals=4000,
        vespene=200,
        supply_left=30,
        supply_cap=100,
        larva=larva_eggs,
        workers=[],
        structures=[],
        units=[],
        townhalls=MagicMock(exists=True),
        state=SimpleNamespace(game_loop=1000, upgrades=set()),
        do=MagicMock(),
        already_pending=lambda *_a, **_k: 0,
        can_afford=lambda *_a, **_k: True,
        _teacher_strategy="ling_rush",
    )
    world = WorldState(
        minerals=4000,
        vespene=200,
        larva=6,
        supply_left=30,
        unit_counts={"DRONE": 24, "ZERGLING": 20},
        structure_counts={
            "HATCHERY": 2,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
        },
        townhall_count=2,
    )
    macro = Command(
        command_type=CommandType.RESEARCH,
        upgrade_id=UpgradeId.OVERLORDSPEED,
    )
    ex = TeacherExecutor()
    ex._research = AsyncMock()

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
            await ex._maybe_dump_bank_into_army(bot, macro)

    asyncio.run(_run())
    assert any(egg.train.called for egg in larva_eggs)
    trained = [
        egg.train.call_args[0][0] for egg in larva_eggs if egg.train.called
    ]
    assert trained and all(t == UnitTypeId.ZERGLING for t in trained)
