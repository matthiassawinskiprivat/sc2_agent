"""roach_transition: extractor cap + bank-skew dual gas."""

import pytest
from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from src.agent.commands import Command, CommandType
from src.teacher.executor import TeacherExecutor, _max_extractors_for
from src.teacher.kernel import TeacherKernel
from src.teacher.milestones import pipeline_for
from src.teacher.strategy import make_switcher
from src.teacher.world_state import WorldState


def test_roach_transition_pipeline_allows_two_extractors_phased():
    pipe = pipeline_for("roach_transition")
    assert pipe is not None
    assert pipe.max_extractors == 2


def test_kernel_suppresses_second_extractor_without_bank_skew():
    """Modest bank (≤500): still one gas after warren."""
    switcher = make_switcher("roach_transition")
    kernel = TeacherKernel(switcher=switcher)
    world = WorldState(
        minerals=200,
        vespene=50,
        larva=2,
        supply_left=10,
        unit_counts={"DRONE": 20, "QUEEN": 2, "ROACH": 5},
        structure_counts={
            "HATCHERY": 2,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
            "ROACHWARREN": 1,
        },
        townhall_count=2,
        expansion_slots=8,
        game_loop=3000,
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
    )
    result = kernel.step(world)
    if result.macro is not None and result.macro.command_type == CommandType.BUILD:
        assert result.macro.unit_type_id.name != "EXTRACTOR"
    assert result.economy_intent is not None
    assert result.economy_intent.want_extractor is False


def test_bank_skew_allows_second_extractor_during_roach_ball():
    """Minerals > 500: unlock dual gas (+3 drones); kernel builds it."""
    from src.teacher.economy_planner import (
        _phase_max_extractors,
        bank_skew_allows_dual_gas,
        plan_economy,
    )
    from src.teacher.milestones import ROACH_TRANSITION_PIPELINE

    world = WorldState(
        minerals=501,
        vespene=20,
        larva=3,
        supply_left=12,
        # At rush eco + dual-gas drone cap so pref is not DRONE (extractor
        # must win the macro slot for the bank unlock).
        unit_counts={"DRONE": 23, "QUEEN": 2, "ROACH": 6},
        structure_counts={
            "HATCHERY": 2,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
            "ROACHWARREN": 1,
        },
        townhall_count=2,
        expansion_slots=8,
        game_loop=4000,
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
    )
    assert bank_skew_allows_dual_gas(world) is True
    assert _phase_max_extractors(world, ROACH_TRANSITION_PIPELINE) == 2
    intent = plan_economy(world, ROACH_TRANSITION_PIPELINE)
    assert intent.want_extractor is True
    assert intent.drone_cap == 23  # 20 rush eco + 3 for second gas

    switcher = make_switcher("roach_transition")
    kernel = TeacherKernel(switcher=switcher)
    result = kernel.step(world)
    assert result.macro is not None
    assert result.macro.command_type == CommandType.BUILD
    assert result.macro.unit_type_id.name == "EXTRACTOR"

    # Boundary: 500 minerals is not enough (must be > 500).
    at_boundary = WorldState(
        minerals=500,
        vespene=20,
        unit_counts={"DRONE": 20, "QUEEN": 2, "ROACH": 6},
        structure_counts={
            "HATCHERY": 2,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
            "ROACHWARREN": 1,
        },
        townhall_count=2,
    )
    assert bank_skew_allows_dual_gas(at_boundary) is False

    # Already opened second extractor → keep dual-gas sticky even if banks normalize.
    sticky = WorldState(
        minerals=200,
        vespene=150,
        larva=2,
        supply_left=10,
        unit_counts={"DRONE": 23, "QUEEN": 2, "ROACH": 8},
        structure_counts={
            "HATCHERY": 2,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 2,
            "ROACHWARREN": 1,
        },
        townhall_count=2,
    )
    assert bank_skew_allows_dual_gas(sticky) is True
    assert _phase_max_extractors(sticky, ROACH_TRANSITION_PIPELINE) == 2


def test_bank_skew_second_extractor_starts_while_drones_fill():
    """G14: a mineral bank still opens the second geyser while drones train."""
    from src.teacher.economy_planner import plan_economy
    from src.teacher.milestones import ROACH_TRANSITION_PIPELINE

    world = WorldState(
        minerals=900,
        vespene=12,
        larva=4,
        supply_left=10,
        unit_counts={"DRONE": 21, "QUEEN": 2, "ROACH": 20},
        structure_counts={
            "HATCHERY": 2,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
            "ROACHWARREN": 1,
        },
        townhall_count=2,
        expansion_slots=8,
        game_loop=6000,
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
    )
    intent = plan_economy(world, ROACH_TRANSITION_PIPELINE)
    assert intent.want_extractor is True

    switcher = make_switcher("roach_transition")
    kernel = TeacherKernel(switcher=switcher)
    result = kernel.step(world)
    assert result.macro is not None
    assert result.macro.command_type == CommandType.BUILD
    assert result.macro.unit_type_id.name == "EXTRACTOR"

    world.vespene = 100
    world.minerals = 900
    world.supply_left = 20
    world.structure_counts = dict(world.structure_counts)
    world.structure_counts["EXTRACTOR"] = 2
    ready = kernel.step(world)
    assert ready.macro is not None
    assert ready.macro.unit_type_id.name == "LAIR"


def test_mineral_bank_latch_is_general_but_phase_blocks_pre_warren():
    """Minerals > 500 latches dual gas, but PRE_EXPAND/SATURATE stay on one geyser."""
    from src.teacher.economy_planner import (
        _phase_max_extractors,
        bank_skew_allows_dual_gas,
        plan_economy,
    )
    from src.teacher.milestones import ROACH_TRANSITION_PIPELINE

    hot_bank = WorldState(
        minerals=5000,
        vespene=0,
        unit_counts={"DRONE": 18, "QUEEN": 2},
        structure_counts={
            "HATCHERY": 2,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
        },
        townhall_count=2,
    )
    assert bank_skew_allows_dual_gas(hot_bank) is True
    # Still saturating (no warren) → phase max stays 1; do not build 2nd yet.
    assert _phase_max_extractors(hot_bank, ROACH_TRANSITION_PIPELINE) == 1
    intent = plan_economy(
        hot_bank, ROACH_TRANSITION_PIPELINE, army_tech_ready=False, alternate_tick=0
    )
    assert intent.want_extractor is False
    assert intent.gas_workers == 0


def test_second_extractor_gap_opens_on_mineral_bank():
    from src.teacher.goals import gaps_from_strategy

    switcher = make_switcher("roach_transition")
    world = WorldState(
        minerals=501,
        unit_counts={"DRONE": 20, "ROACH": 6, "QUEEN": 2},
        structure_counts={
            "HATCHERY": 2,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
            "ROACHWARREN": 1,
        },
        townhall_count=2,
    )
    gaps = gaps_from_strategy(world, switcher.strategies["roach_transition"].goals)
    assert any(g.unit == "EXTRACTOR" and g.deficit >= 1 for g in gaps)


def test_twenty_roaches_alone_does_not_unlock_dual_gas():
    """No static post-20 latch — need minerals > 500 or an existing 2nd extractor."""
    from src.teacher.economy_planner import (
        _phase_max_extractors,
        bank_skew_allows_dual_gas,
    )
    from src.teacher.milestones import ROACH_TRANSITION_PIPELINE

    world = WorldState(
        minerals=200,
        unit_counts={"DRONE": 20, "ROACH": 20, "QUEEN": 2},
        structure_counts={
            "HATCHERY": 2,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
            "ROACHWARREN": 1,
            "LAIR": 1,
        },
        townhall_count=2,
    )
    assert bank_skew_allows_dual_gas(world) is False
    assert _phase_max_extractors(world, ROACH_TRANSITION_PIPELINE) == 1


def test_phase_max_extractors_scales_with_bases_after_lair():
    """After Lair + bank latch, allow 2 extractors per started base (not stuck at 2)."""
    from src.teacher.economy_planner import _phase_max_extractors
    from src.teacher.milestones import ROACH_TRANSITION_PIPELINE

    world = WorldState(
        minerals=100,
        unit_counts={"DRONE": 45, "ROACH": 40, "QUEEN": 2},
        structure_counts={
            "HATCHERY": 2,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 2,
            "ROACHWARREN": 1,
            "LAIR": 1,
        },
        townhall_count=2,
        upgrades={"GLIALRECONSTITUTION", "BURROW"},
    )
    # EXTRACTOR≥2 latches bank dual-gas; 2 bases → 4 seats available.
    assert _phase_max_extractors(world, ROACH_TRANSITION_PIPELINE) == 4

    three_base = WorldState(
        minerals=600,
        unit_counts={"DRONE": 60, "ROACH": 40, "QUEEN": 3},
        structure_counts={
            "HATCHERY": 3,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 3,
            "ROACHWARREN": 1,
            "LAIR": 1,
        },
        townhall_count=3,
    )
    assert _phase_max_extractors(three_base, ROACH_TRANSITION_PIPELINE) == 6


def test_kernel_forces_expand_not_warren_on_one_base():
    """Post ling-rush switch: bank for Hatch, never warren/gas before natural."""
    switcher = make_switcher("roach_transition")
    kernel = TeacherKernel(switcher=switcher)
    world = WorldState(
        minerals=350,
        vespene=100,
        larva=4,
        supply_left=12,
        unit_counts={"DRONE": 14, "QUEEN": 1, "ZERGLING": 10},
        structure_counts={
            "HATCHERY": 1,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
        },
        townhall_count=1,
        expansion_slots=8,
        game_loop=5000,
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
    )
    result = kernel.step(world)
    assert result.economy_intent is not None
    assert result.economy_intent.gas_workers == 0
    assert result.economy_intent.primary_id == "expand_natural"
    if result.macro is not None:
        if result.macro.command_type == CommandType.BUILD:
            assert result.macro.unit_type_id.name != "ROACHWARREN"
            assert result.macro.unit_type_id.name != "LAIR"
        if result.macro.command_type == CommandType.EXPAND:
            assert result.macro.unit_type_id.name == "HATCHERY"
    gas = [
        c
        for c in result.standing
        if c.command_type == CommandType.MINE_GAS
    ]
    assert gas and gas[0].worker_count == 0


@pytest.mark.asyncio
async def test_executor_redirects_warren_to_expand_pre_natural():
    """Leaked warren BUILD must become expand while _teacher_pre_natural."""
    bot = MagicMock()
    bot._teacher_pre_natural = True
    bot._max_extractors = 1
    bot.workers = [MagicMock()]
    bot.townhalls = MagicMock()
    bot.townhalls.first = SimpleNamespace(position=Point2((10.0, 10.0)))
    bot.start_location = Point2((10.0, 10.0))
    bot.state = SimpleNamespace(game_loop=200)
    bot.can_afford = MagicMock(return_value=True)

    ex = TeacherExecutor()
    ex._build_expand = AsyncMock()
    await ex._build(bot, UnitTypeId.ROACHWARREN)
    ex._build_expand.assert_awaited_once()


@pytest.mark.asyncio
async def test_executor_forces_zero_gas_quota_pre_natural():
    bot = MagicMock()
    bot._teacher_pre_natural = True
    bot.workers = []
    bot.mineral_field = []
    bot.gas_buildings = []
    bot.structures = []
    bot.state = SimpleNamespace(game_loop=100)
    bot.vespene = 100

    ex = TeacherExecutor()
    ex.mining = MagicMock()
    ex.mining._gas_workers = {1, 2, 3}
    ex.mining.step = AsyncMock()
    ex.combat = MagicMock()
    await ex.apply(
        bot,
        None,
        [
            Command(
                command_type=CommandType.MINE_GAS,
                worker_count=3,
                target_pos=Point2((10.0, 10.0)),
            )
        ],
    )
    assert bot._gas_worker_quota == 0
    assert ex._gas_worker_quota == 0


@pytest.mark.asyncio
async def test_executor_refuses_second_extractor_when_capped():
    bot = MagicMock()
    bot._max_extractors = 1
    bot.workers = [MagicMock()]
    bot.vespene_geyser = [SimpleNamespace(position=Point2((5.0, 5.0)), tag=1)]
    bot.gas_buildings = []
    bot.can_afford = MagicMock(return_value=True)
    bot.state = SimpleNamespace(game_loop=200)

    ex = TeacherExecutor()
    ex._structure_count = MagicMock(return_value=1)
    ex._do = MagicMock()
    ex._pick_builder = MagicMock(return_value=bot.workers[0])

    await ex._build_extractor(bot)
    ex._do.assert_not_called()


def test_max_extractors_for_reads_bot_attr():
    bot = SimpleNamespace(_max_extractors=1)
    assert _max_extractors_for(bot) == 1
    bot2 = SimpleNamespace(_max_extractors=3)
    assert _max_extractors_for(bot2) == 3
