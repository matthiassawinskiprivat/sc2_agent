"""Hard BO phase lock: never gas→warren→lair on 1-base after switch."""

import pytest
from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from src.agent.commands import Command, CommandType
from src.teacher.bo_phase import (
    RoachTransitionPhase,
    enforce_roach_transition,
    game_townhalls_started,
    roach_transition_phase,
)
from src.teacher.executor import TeacherExecutor
from src.teacher.kernel import TeacherKernel
from src.teacher.strategy import make_switcher
from src.teacher.world_state import WorldState


def _one_base(**kwargs) -> WorldState:
    base = dict(
        minerals=200,
        vespene=100,
        larva=4,
        supply_left=12,
        unit_counts={"DRONE": 14, "QUEEN": 1, "ZERGLING": 12},
        structure_counts={
            "HATCHERY": 1,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
        },
        townhall_count=1,
        expansion_slots=8,
        game_loop=3000,
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
    )
    base.update(kwargs)
    return WorldState(**base)


def test_speculative_expand_latch_does_not_count_as_started():
    """Drone walking to hatch must not unlock warren/gas gates."""
    world = _one_base(
        issued_counts={"HATCHERY": 1},
        pending_counts={"HATCHERY": 1},  # combined total() still sees it
        game_pending_counts={},
    )
    assert world.townhalls_started() == 1
    assert world.townhalls_committed() == 2
    assert game_townhalls_started(world) == 1
    assert roach_transition_phase(world) == RoachTransitionPhase.PRE_EXPAND


def test_game_morphing_hatch_unlocks_saturate_phase():
    world = _one_base(
        unit_counts={"DRONE": 15},
        game_pending_counts={"HATCHERY": 1},
        pending_counts={"HATCHERY": 1},
    )
    assert world.townhalls_started() == 2
    assert roach_transition_phase(world) == RoachTransitionPhase.SATURATE


def test_enforce_pre_expand_zeros_gas_and_redirects_warren():
    world = _one_base(vespene=100)
    warren = Command(
        command_type=CommandType.BUILD,
        unit_type_id=UnitTypeId.ROACHWARREN,
        target_pos=Point2((10.0, 10.0)),
    )
    gas, macro = enforce_roach_transition(
        world, gas_workers=3, macro=warren
    )
    assert gas == 0
    assert macro is not None
    assert macro.command_type in (CommandType.EXPAND, CommandType.BUILD)
    if macro.command_type == CommandType.BUILD:
        assert macro.unit_type_id == UnitTypeId.HATCHERY
    else:
        assert macro.unit_type_id == UnitTypeId.HATCHERY


def test_kernel_post_switch_never_emits_warren_or_gas_on_one_base():
    """Live bug: switch → open gas → warren → lair on 1 Hatchery."""
    switcher = make_switcher("roach_transition")
    kernel = TeacherKernel(switcher=switcher)
    # Speculative expand latch present — still must stay PRE_EXPAND.
    world = _one_base(
        minerals=350,
        vespene=100,
        issued_counts={"HATCHERY": 1},
        pending_counts={"HATCHERY": 1},
        game_pending_counts={},
    )
    result = kernel.step(world)
    assert result.economy_intent is not None
    assert result.economy_intent.gas_workers == 0
    assert roach_transition_phase(world) == RoachTransitionPhase.PRE_EXPAND
    gas = [c for c in result.standing if c.command_type == CommandType.MINE_GAS]
    assert gas and gas[0].worker_count == 0
    if result.macro is not None and result.macro.command_type == CommandType.BUILD:
        assert result.macro.unit_type_id.name not in ("ROACHWARREN", "LAIR")


def test_kernel_blocks_warren_until_saturate_complete():
    switcher = make_switcher("roach_transition")
    kernel = TeacherKernel(switcher=switcher)
    world = _one_base(
        minerals=400,
        vespene=120,
        unit_counts={"DRONE": 18, "QUEEN": 1},
        structure_counts={
            "HATCHERY": 2,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
        },
        townhall_count=2,
    )
    assert roach_transition_phase(world) == RoachTransitionPhase.SATURATE
    result = kernel.step(world)
    assert result.economy_intent is not None
    assert result.economy_intent.gas_workers == 0
    assert result.economy_intent.drone_cap == 20
    gas = [c for c in result.standing if c.command_type == CommandType.MINE_GAS]
    assert gas and gas[0].worker_count == 0
    if result.macro is not None and result.macro.command_type == CommandType.BUILD:
        assert result.macro.unit_type_id.name not in ("ROACHWARREN", "LAIR")


def test_warren_drone_spend_keeps_roach_ball_gas():
    """Regression: morphing warren (19 drones) must not SATURATE→gas=0."""
    world = _one_base(
        minerals=400,
        vespene=0,
        unit_counts={"DRONE": 19, "QUEEN": 2},
        structure_counts={
            "HATCHERY": 2,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
            "ROACHWARREN": 1,
        },
        townhall_count=2,
    )
    assert roach_transition_phase(world) == RoachTransitionPhase.ROACH_BALL
    gas, _ = enforce_roach_transition(world, gas_workers=0, macro=None)
    assert gas == 3
    switcher = make_switcher("roach_transition")
    kernel = TeacherKernel(switcher=switcher)
    result = kernel.step(world)
    assert result.economy_intent is not None
    assert result.economy_intent.gas_workers == 3
    gas_cmd = [
        c for c in result.standing if c.command_type == CommandType.MINE_GAS
    ]
    assert gas_cmd and gas_cmd[0].worker_count == 3


def test_warren_phase_opens_gas_after_mineral_saturate():
    """EXPAND_SATURATE_DRONES done → WARREN phase may mine gas for Roaches."""
    world = _one_base(
        minerals=400,
        vespene=0,
        unit_counts={"DRONE": 20, "QUEEN": 2},
        structure_counts={
            "HATCHERY": 2,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
        },
        townhall_count=2,
    )
    assert roach_transition_phase(world) == RoachTransitionPhase.WARREN
    gas, macro = enforce_roach_transition(world, gas_workers=3, macro=None)
    assert gas == 3
    switcher = make_switcher("roach_transition")
    kernel = TeacherKernel(switcher=switcher)
    result = kernel.step(world)
    assert result.economy_intent is not None
    assert result.economy_intent.primary_id == "warren"
    assert result.economy_intent.gas_workers == 3
    assert result.economy_intent.drone_cap == 20


def test_premature_third_does_not_inflate_saturate_or_block_warren():
    """3 Hatch + 20 drones, no warren → WARREN (not SATURATE flood) + strip EXPAND."""
    from src.teacher.economy_planner import MilestoneStatus, milestone_status
    from src.teacher.milestones import Milestone

    world = _one_base(
        minerals=600,
        vespene=0,
        unit_counts={"DRONE": 20, "QUEEN": 3},
        structure_counts={
            "HATCHERY": 3,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
        },
        townhall_count=3,
    )
    assert roach_transition_phase(world) == RoachTransitionPhase.WARREN
    expand = Command(
        command_type=CommandType.EXPAND,
        unit_type_id=UnitTypeId.HATCHERY,
    )
    gas, macro = enforce_roach_transition(world, gas_workers=3, macro=expand)
    assert gas == 3
    assert macro is None
    sat = Milestone("saturate", "SATURATE")
    assert milestone_status(world, sat) == MilestoneStatus.DONE


def test_two_base_20_drones_is_warren_phase():
    """Rush eco stop: 20 drones unlocks warren (not 16×2=32)."""
    world = _one_base(
        minerals=400,
        vespene=0,
        unit_counts={"DRONE": 20, "QUEEN": 2},
        structure_counts={
            "HATCHERY": 2,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
        },
        townhall_count=2,
    )
    assert roach_transition_phase(world) == RoachTransitionPhase.WARREN
    under = _one_base(
        minerals=400,
        vespene=0,
        unit_counts={"DRONE": 19, "QUEEN": 2},
        structure_counts={
            "HATCHERY": 2,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
        },
        townhall_count=2,
    )
    assert roach_transition_phase(under) == RoachTransitionPhase.SATURATE


def test_roach_ball_blocks_lair_until_twenty_ready():
    world = _one_base(
        minerals=400,
        vespene=120,
        unit_counts={"DRONE": 35, "QUEEN": 2, "ROACH": 8},
        structure_counts={
            "HATCHERY": 2,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
            "ROACHWARREN": 1,
        },
        townhall_count=2,
    )
    assert roach_transition_phase(world) == RoachTransitionPhase.ROACH_BALL
    lair = Command(
        command_type=CommandType.BUILD,
        unit_type_id=UnitTypeId.LAIR,
        target_pos=Point2((10.0, 10.0)),
    )
    gas, macro = enforce_roach_transition(world, gas_workers=3, macro=lair)
    assert gas <= 3
    assert macro is None


def test_lair_phase_after_twenty_roaches():
    world = _one_base(
        minerals=400,
        vespene=120,
        unit_counts={"DRONE": 35, "QUEEN": 2, "ROACH": 20},
        structure_counts={
            "HATCHERY": 2,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
            "ROACHWARREN": 1,
        },
        townhall_count=2,
    )
    assert roach_transition_phase(world) == RoachTransitionPhase.LAIR


def test_executor_allows_lair_when_warren_started_even_under_drone_cap():
    """
    Lair must not stay chat-blocked when drones dip below EXPAND_SATURATE_DRONES
    after the warren is already started (militia deaths / morph spend).
    """
    from src.teacher.bo_phase import (
        executor_blocks_lair_pre_roach_ball,
        executor_blocks_warren_pre_saturate,
    )

    bot = MagicMock()
    bot._teacher_strategy = "roach_contain"
    bot.townhalls = [
        SimpleNamespace(is_ready=True, type_id=UnitTypeId.HATCHERY),
        SimpleNamespace(is_ready=True, type_id=UnitTypeId.HATCHERY),
    ]
    bot.structures = [
        SimpleNamespace(type_id=UnitTypeId.ROACHWARREN, is_ready=True),
    ]
    bot.units = [
        SimpleNamespace(type_id=UnitTypeId.ROACH, is_ready=True) for _ in range(20)
    ]
    bot.workers = [MagicMock() for _ in range(15)]  # under saturate stop
    bot.already_pending = MagicMock(return_value=0)

    assert executor_blocks_warren_pre_saturate(bot) is False
    assert executor_blocks_lair_pre_roach_ball(bot) is False


def test_executor_still_blocks_warren_before_saturate_without_warren():
    from src.teacher.bo_phase import executor_blocks_warren_pre_saturate

    bot = MagicMock()
    bot._teacher_strategy = "roach_transition"
    bot.townhalls = [
        SimpleNamespace(is_ready=True, type_id=UnitTypeId.HATCHERY),
        SimpleNamespace(is_ready=True, type_id=UnitTypeId.HATCHERY),
    ]
    bot.structures = []
    bot.already_pending = MagicMock(return_value=0)
    bot.workers = [MagicMock() for _ in range(18)]
    assert executor_blocks_warren_pre_saturate(bot) is True


def test_executor_allows_third_when_lair_pending_matches_army_tech():
    """
    Regression: planner ARMY_TECH uses pending Lair; executor used to require
    finished LAIR type_id → every-frame 'Block HATCHERY 3rd' console flood.
    """
    from src.teacher.bo_phase import executor_blocks_third_pre_army_tech

    bot = MagicMock()
    bot._teacher_strategy = "roach_contain"
    bot.townhalls = [
        SimpleNamespace(is_ready=True, type_id=UnitTypeId.HATCHERY),
        SimpleNamespace(is_ready=True, type_id=UnitTypeId.HATCHERY),
    ]
    bot.structures = [
        SimpleNamespace(type_id=UnitTypeId.ROACHWARREN, is_ready=True),
    ]
    bot.units = [
        SimpleNamespace(type_id=UnitTypeId.ROACH, is_ready=True) for _ in range(20)
    ]
    bot.already_pending = MagicMock(
        side_effect=lambda tid: 1 if tid == UnitTypeId.LAIR else 0
    )
    assert executor_blocks_third_pre_army_tech(bot) is False


def test_executor_counts_burrowed_roaches_for_third_and_lair_gates():
    from src.teacher.bo_phase import (
        executor_blocks_lair_pre_roach_ball,
        executor_blocks_third_pre_army_tech,
    )

    bot = MagicMock()
    bot._teacher_strategy = "roach_transition"
    bot.townhalls = [
        SimpleNamespace(is_ready=True, type_id=UnitTypeId.HATCHERY),
        SimpleNamespace(is_ready=True, type_id=UnitTypeId.HATCHERY),
    ]
    bot.structures = [
        SimpleNamespace(type_id=UnitTypeId.ROACHWARREN, is_ready=True),
        SimpleNamespace(type_id=UnitTypeId.LAIR, is_ready=False),
    ]
    bot.units = [
        SimpleNamespace(type_id=UnitTypeId.ROACHBURROWED, is_ready=True)
        for _ in range(20)
    ]
    bot.already_pending = MagicMock(return_value=0)
    assert executor_blocks_lair_pre_roach_ball(bot) is False
    assert executor_blocks_third_pre_army_tech(bot) is False


def test_executor_still_blocks_third_before_lair_started():
    from src.teacher.bo_phase import executor_blocks_third_pre_army_tech

    bot = MagicMock()
    bot._teacher_strategy = "roach_contain"
    bot._needs_base_replace = False  # no E4 bypass
    bot.townhalls = [
        SimpleNamespace(is_ready=True, type_id=UnitTypeId.HATCHERY),
        SimpleNamespace(is_ready=True, type_id=UnitTypeId.HATCHERY),
    ]
    bot.structures = [
        SimpleNamespace(type_id=UnitTypeId.ROACHWARREN, is_ready=True),
    ]
    bot.units = [
        SimpleNamespace(type_id=UnitTypeId.ROACH, is_ready=True) for _ in range(20)
    ]
    bot.already_pending = MagicMock(return_value=0)
    assert executor_blocks_third_pre_army_tech(bot) is True


@pytest.mark.asyncio
async def test_third_hatch_block_goes_to_debounced_intent_chat_not_console():
    """Blocked 3rd Hatch must chat once, not logger.info every frame."""
    bot = MagicMock()
    bot._teacher_strategy = "roach_contain"
    bot._needs_base_replace = False  # no E4 bypass
    bot._intent_chat = AsyncMock()
    bot.townhalls = [
        SimpleNamespace(is_ready=True, type_id=UnitTypeId.HATCHERY),
        SimpleNamespace(is_ready=True, type_id=UnitTypeId.HATCHERY),
    ]
    bot.structures = [
        SimpleNamespace(type_id=UnitTypeId.ROACHWARREN, is_ready=True),
    ]
    bot.units = [
        SimpleNamespace(type_id=UnitTypeId.ROACH, is_ready=True) for _ in range(20)
    ]
    bot.already_pending = MagicMock(return_value=0)
    bot.state = SimpleNamespace(game_loop=1000)
    bot.can_afford = MagicMock(return_value=True)
    bot.expansion_locations_list = [Point2((50.0, 50.0))]

    ex = TeacherExecutor()
    for _ in range(5):
        await ex._build_expand(bot)

    bot._intent_chat.assert_awaited_once()
    assert "block HATCHERY 3rd" in bot._intent_chat.await_args.args[0]


@pytest.mark.asyncio
async def test_executor_blocks_warren_on_live_one_base_even_without_flag():
    bot = MagicMock()
    bot._teacher_strategy = "roach_transition"
    bot._teacher_pre_natural = False  # stale / wrong flag
    bot._max_extractors = 1
    bot._intent_chat = AsyncMock()
    th = SimpleNamespace(
        position=Point2((10.0, 10.0)), is_ready=True, type_id=UnitTypeId.HATCHERY
    )
    bot.townhalls = [th]
    bot.workers = [MagicMock()]
    bot.start_location = Point2((10.0, 10.0))
    bot.state = SimpleNamespace(game_loop=200)
    bot.can_afford = MagicMock(return_value=True)
    bot.gas_buildings = []

    ex = TeacherExecutor()
    ex._build_expand = AsyncMock()
    await ex._build(bot, UnitTypeId.ROACHWARREN)
    ex._build_expand.assert_awaited_once()
    bot._intent_chat.assert_awaited()


@pytest.mark.asyncio
async def test_executor_forces_gas_zero_on_contain_one_base():
    """roach_contain shares pre-expand gas=0 (live townhalls, not flag)."""
    bot = MagicMock()
    bot._teacher_strategy = "roach_contain"
    bot._teacher_pre_natural = False
    bot.townhalls = [
        SimpleNamespace(is_ready=True, type_id=UnitTypeId.HATCHERY)
    ]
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
    assert ex._gas_worker_quota == 0
    assert bot._gas_worker_quota == 0


@pytest.mark.asyncio
async def test_executor_forces_gas_zero_from_live_townhalls():
    bot = MagicMock()
    bot._teacher_strategy = "roach_transition"
    bot._teacher_pre_natural = False
    bot.townhalls = [
        SimpleNamespace(is_ready=True, type_id=UnitTypeId.HATCHERY)
    ]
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
    assert ex._gas_worker_quota == 0
    assert bot._gas_worker_quota == 0
