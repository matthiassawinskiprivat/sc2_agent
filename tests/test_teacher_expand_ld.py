"""E1–E4: bank expand past 3 Hatch, oversat LD, expand when LD / low fields."""

import asyncio
from unittest.mock import AsyncMock, MagicMock

from sc2.position import Point2

from src.agent.commands import Command, CommandType
from src.runtime.mining_controller import (
    WORKERS_PER_MINERAL_FIELD,
    _collect_local_minerals,
    _distant_minerals,
    mining_line_status,
)
from src.teacher.economy_planner import MacroPreference, plan_economy
from src.teacher.executor import TeacherExecutor
from src.teacher.milestones import ROACH_TRANSITION_PIPELINE
from src.teacher.world_state import WorldState


def _army_tech_world(**overrides) -> WorldState:
    base = dict(
        minerals=800,
        vespene=200,
        larva=6,
        supply_left=40,
        unit_counts={"DRONE": 38, "ROACH": 25, "QUEEN": 2},
        structure_counts={
            "HATCHERY": 3,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 2,
            "ROACHWARREN": 1,
            "LAIR": 1,
        },
        townhall_count=3,
        upgrades={"GLIALRECONSTITUTION", "BURROW", "TUNNELINGCLAWS"},
        expansion_slots=10,
        enemy_expansion_slots=2,
    )
    base.update(overrides)
    return WorldState(**base)


def test_bank_expand_continues_past_three_hatch():
    """E1: 3+ Hatch + mineral bank → still EXPAND_BANK (no ceiling)."""
    # Larva empty / supply-blocked — otherwise E7 prefers army over expand.
    world = _army_tech_world(
        minerals=800, townhall_count=3, larva=0, supply_left=0
    )
    # drone_cap at 3 bases / 2 ext = 16*3+6 = 54 — raise drones to cap.
    world.unit_counts["DRONE"] = 54
    intent = plan_economy(world, ROACH_TRANSITION_PIPELINE, army_tech_ready=True)
    assert intent.macro_preference == MacroPreference.EXPAND_BANK


def test_oversat_drones_always_long_distance():
    """E2: more mineral drones than 2/field → needs_long_distance."""
    th = MagicMock()
    th.tag = 100
    th.position = Point2((0.0, 0.0))
    bot = MagicMock()
    bot.townhalls = [th]
    bot._gas_worker_quota = 0
    fields = []
    for i in range(8):
        m = MagicMock()
        m.tag = 10 + i
        m.mineral_contents = 1200
        m.distance_to = lambda p, _i=i: 5.0
        fields.append(m)
    bot.mineral_field = fields
    bot.all_units = []
    # 8 fields × 2 = 16 seats; 20 mineral drones → oversat.
    bot.workers = [MagicMock(tag=1000 + i) for i in range(20)]

    needs_ld, needs_replace = mining_line_status(bot, mineral_workers=20)
    assert needs_ld is True
    assert needs_replace is False
    local = _collect_local_minerals(bot)
    assert len(local) == 8
    distant = _distant_minerals(bot, local)
    # No distant patches in this fixture — oversat flag still fires.
    assert distant == []
    assert 20 > len(local) * WORKERS_PER_MINERAL_FIELD


def test_long_distance_makes_expand_top_priority():
    """E3: needs_long_distance + Hatch affordable → EXPAND_BANK ahead of army."""
    world = _army_tech_world(
        minerals=350,  # ≥ Hatch, < stranded-bank 500
        needs_long_distance=True,
        unit_counts={"DRONE": 54, "ROACH": 25, "QUEEN": 2},
    )
    intent = plan_economy(world, ROACH_TRANSITION_PIPELINE, army_tech_ready=True)
    assert intent.macro_preference == MacroPreference.EXPAND_BANK


def test_low_mineral_field_triggers_expand_replace():
    """E4: any local field < ~100 → needs_base_replace → EXPAND_BANK."""
    th = MagicMock()
    th.tag = 100
    th.position = Point2((0.0, 0.0))
    bot = MagicMock()
    bot.townhalls = [th]
    bot._gas_worker_quota = 0
    low = MagicMock()
    low.tag = 1
    low.mineral_contents = 80
    low.distance_to = lambda p: 5.0
    rich = MagicMock()
    rich.tag = 2
    rich.mineral_contents = 1200
    rich.distance_to = lambda p: 6.0
    bot.mineral_field = [low, rich]
    bot.all_units = []
    bot.workers = [MagicMock(tag=i) for i in range(4)]

    needs_ld, needs_replace = mining_line_status(bot, mineral_workers=4)
    assert needs_replace is True
    assert needs_ld is True

    world = _army_tech_world(
        minerals=400,
        needs_base_replace=True,
        needs_long_distance=True,
        unit_counts={"DRONE": 54, "ROACH": 25, "QUEEN": 2},
    )
    intent = plan_economy(world, ROACH_TRANSITION_PIPELINE, army_tech_ready=True)
    assert intent.macro_preference == MacroPreference.EXPAND_BANK


def test_e4_expand_beats_mineral_saturate_and_under_drone_cap():
    """
    E4: depleted field must expand even while MINERAL_SATURATE wants drones.

    Ultralove contain: SC2 'Mineral field depleted' mid-game, stayed on 2-base
    because drone-cap / mineral-sat held EXPAND_BANK off.
    """
    from src.teacher.milestones import ROACH_CONTAIN_PIPELINE

    world = WorldState(
        minerals=400,
        vespene=200,
        larva=4,
        supply_left=20,
        unit_counts={"DRONE": 23, "ROACH": 20, "QUEEN": 2},
        structure_counts={
            "HATCHERY": 1,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 3,
            "ROACHWARREN": 1,
            "LAIR": 1,
        },
        townhall_count=2,
        needs_base_replace=True,
        needs_long_distance=True,
        expansion_slots=4,
    )
    intent = plan_economy(world, ROACH_CONTAIN_PIPELINE, army_tech_ready=True)
    assert intent.macro_preference == MacroPreference.EXPAND_BANK


def test_e4_executor_allows_third_before_army_tech():
    """E4: executor must not refuse 3rd Hatch for unfinished Lair/ball."""
    from src.teacher.bo_phase import executor_blocks_third_pre_army_tech

    bot = MagicMock()
    bot._teacher_strategy = "roach_contain"
    bot._needs_base_replace = True
    bot.townhalls = [MagicMock(), MagicMock()]  # 2 bases
    # No warren / few Roaches / no Lair — ordinary gate would block.
    bot.structures = []
    bot.units = []
    bot.already_pending = MagicMock(return_value=0)
    assert executor_blocks_third_pre_army_tech(bot) is False

    bot._needs_base_replace = False
    assert executor_blocks_third_pre_army_tech(bot) is True


def test_e4_expand_allowed_on_single_extractor():
    """E4 income crisis: Hatch beats 'dual gas before expand' gate."""
    world = _army_tech_world(
        minerals=350,
        needs_base_replace=True,
        needs_long_distance=True,
        unit_counts={"DRONE": 54, "ROACH": 25, "QUEEN": 2},
        structure_counts={
            "HATCHERY": 3,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
            "ROACHWARREN": 1,
            "LAIR": 1,
        },
    )
    intent = plan_economy(world, ROACH_TRANSITION_PIPELINE, army_tech_ready=True)
    assert intent.macro_preference == MacroPreference.EXPAND_BANK


def test_e1_bank_expand_still_waits_for_dual_gas_when_not_urgent():
    """Ordinary E1 bank expand: still prefer 2nd extractor before Hatch."""
    world = _army_tech_world(
        minerals=800,
        needs_base_replace=False,
        needs_long_distance=False,
        unit_counts={"DRONE": 54, "ROACH": 25, "QUEEN": 2},
        structure_counts={
            "HATCHERY": 3,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
            "ROACHWARREN": 1,
            "LAIR": 1,
        },
    )
    intent = plan_economy(world, ROACH_TRANSITION_PIPELINE, army_tech_ready=True)
    assert intent.macro_preference != MacroPreference.EXPAND_BANK


def test_executor_allows_ld_when_oversat_even_if_banked():
    """E2: minerals ≥ 300 still allows LD when the line is oversaturated."""
    from types import SimpleNamespace

    th = SimpleNamespace(tag=100, position=Point2((0.0, 0.0)))
    fields = []
    for i in range(8):
        fields.append(
            SimpleNamespace(
                tag=10 + i,
                mineral_contents=1200,
                distance_to=lambda p, _i=i: 5.0,
            )
        )
    workers = []
    for i in range(20):
        w = MagicMock()
        w.tag = 1000 + i
        w.is_carrying_vespene = False
        w.is_carrying_minerals = False
        w.is_gathering = False
        w.is_idle = True
        w.orders = []
        w.order_target = None
        w.distance_to = lambda m, _i=i: 1.0
        workers.append(w)

    bot = SimpleNamespace(
        workers=workers,
        vespene=0,
        minerals=800,
        townhalls=[th],
        mineral_field=fields,
        all_units=[],
        _gas_worker_quota=0,
        do=MagicMock(),
    )
    # structures(EXTRACTOR).ready empty — skip gas force path.
    empty = MagicMock()
    empty.exists = False
    empty.ready = empty
    empty.__iter__ = lambda self: iter([])
    bot.structures = MagicMock(return_value=empty)

    async def _flag() -> bool:
        ex = TeacherExecutor(mining=MagicMock())
        ex.mining.step = AsyncMock()
        ex.combat = MagicMock()
        await ex.apply(
            bot,
            None,
            [Command(command_type=CommandType.MINE_GAS, worker_count=0)],
        )
        return bool(getattr(bot, "_allow_long_distance_mining", False))

    assert asyncio.run(_flag()) is True
