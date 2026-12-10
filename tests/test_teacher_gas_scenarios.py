"""
Teacher gas scenario matrix regressions — source of truth: GAS_SCENARIOS.md.

Gate before merging gas / mining / BO gas-quota edits:

    pytest tests/test_teacher_gas_scenarios.py -q
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2

from src.teacher.bo_phase import RoachTransitionPhase, roach_transition_phase
from src.teacher.economy_planner import (
    MacroPreference,
    plan_economy,
    plan_economy_for_strategy,
)
from src.teacher.executor import TeacherExecutor
from src.teacher.gas_policy import WORKERS_PER_EXTRACTOR, gas_worker_cap
from src.teacher.milestones import ROACH_TRANSITION_PIPELINE
from src.teacher.world_state import WorldState


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _worker(tag: int, *, order_target=None):
    w = MagicMock()
    w.tag = tag
    w.position = Point2((1.0 + 0.1 * tag, 0.0))
    w.is_carrying_minerals = False
    w.is_carrying_vespene = False
    w.is_returning = False
    w.is_idle = False
    w.is_gathering = False
    w.is_ready = True
    w.type_id = UnitTypeId.DRONE
    w.order_target = order_target
    w.orders = []
    w.stop = MagicMock(return_value="stop")
    w.gather = MagicMock(return_value="gather")
    w.distance_to = lambda other, _p=w.position: (
        abs(_p.x - getattr(getattr(other, "position", other), "x", 0.0))
    )
    return w


def _bot_with_extractors(exts, *, mineral=True, townhalls=None):
    ready = MagicMock()
    ready.exists = True
    ready.__iter__ = lambda self, _e=exts: iter(_e)
    group = MagicMock()
    group.ready = ready
    group.exists = True
    bot = MagicMock()
    bot.structures = MagicMock(return_value=group)
    bot.gas_buildings = None
    bot.vespene_geyser = []
    bot.townhalls = [] if townhalls is None else townhalls
    if mineral:
        m = MagicMock()
        m.tag = 10
        m.position = Point2((0.0, 0.0))
        bot.mineral_field = [m]
    else:
        bot.mineral_field = []
    return bot


def _extractor(tag: int = 55, *, assigned: int = 0, x: float = 3.0):
    ext = MagicMock()
    ext.tag = tag
    ext.position = Point2((x, 3.0))
    ext.assigned_harvesters = assigned
    ext.is_ready = True
    ext.type_id = UnitTypeId.EXTRACTOR
    return ext


def _force(bot, quota: int, tags, sticky=None):
    ex = TeacherExecutor()
    ex._gas_worker_quota = quota
    if sticky is not None:
        ex.mining = SimpleNamespace(_gas_workers=set(sticky))
    else:
        ex.mining._gas_workers = set()
    ex._do = MagicMock()
    ex._force_gas_saturation(bot, set(tags))
    return ex


# ---------------------------------------------------------------------------
# Policy constant
# ---------------------------------------------------------------------------


def test_gas_worker_cap_never_exceeds_three_per_extractor():
    assert WORKERS_PER_EXTRACTOR == 3
    assert gas_worker_cap(3, 1) == 3
    assert gas_worker_cap(6, 1) == 3  # quota alone must not put 4 on one geyser
    assert gas_worker_cap(6, 2) == 6
    assert gas_worker_cap(0, 2) == 0
    assert gas_worker_cap(3, 0) == 0


# ---------------------------------------------------------------------------
# G1–G6 / G10–G12 — executor hammer
# ---------------------------------------------------------------------------


def test_g1_refills_empty_gas_despite_stale_assigned():
    """G1: stale assigned=3 with nobody mining must not block refill."""
    ext = _extractor(assigned=3)
    bot = _bot_with_extractors([ext], mineral=False)
    workers = [_worker(i) for i in range(1, 5)]
    for w in workers:
        w.is_idle = True
    bot.workers = workers
    ex = _force(bot, 3, {1, 2, 3, 4}, sticky=set())
    assert ex._do.call_count == 3


def test_g2_recruits_third_despite_sticky_ghost_when_assigned_not_full():
    """G2: 2 visible + ghost sticky, assigned=2 → recruit 3rd (ghosts don't block)."""
    ext = _extractor(assigned=2)
    bot = _bot_with_extractors([ext], mineral=False)
    visible = []
    for i in (1, 2):
        w = _worker(i, order_target=55)
        w.is_gathering = True
        visible.append(w)
    free = _worker(4)
    free.is_idle = True
    bot.workers = visible + [free]
    ex = _force(bot, 3, {1, 2, 3, 4}, sticky={1, 2, 3})
    assert ex._do.call_count == 1
    free.gather.assert_called()


def test_g13_does_not_recruit_when_assigned_already_three():
    """G13: 2 visible + assigned=3 → do not recruit (prevents persistent 4th)."""
    ext = _extractor(assigned=3)
    bot = _bot_with_extractors([ext], mineral=False)
    visible = []
    for i in (1, 2):
        w = _worker(i, order_target=55)
        w.is_gathering = True
        visible.append(w)
    free = _worker(4)
    free.is_idle = True
    bot.workers = visible + [free]
    ex = _force(bot, 3, {1, 2, 3, 4}, sticky={1, 2})
    free.gather.assert_not_called()
    assert ex._do.call_count == 0


def test_g3_trims_fourth_on_one_geyser_under_dual_quota():
    """G3: quota=6 with 2 extractors must still not leave 4 on one geyser."""
    e1 = _extractor(55, assigned=4, x=3.0)
    e2 = _extractor(56, assigned=0, x=20.0)
    bot = _bot_with_extractors([e1, e2])
    on_one = []
    for i in range(1, 5):
        w = _worker(i, order_target=55)
        w.is_gathering = True
        on_one.append(w)
    bot.workers = on_one
    ex = _force(bot, 6, {1, 2, 3, 4}, sticky={1, 2, 3, 4})
    assert ex._do.call_count == 2  # one surplus pulled off
    assert len(ex.mining._gas_workers) == 3


def test_g3_trims_fourth_on_single_extractor():
    """G3: quota=3 must yank a 4th off the opening extractor."""
    ext = _extractor(assigned=4)
    bot = _bot_with_extractors([ext])
    on_gas = []
    for i in range(1, 5):
        w = _worker(i, order_target=55)
        w.is_gathering = True
        on_gas.append(w)
    bot.workers = on_gas
    ex = _force(bot, 3, {1, 2, 3, 4}, sticky={1, 2, 3, 4})
    assert ex._do.call_count == 2
    assert len(ex.mining._gas_workers) == 3
    pulled = [w for w in on_gas if w.gather.called]
    assert len(pulled) == 1


def test_g4_returner_does_not_free_recruit_slot():
    """G4: 3 on gas + 1 returning → do not recruit a 5th."""
    ext = _extractor(assigned=3)
    bot = _bot_with_extractors([ext], mineral=False)
    on_ext = []
    for i in (1, 2, 3):
        w = _worker(i, order_target=55)
        w.is_gathering = True
        on_ext.append(w)
    ret = _worker(4)
    ret.is_carrying_vespene = True
    ret.is_returning = True
    free = _worker(5)
    free.is_idle = True
    bot.workers = on_ext + [ret, free]
    _force(bot, 3, {1, 2, 3, 4, 5}, sticky={1, 2, 3, 4})
    free.gather.assert_not_called()


def test_g5_quota_zero_returns_vespene_before_minerals():
    """G5: Metabolic Boost pull-off — deliver cargo, never freeze on minerals."""
    ext = _extractor(assigned=1)
    th = MagicMock()
    th.tag = 99
    th.position = Point2((0.0, 0.0))
    bot = _bot_with_extractors([ext], townhalls=[th])
    w = _worker(1, order_target=55)
    w.is_carrying_vespene = True
    w.return_resource = MagicMock(return_value="return")
    bot.workers = [w]
    ex = _force(bot, 0, {1}, sticky={1})
    w.gather.assert_not_called()
    w.stop.assert_not_called()
    assert ex._do.call_count == 1
    assert ex.mining._gas_workers == set()


def test_g6_quota_zero_pulls_empty_drones_to_minerals():
    """G6: expand / quota 0 — empty gas drones go to minerals."""
    ext = _extractor(assigned=3)
    bot = _bot_with_extractors([ext])
    mineral = bot.mineral_field[0]
    on_gas = [_worker(i, order_target=55) for i in range(1, 4)]
    for w in on_gas:
        w.is_gathering = True
    bot.workers = on_gas
    ex = _force(bot, 0, {1, 2, 3}, sticky={1, 2, 3})
    assert ex._do.call_count == 6
    assert ex.mining._gas_workers == set()
    for w in on_gas:
        w.gather.assert_called_with(mineral)


def test_g10_dual_gas_trims_surplus_no_reshuffle():
    """G10: quota 6 on 2 extractors — trim 7th, do not reshuffle."""
    exts = [_extractor(55, assigned=4, x=3.0), _extractor(56, assigned=4, x=6.0)]
    bot = _bot_with_extractors(exts)
    workers = []
    for i in range(1, 8):
        w = _worker(i, order_target=55 if i % 2 else 56)
        w.is_gathering = True
        workers.append(w)
    bot.workers = workers
    ex = _force(bot, 6, set(range(1, 8)), sticky=set(range(1, 8)))
    assert ex._do.call_count == 2
    assert len(ex.mining._gas_workers) == 6


def test_g11_mineral_miners_near_extractor_not_on_gas():
    """G11: mineral gather near extractor must not count as on-gas."""
    ext = _extractor(assigned=0)
    bot = _bot_with_extractors([ext], mineral=False)
    miners = []
    for i in range(1, 4):
        w = _worker(i, order_target=10)
        w.is_gathering = True
        w.position = Point2((3.0, 3.1))
        w.distance_to = lambda other, _p=w.position: 0.5
        miners.append(w)
    bot.workers = miners
    ex = _force(bot, 3, {1, 2, 3})
    assert ex._do.call_count == 6


def test_g12_geyser_order_target_counts_as_on_gas():
    """G12: SC2 geyser order_target counts as on-gas."""
    ext = _extractor(assigned=3)
    bot = _bot_with_extractors([ext], mineral=False)
    geyser = MagicMock()
    geyser.tag = 77
    geyser.position = Point2((3.0, 3.0))
    geyser.distance_to = lambda other: 0.5
    bot.vespene_geyser = [geyser]
    miners = []
    for i in range(1, 4):
        w = _worker(i, order_target=77)
        w.is_gathering = True
        miners.append(w)
    bot.workers = miners
    ex = _force(bot, 3, {1, 2, 3})
    ex._do.assert_not_called()


# ---------------------------------------------------------------------------
# G7–G9 — planner / phase lock
# ---------------------------------------------------------------------------


def test_g7_expand_and_saturate_force_zero_gas():
    """G7: expand + mid-saturate → gas_workers=0."""
    expand = WorldState(
        minerals=250,
        vespene=50,
        larva=3,
        supply_left=10,
        unit_counts={"DRONE": 12, "QUEEN": 1},
        structure_counts={"HATCHERY": 1, "SPAWNINGPOOL": 1, "EXTRACTOR": 1},
        townhall_count=1,
    )
    expand_intent = plan_economy(
        expand, ROACH_TRANSITION_PIPELINE, army_tech_ready=False, alternate_tick=0
    )
    assert expand_intent.primary_id == "expand_natural"
    assert expand_intent.gas_workers == 0

    saturate = WorldState(
        minerals=400,
        vespene=0,
        larva=4,
        supply_left=20,
        unit_counts={"DRONE": 18, "QUEEN": 2},
        structure_counts={
            "HATCHERY": 2,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
        },
        townhall_count=2,
    )
    assert roach_transition_phase(saturate) == RoachTransitionPhase.SATURATE
    sat_intent = plan_economy(
        saturate, ROACH_TRANSITION_PIPELINE, army_tech_ready=False, alternate_tick=0
    )
    assert sat_intent.primary_id == "saturate"
    assert sat_intent.gas_workers == 0
    assert sat_intent.drone_cap == 20


def test_g8_warren_started_exits_saturate_gas_fills():
    """G8: warren morph spent a drone → SATURATE done, gas=3, primary army."""
    world = WorldState(
        minerals=300,
        vespene=0,
        larva=4,
        supply_left=20,
        unit_counts={"DRONE": 19, "QUEEN": 2, "ROACH": 0},
        structure_counts={
            "HATCHERY": 2,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
            "ROACHWARREN": 1,
        },
        townhall_count=2,
    )
    assert roach_transition_phase(world) == RoachTransitionPhase.ROACH_BALL
    intent = plan_economy(
        world, ROACH_TRANSITION_PIPELINE, army_tech_ready=True, alternate_tick=0
    )
    assert intent.primary_id == "army_20"
    assert intent.gas_workers == 3


def test_g9_roach_ball_keeps_three_gas():
    """G9: spare gas bank after warren must not yank drones off gas."""
    world = WorldState(
        minerals=200,
        vespene=100,
        larva=4,
        supply_left=30,
        unit_counts={"DRONE": 35, "QUEEN": 2, "ROACH": 0},
        structure_counts={
            "HATCHERY": 2,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
            "ROACHWARREN": 1,
        },
        townhall_count=2,
    )
    intent = plan_economy(
        world, ROACH_TRANSITION_PIPELINE, army_tech_ready=True, alternate_tick=0
    )
    assert intent.primary_id == "army_20"
    assert intent.gas_workers == 3
    assert intent.macro_preference in (
        MacroPreference.ARMY,
        MacroPreference.DRONE,
        MacroPreference.PRIMARY,
    )


def test_g14_keeps_gas_when_minerals_high_and_vespene_banked():
    """G14: banked upgrade gas must not yank drones off extractors (minerals >1k)."""
    from src.teacher.kernel import TeacherKernel
    from src.teacher.milestones import ROACH_CONTAIN_PIPELINE
    from src.teacher.strategy import make_switcher

    world = WorldState(
        minerals=1500,
        vespene=200,
        larva=4,
        supply_left=40,
        unit_counts={"DRONE": 40, "QUEEN": 2, "ROACH": 25},
        structure_counts={
            "HATCHERY": 2,
            "LAIR": 1,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
            "ROACHWARREN": 1,
        },
        townhall_count=2,
        mineral_bank_gas_latched=True,
        game_loop=8000,
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
    )
    intent = plan_economy(
        world, ROACH_CONTAIN_PIPELINE, army_tech_ready=True, alternate_tick=0
    )
    assert intent.gas_workers >= 3
    assert intent.want_extractor is True

    kernel = TeacherKernel(switcher=make_switcher("roach_contain"))
    result = kernel.step(world)
    gas = [
        c for c in result.standing if c.command_type.name == "MINE_GAS"
    ]
    assert gas and int(gas[0].worker_count or 0) >= 3
    assert result.macro is not None
    assert result.macro.command_type.name == "BUILD"
    assert result.macro.unit_type_id.name == "EXTRACTOR"


def test_g14_mineral_bank_latch_keeps_second_extractor():
    """G14: once minerals exceeded 500, brief dip must not cancel dual-gas unlock."""
    from src.teacher.economy_planner import (
        _phase_max_extractors,
        bank_skew_allows_dual_gas,
    )
    from src.teacher.milestones import ROACH_TRANSITION_PIPELINE

    dipped = WorldState(
        minerals=400,
        vespene=80,
        unit_counts={"DRONE": 22, "QUEEN": 2, "ROACH": 10},
        structure_counts={
            "HATCHERY": 2,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
            "ROACHWARREN": 1,
        },
        townhall_count=2,
        mineral_bank_gas_latched=True,
    )
    assert bank_skew_allows_dual_gas(dipped) is True
    assert _phase_max_extractors(dipped, ROACH_TRANSITION_PIPELINE) == 2
    intent = plan_economy(dipped, ROACH_TRANSITION_PIPELINE, army_tech_ready=True)
    assert intent.want_extractor is True


def test_g19_critical_drones_force_zero_gas_even_after_warren():
    """G19: militia leftovers must mine minerals — warren fill must not win."""
    from src.teacher.bo_phase import saturate_gas_workers

    world = WorldState(
        minerals=25,
        vespene=80,
        larva=3,
        supply_left=20,
        unit_counts={"DRONE": 4, "QUEEN": 2, "ROACH": 0},
        structure_counts={
            "HATCHERY": 2,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
            "ROACHWARREN": 1,
        },
        townhall_count=2,
    )
    assert saturate_gas_workers(world) == 0
    intent = plan_economy(
        world, ROACH_TRANSITION_PIPELINE, army_tech_ready=True, alternate_tick=0
    )
    assert intent.gas_workers == 0
    assert intent.want_extractor is False


def test_g15_saturate_gas_fills_all_ready_extractors():
    """G15: do not hard-cap gas seats at 2 extractors when 3+ are ready."""
    from src.teacher.bo_phase import saturate_gas_workers

    world = WorldState(
        minerals=900,
        vespene=100,
        unit_counts={"DRONE": 40, "ROACH": 25, "QUEEN": 3},
        structure_counts={
            "HATCHERY": 3,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 3,
            "ROACHWARREN": 1,
            "LAIR": 1,
        },
        townhall_count=3,
    )
    assert saturate_gas_workers(world) == 9


def test_g15_phase_max_scales_extractors_with_bases():
    """G15: after Lair + bank, max extractors grows with bases (2 per Hatch)."""
    from src.teacher.economy_planner import _phase_max_extractors
    from src.teacher.milestones import ROACH_CONTAIN_PIPELINE

    world = WorldState(
        minerals=800,
        vespene=150,
        unit_counts={"DRONE": 50, "ROACH": 30, "QUEEN": 3},
        structure_counts={
            "HATCHERY": 3,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 3,
            "ROACHWARREN": 1,
            "LAIR": 1,
        },
        townhall_count=3,
        mineral_bank_gas_latched=True,
    )
    assert _phase_max_extractors(world, ROACH_CONTAIN_PIPELINE) == 6
    intent = plan_economy(world, ROACH_CONTAIN_PIPELINE, army_tech_ready=True)
    assert intent.gas_workers >= 9
    assert intent.want_extractor is True


def test_bank_expand_when_saturated_with_mineral_bank():
    """E1/E5: stranded minerals + no larva → EXPAND_BANK (no 3-Hatch ceiling)."""
    from src.teacher.milestones import ROACH_TRANSITION_PIPELINE

    world = WorldState(
        minerals=800,
        vespene=200,
        larva=0,  # E7: with larva, army wins — expand only when larva-starved
        supply_left=40,
        unit_counts={"DRONE": 38, "ROACH": 25, "QUEEN": 2},
        structure_counts={
            "HATCHERY": 2,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 2,
            "ROACHWARREN": 1,
            "LAIR": 1,
        },
        townhall_count=2,
        upgrades={"GLIALRECONSTITUTION", "BURROW", "TUNNELINGCLAWS"},
        expansion_slots=8,
        enemy_expansion_slots=2,
    )
    # drone_cap at 2 bases / 2 ext = 16*2+6 = 38
    intent = plan_economy(world, ROACH_TRANSITION_PIPELINE, army_tech_ready=True)
    assert intent.macro_preference == MacroPreference.EXPAND_BANK


def test_bane_gas_trio_through_expand():
    """G16: bane_transition keeps 3 gas drones through nest/expand."""
    from src.teacher.bo_phase import bane_gas_workers

    world = WorldState(
        minerals=200,
        vespene=40,
        larva=4,
        supply_left=20,
        unit_counts={"DRONE": 18, "QUEEN": 1, "ZERGLING": 10},
        structure_counts={
            "HATCHERY": 1,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
            "BANELINGNEST": 1,
        },
        townhall_count=1,
    )
    assert bane_gas_workers(world) == 3
    intent = plan_economy_for_strategy(world, "bane_transition")
    assert intent is not None and intent.gas_workers == 3


def test_bane_single_gas_until_hooks():
    """G17: no second geyser until Centrifugal Hooks finishes."""
    world = WorldState(
        minerals=600,
        vespene=100,
        larva=4,
        supply_left=30,
        unit_counts={"DRONE": 20, "QUEEN": 2, "ZERGLING": 24},
        structure_counts={
            "HATCHERY": 2,
            "LAIR": 1,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
            "BANELINGNEST": 1,
        },
        townhall_count=2,
    )
    intent = plan_economy_for_strategy(world, "bane_transition")
    assert intent is not None
    assert intent.want_extractor is False
    assert intent.gas_workers == 3


def test_bane_second_gas_after_hooks():
    """G18: second geyser unlocks after Hooks."""
    world = WorldState(
        minerals=600,
        vespene=200,
        larva=6,
        supply_left=40,
        unit_counts={"DRONE": 20, "QUEEN": 2, "ZERGLING": 40},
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
    intent = plan_economy_for_strategy(world, "bane_transition")
    assert intent is not None
    assert intent.want_extractor is True


def test_bane_no_gas_bleed_before_hooks():
    """G17: executor must not bleed gas bank before Hooks."""
    import asyncio
    from unittest.mock import AsyncMock

    from src.agent.commands import Command, CommandType

    async def _bleed_flag() -> bool:
        ex = TeacherExecutor(mining=MagicMock())
        ex.mining.step = AsyncMock()
        ex.combat = MagicMock()
        ready = MagicMock()
        ready.exists = True
        ready.__iter__ = lambda self: iter([object()])
        ready.__len__ = lambda self: 1
        group = MagicMock()
        group.ready = ready
        bot = MagicMock()
        bot.workers = []
        bot.vespene = 1200
        bot.minerals = 200
        bot.structures = MagicMock(return_value=group)
        bot.townhalls = []
        bot._teacher_strategy = "bane_transition"
        bot.state = SimpleNamespace(upgrades=set())
        await ex.apply(
            bot,
            None,
            [Command(command_type=CommandType.MINE_GAS, worker_count=3)],
        )
        return bool(getattr(ex, "_gas_bleed_active", False))

    assert asyncio.run(_bleed_flag()) is False


def test_executor_long_distance_allow_follows_line_status_not_bank():
    """LD allow tracks oversat / empty-local — not minerals < 300 alone."""
    import asyncio
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from sc2.position import Point2

    from src.agent.commands import Command, CommandType

    async def _flag(*, minerals: int, workers: int, local_fields: int) -> bool:
        ex = TeacherExecutor(mining=MagicMock())
        ex.mining.step = AsyncMock()
        ex.combat = MagicMock()
        th = SimpleNamespace(tag=100, position=Point2((0.0, 0.0)))
        fields = [
            SimpleNamespace(
                tag=10 + i,
                mineral_contents=1200,
                distance_to=lambda p, _i=i: 5.0,
            )
            for i in range(local_fields)
        ]
        bot = MagicMock()
        bot.workers = [MagicMock(tag=1000 + i, is_constructing=False) for i in range(workers)]
        bot.vespene = 0
        bot.minerals = minerals
        bot.townhalls = [th]
        bot.mineral_field = fields
        bot.all_units = []
        bot._gas_worker_quota = 0
        empty = MagicMock()
        empty.exists = False
        empty.ready = empty
        empty.__iter__ = lambda self: iter([])
        bot.structures = MagicMock(return_value=empty)
        await ex.apply(
            bot,
            None,
            [Command(command_type=CommandType.MINE_GAS, worker_count=0)],
        )
        return bool(getattr(bot, "_allow_long_distance_mining", False))

    # Underfilled main + low bank must NOT open LD.
    assert asyncio.run(_flag(minerals=200, workers=10, local_fields=8)) is False
    # Oversat opens LD even with a Hatch bank.
    assert asyncio.run(_flag(minerals=800, workers=20, local_fields=8)) is True
    # Empty local with a Hatch standing → replace / LD bridge.
    assert asyncio.run(_flag(minerals=200, workers=5, local_fields=0)) is True
