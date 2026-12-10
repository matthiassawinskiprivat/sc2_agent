"""Baneling morph: nest+gas, gated by Centrifugal Hooks / under_threat (L40)."""

import asyncio
from unittest.mock import AsyncMock, MagicMock

from sc2.ids.ability_id import AbilityId
from sc2.ids.unit_typeid import UnitTypeId
from sc2.ids.upgrade_id import UpgradeId
from sc2.position import Point2
from sc2.unit_command import UnitCommand

from src.teacher.composition import unit_producible
from src.teacher.executor import TeacherExecutor, _RawAbilityId
from src.teacher.world_state import WorldState


def _lings(n: int, *, positions=None):
    lings = []
    for i in range(n):
        ling = MagicMock()
        ling.tag = i + 1
        ling.type_id = UnitTypeId.ZERGLING
        ling.is_ready = True
        ling.__call__ = MagicMock(return_value=f"morph-{i}")
        if positions is not None and i < len(positions):
            ling.position = positions[i]
        # object.__new__(UnitCommand) path needs a real-looking Unit class name
        # only when type(ling).__name__ == "Unit"; MagicMock is fine for raw path.
        lings.append(ling)
    ready = MagicMock()
    ready.__iter__ = lambda self: iter(lings)
    group = MagicMock()
    group.ready = ready
    return lings, group


def _bot_with_nest(*, minerals=200, vespene=100, hooks=False):
    bot = MagicMock()
    nest = MagicMock()
    nest.is_ready = True
    ready = MagicMock()
    ready.exists = True
    ready.__iter__ = lambda self: iter([nest])
    group = MagicMock()
    group.ready = ready
    bot.structures = MagicMock(return_value=group)
    bot.minerals = minerals
    bot.vespene = vespene
    bot.state = MagicMock()
    bot.state.upgrades = {UpgradeId.CENTRIFICALHOOKS} if hooks else set()
    return bot


def test_maybe_morph_banelings_allows_after_hooks():
    async def _run():
        bot = _bot_with_nest(hooks=True)
        ex = TeacherExecutor()
        ex._morph_banelings = AsyncMock()
        await ex._maybe_morph_banelings(bot, under_threat=False)
        ex._morph_banelings.assert_awaited()
        assert ex._morph_banelings.await_args[0][1] == 4  # min(8, 100//25, 200//25)

    asyncio.run(_run())


def test_maybe_morph_banelings_skips_before_hooks_without_threat():
    async def _run():
        bot = _bot_with_nest(hooks=False)
        ex = TeacherExecutor()
        ex._morph_banelings = AsyncMock()
        await ex._maybe_morph_banelings(bot, under_threat=False)
        ex._morph_banelings.assert_not_awaited()

    asyncio.run(_run())


def test_maybe_morph_banelings_allows_before_hooks_under_threat():
    async def _run():
        bot = _bot_with_nest(hooks=False)
        ex = TeacherExecutor()
        ex._morph_banelings = AsyncMock()
        await ex._maybe_morph_banelings(bot, under_threat=True)
        ex._morph_banelings.assert_awaited()

    asyncio.run(_run())


def test_baneling_not_producible_before_hooks_without_threat():
    world = WorldState(
        minerals=200,
        vespene=100,
        unit_counts={"ZERGLING": 12},
        structure_counts={"BANELINGNEST": 1},
        under_threat=False,
    )
    assert unit_producible(world, "BANELING") is False
    world.under_threat = True
    assert unit_producible(world, "BANELING") is True
    world.under_threat = False
    world.upgrades = {"CENTRIFICALHOOKS"}
    assert unit_producible(world, "BANELING") is True


def test_maybe_morph_banelings_skips_without_gas():
    async def _run():
        bot = _bot_with_nest(vespene=10, hooks=True)
        ex = TeacherExecutor()
        ex._morph_banelings = AsyncMock()
        await ex._maybe_morph_banelings(bot)
        ex._morph_banelings.assert_not_awaited()

    asyncio.run(_run())


def test_morph_banelings_prefers_home_lings_not_enemy_base():
    """L46: morph near-Hatch Lings; leave tip Lings in the enemy base alone."""

    async def _run():
        home = Point2((10.0, 10.0))
        enemy = Point2((100.0, 100.0))
        th = MagicMock()
        th.position = home
        bot = MagicMock()
        bot.minerals = 500
        bot.vespene = 200
        bot.actions = []
        bot.unit_tags_received_action = set()
        bot.client = None
        bot.townhalls = [th]
        bot.enemy_start_locations = [enemy]
        # Tags 1–4 home; 5–8 already in the enemy main.
        positions = [
            Point2((12.0 + i, 10.0)) for i in range(4)
        ] + [Point2((95.0 + i, 100.0)) for i in range(4)]
        lings, group = _lings(8, positions=positions)
        bot.units = MagicMock(return_value=group)
        bot.do = MagicMock(return_value=True)

        ex = TeacherExecutor()
        ex._baneling_morph_ability_id = 4119
        await ex._morph_banelings(bot, 8)
        # Reserve 2 of 8 → can morph 6, but only 4 home candidates.
        assert set(ex._baneling_morph_until) == {1, 2, 3, 4}
        assert {5, 6, 7, 8}.isdisjoint(ex._baneling_morph_until)

    asyncio.run(_run())


def test_morph_banelings_uses_live_query_ability_id():
    """Prefer raw available-ability id (4119) over stale enum 4121."""

    async def _run():
        bot = MagicMock()
        bot.minerals = 200
        bot.vespene = 100
        bot.actions = []
        bot.unit_tags_received_action = set()
        bot.client = None  # force cached / game_data path below
        lings, group = _lings(10)
        bot.units = MagicMock(return_value=group)

        ex = TeacherExecutor()
        ex._baneling_morph_ability_id = 4119
        calls = []
        bot.do = MagicMock(side_effect=lambda a, **_k: calls.append(a) or True)
        await ex._morph_banelings(bot, 3)
        assert len(calls) == 3
        for cmd in calls:
            assert isinstance(cmd, UnitCommand)
            assert int(cmd.ability.value) == 4119
            assert not isinstance(cmd.ability, AbilityId)

    asyncio.run(_run())


def test_morph_banelings_lowers_reserve_when_gas_available():
    """With vespene≥100, reserve 2 so a small post-crush pack can still morph."""

    async def _run():
        bot = MagicMock()
        bot.minerals = 500
        bot.vespene = 150
        bot.actions = []
        bot.unit_tags_received_action = set()
        bot.client = None
        lings, group = _lings(5)
        bot.units = MagicMock(return_value=group)
        bot.do = MagicMock(return_value=True)

        ex = TeacherExecutor()
        ex._baneling_morph_ability_id = 4119
        await ex._morph_banelings(bot, 8)
        # 5 lings, reserve 2 → up to 3 morphs.
        assert bot.do.call_count == 3
        assert set(ex._baneling_morph_until) == {1, 2, 3}

        # Low gas → reserve 4, so only 1 of 5 can morph (latched tags skipped).
        bot.vespene = 50
        bot.do.reset_mock()
        ex._baneling_morph_until.clear()
        await ex._morph_banelings(bot, 8)
        assert bot.do.call_count == 1

    asyncio.run(_run())


def test_morph_banelings_strips_pending_combat_actions():
    """Same-frame combat orders for morph targets must be cleared."""

    async def _run():
        bot = MagicMock()
        bot.minerals = 200
        bot.vespene = 100
        bot.unit_tags_received_action = {1, 2, 99}
        bot.client = None

        class _Act:
            def __init__(self, tag):
                self.unit = MagicMock(tag=tag)

        bot.actions = [_Act(1), _Act(99), _Act(2)]
        lings, group = _lings(10)
        bot.units = MagicMock(return_value=group)
        bot.do = MagicMock(return_value=True)

        ex = TeacherExecutor()
        ex._baneling_morph_ability_id = 4119
        await ex._morph_banelings(bot, 2)
        remaining_tags = {int(a.unit.tag) for a in bot.actions}
        assert 1 not in remaining_tags
        assert 2 not in remaining_tags
        assert 99 in remaining_tags
        assert 1 not in bot.unit_tags_received_action
        assert 2 not in bot.unit_tags_received_action
        assert 99 in bot.unit_tags_received_action

    asyncio.run(_run())


def test_apply_morphs_banelings_before_combat():
    """Morph before combat; combat skips unit_tags_received_action."""

    async def _run():
        bot = MagicMock()
        bot.workers = []
        order = []

        ex = TeacherExecutor()
        ex.mining = MagicMock()
        ex.mining.step = AsyncMock()
        ex.combat = MagicMock()
        ex.combat.apply = MagicMock(side_effect=lambda *_a, **_k: order.append("combat"))
        ex.combat.all_in_active = False
        ex._maybe_morph_banelings = AsyncMock(
            side_effect=lambda *_a, **_k: order.append("morph")
        )
        ex._force_gas_saturation = MagicMock()
        ex._direct_scout_overlords = MagicMock()
        ex._sync_build_issued = MagicMock()
        ex._evacuate_builders = MagicMock()
        ex._ready_extractors = MagicMock(return_value=[])
        ex._gas_order_tags = MagicMock(return_value=set())

        await ex.apply(bot, macro=None, standing=[])
        assert order == ["morph", "combat"]

    asyncio.run(_run())


def test_raw_ability_id_value_for_combine_actions():
    raw = _RawAbilityId(4119)
    assert raw.value == 4119
    assert raw == _RawAbilityId(4119)
    assert raw != AbilityId.MORPHTOBANELING_BANELING
