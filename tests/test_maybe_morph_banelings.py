"""Baneling morph runs every frame when nest+gas are up (non-macro)."""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2

from src.teacher.executor import TeacherExecutor


def test_maybe_morph_banelings_calls_morph_when_nest_and_gas():
    async def _run():
        bot = MagicMock()
        nest = MagicMock()
        nest.is_ready = True
        ready = MagicMock()
        ready.exists = True
        ready.__iter__ = lambda self: iter([nest])
        group = MagicMock()
        group.ready = ready
        bot.structures = MagicMock(return_value=group)
        bot.minerals = 200
        bot.vespene = 100

        ex = TeacherExecutor()
        ex._morph_banelings = AsyncMock()
        await ex._maybe_morph_banelings(bot)
        ex._morph_banelings.assert_awaited()
        assert ex._morph_banelings.await_args[0][1] == 4  # min(8, 100//25, 200//25)

    asyncio.run(_run())


def test_maybe_morph_banelings_skips_without_gas():
    async def _run():
        bot = MagicMock()
        nest = MagicMock()
        ready = MagicMock()
        ready.exists = True
        ready.__iter__ = lambda self: iter([nest])
        group = MagicMock()
        group.ready = ready
        bot.structures = MagicMock(return_value=group)
        bot.minerals = 200
        bot.vespene = 10

        ex = TeacherExecutor()
        ex._morph_banelings = AsyncMock()
        await ex._maybe_morph_banelings(bot)
        ex._morph_banelings.assert_not_awaited()

    asyncio.run(_run())


def test_morph_banelings_uses_real_ability_id():
    """Must use MORPHTOBANELING_BANELING (4121), not the dead alias 80."""
    from sc2.ids.ability_id import AbilityId

    async def _run():
        bot = MagicMock()
        bot.minerals = 200
        bot.vespene = 100
        bot.actions = []
        bot.unit_tags_received_action = set()
        bot.units = MagicMock()
        lings = []
        for i in range(10):
            ling = MagicMock()
            ling.tag = i + 1
            ling.type_id = UnitTypeId.ZERGLING
            ling.is_ready = True
            ling.side_effect = None
            # unit(ability) → command (mock path; real Units use UnitCommand)
            ling.__call__ = MagicMock(return_value=f"morph-{i}")
            lings.append(ling)
        ready = MagicMock()
        ready.__iter__ = lambda self: iter(lings)
        group = MagicMock()
        group.ready = ready
        bot.units = MagicMock(return_value=group)

        ex = TeacherExecutor()
        calls = []
        bot.do = MagicMock(side_effect=lambda a, **_k: calls.append(a) or True)
        await ex._morph_banelings(bot, 3)
        assert len(calls) == 3
        for ling in lings[:3]:
            ling.assert_any_call(AbilityId.MORPHTOBANELING_BANELING)
        # Dead alias must never be used.
        for ling in lings:
            for c in ling.call_args_list:
                assert c.args[0] != AbilityId.MORPHZERGLINGTOBANELING_BANELING

    asyncio.run(_run())


def test_morph_banelings_lowers_reserve_when_gas_available():
    """With vespene≥100, reserve 2 so a small post-crush pack can still morph."""
    from sc2.ids.ability_id import AbilityId

    async def _run():
        bot = MagicMock()
        bot.minerals = 500
        bot.vespene = 150
        bot.actions = []
        bot.unit_tags_received_action = set()
        lings = []
        for i in range(5):
            ling = MagicMock()
            ling.tag = i + 1
            ling.type_id = UnitTypeId.ZERGLING
            ling.is_ready = True
            ling.__call__ = MagicMock(return_value=f"morph-{i}")
            lings.append(ling)
        ready = MagicMock()
        ready.__iter__ = lambda self: iter(lings)
        group = MagicMock()
        group.ready = ready
        bot.units = MagicMock(return_value=group)
        bot.do = MagicMock(return_value=True)

        ex = TeacherExecutor()
        await ex._morph_banelings(bot, 8)
        # 5 lings, reserve 2 → up to 3 morphs.
        assert bot.do.call_count == 3
        for ling in lings[:3]:
            ling.assert_any_call(AbilityId.MORPHTOBANELING_BANELING)
        assert not lings[3].called
        assert not lings[4].called

        # Low gas → reserve 4, so only 1 of 5 can morph.
        bot.vespene = 50
        bot.do.reset_mock()
        for ling in lings:
            ling.reset_mock()
            ling.__call__ = MagicMock(return_value=f"morph-{ling.tag}")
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

        class _Act:
            def __init__(self, tag):
                self.unit = MagicMock(tag=tag)

        bot.actions = [_Act(1), _Act(99), _Act(2)]

        lings = []
        for i in range(10):
            ling = MagicMock()
            ling.tag = i + 1
            ling.type_id = UnitTypeId.ZERGLING
            ling.is_ready = True
            ling.__call__ = MagicMock(return_value=f"morph-{i}")
            lings.append(ling)
        ready = MagicMock()
        ready.__iter__ = lambda self: iter(lings)
        group = MagicMock()
        group.ready = ready
        bot.units = MagicMock(return_value=group)
        bot.do = MagicMock(return_value=True)

        ex = TeacherExecutor()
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
