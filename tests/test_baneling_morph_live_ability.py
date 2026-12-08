"""Baneling morph must use live patch ability ids (not stale enum 4121)."""

import asyncio
from unittest.mock import AsyncMock, MagicMock

from sc2.ids.ability_id import AbilityId
from sc2.ids.unit_typeid import UnitTypeId

from src.runtime.stub_combat_controller import (
    StubCombatController,
    _is_morphing_baneling,
)
from src.teacher.executor import TeacherExecutor


def test_resolve_prefers_non_basic_query_ability():
    async def _run():
        bot = MagicMock()
        ling = MagicMock()
        ling.tag = 42

        class _Ab:
            def __init__(self, ability_id):
                self.ability_id = ability_id

        class _Block:
            abilities = [_Ab(23), _Ab(4119), _Ab(1)]

        class _Result:
            class query:
                abilities = [_Block()]

        client = MagicMock()
        client._execute = AsyncMock(return_value=_Result())
        bot.client = client

        ex = TeacherExecutor()
        aid = await ex._resolve_baneling_morph_ability_id(bot, ling)
        assert aid == 4119
        assert ex._baneling_morph_ability_id == 4119
        # Cached — no second query.
        client._execute.reset_mock()
        assert await ex._resolve_baneling_morph_ability_id(bot, ling) == 4119
        client._execute.assert_not_awaited()

    asyncio.run(_run())


def test_is_morphing_detects_live_ability_4119():
    order = MagicMock()
    order.ability = MagicMock()
    order.ability.name = "NULL_NULL"  # enum _missing_ path
    order.ability.exact_id = None
    order.ability.id = None
    order.ability.value = 4119
    u = MagicMock()
    u.type_id = UnitTypeId.ZERGLING
    u.orders = [order]
    assert _is_morphing_baneling(u) is True


def test_combat_skips_latched_morph_tags():
    bot = MagicMock()
    ling = MagicMock()
    ling.tag = 7
    ling.type_id = UnitTypeId.ZERGLING
    ling.is_structure = False
    ling.is_flying = False
    bot.units = MagicMock(return_value=[ling])
    bot.workers = []
    bot.townhalls = MagicMock()
    bot.townhalls.ready = []
    bot.start_location = None
    bot.unit_tags_received_action = set()

    combat = StubCombatController()
    combat.baneling_morph_tags = {7}
    # No combat command → would rally home, but latched ling must be excluded.
    issued = []
    bot.do = MagicMock(side_effect=lambda a: issued.append(a))

    # Minimal: apply with None should not order the latched ling.
    combat._iter_own_units = staticmethod(lambda b: [ling])
    combat._rally_army_home = MagicMock()
    combat.apply(bot, None)
    # Army filtered empty → rally called with empty army list.
    combat._rally_army_home.assert_called()
    args = combat._rally_army_home.call_args
    army_arg = args[0][1] if len(args[0]) > 1 else args[1].get("army")
    assert army_arg == []


def test_failed_nest_placement_does_not_fake_once_lock():
    async def _run():
        bot = MagicMock()
        bot.workers = [MagicMock(tag=1, is_idle=True, is_carrying_vespene=False)]
        bot.townhalls = MagicMock()
        bot.townhalls.first.position = MagicMock(x=20.0, y=20.0)
        bot.can_afford = MagicMock(return_value=True)
        bot.tech_requirement_progress = MagicMock(return_value=1.0)
        bot.do = MagicMock()
        bot.state = MagicMock(game_loop=1000)
        bot._intent_chat = AsyncMock()

        pool = MagicMock()
        pool.position = MagicMock(x=22.0, y=20.0)
        ready = MagicMock()
        ready.__iter__ = lambda self: iter([pool])
        group = MagicMock()
        group.ready = ready
        bot.structures = MagicMock(return_value=group)
        bot.can_place_single = AsyncMock(return_value=False)
        bot.find_placement = AsyncMock(return_value=None)

        ex = TeacherExecutor()
        ex._placement_near_point = MagicMock(
            return_value=MagicMock(x=21.0, y=20.0)
        )
        ex._should_skip_once_structure = MagicMock(return_value=False)

        await ex._build(bot, UnitTypeId.BANELINGNEST)
        assert "BANELINGNEST" not in ex._build_issued_at
        assert "BANELINGNEST" in ex._last_placement_try_loop
        bot._intent_chat.assert_awaited_once_with("no placement → BANELINGNEST")

        # Throttled: same warn window must not re-chat.
        bot.state.game_loop = 1100
        bot._intent_chat.reset_mock()
        await ex._build(bot, UnitTypeId.BANELINGNEST)
        bot._intent_chat.assert_not_awaited()

    asyncio.run(_run())
