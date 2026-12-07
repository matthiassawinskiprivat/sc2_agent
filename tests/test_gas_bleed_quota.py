"""Unused gas bank: force gas workers to 0 until the bank drains."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from src.agent.commands import Command, CommandType
from src.teacher.executor import TeacherExecutor, _GAS_BLEED_START, _GAS_BLEED_STOP


def _bot_with_extractors(n: int, *, vespene: int = 0):
    ready_attr = MagicMock()
    ready_attr.exists = True
    ready_attr.__iter__ = lambda self, _n=n: iter([object() for _ in range(_n)])
    ready_attr.__len__ = lambda self, _n=n: _n

    class _Ext:
        ready = ready_attr

        def __iter__(self):
            return iter([object() for _ in range(n)])

    return SimpleNamespace(
        workers=[],
        vespene=vespene,
        structures=MagicMock(return_value=_Ext()),
    )


def test_gas_bleed_forces_quota_zero_above_start():
    async def _run():
        ex = TeacherExecutor(mining=MagicMock())
        ex.mining.step = AsyncMock()
        ex.combat = MagicMock()
        bot = _bot_with_extractors(2, vespene=_GAS_BLEED_START + 100)
        await ex.apply(
            bot,
            None,
            [Command(command_type=CommandType.MINE_GAS, worker_count=6)],
        )
        assert ex._gas_bleed_active is True
        assert bot._gas_worker_quota == 0
        assert ex._gas_worker_quota == 0

    asyncio.run(_run())


def test_gas_bleed_hysteresis_holds_until_stop():
    async def _run():
        ex = TeacherExecutor(mining=MagicMock())
        ex.mining.step = AsyncMock()
        ex.combat = MagicMock()
        bot = _bot_with_extractors(2, vespene=_GAS_BLEED_START + 100)
        gas = [Command(command_type=CommandType.MINE_GAS, worker_count=6)]

        await ex.apply(bot, None, gas)
        assert bot._gas_worker_quota == 0

        # Mid-drain: still above stop threshold → stay bled.
        mid = (_GAS_BLEED_START + _GAS_BLEED_STOP) // 2
        bot.vespene = mid
        await ex.apply(bot, None, gas)
        assert ex._gas_bleed_active is True
        assert bot._gas_worker_quota == 0

        # Drained to stop → resume strategy quota (2 extractors → cap 6).
        bot.vespene = _GAS_BLEED_STOP
        await ex.apply(bot, None, gas)
        assert ex._gas_bleed_active is False
        assert bot._gas_worker_quota == 6

    asyncio.run(_run())


def test_gas_bleed_start_is_at_most_500():
    """Roach mid-game must not sit on a 1k unused gas bank."""
    assert _GAS_BLEED_START <= 500
    assert _GAS_BLEED_STOP < _GAS_BLEED_START


def test_g14_no_gas_bleed_when_minerals_high():
    """G14: stranded minerals (>500) cancel gas-bleed — keep mining for Roaches."""

    async def _run():
        ex = TeacherExecutor(mining=MagicMock())
        ex.mining.step = AsyncMock()
        ex.combat = MagicMock()
        bot = _bot_with_extractors(2, vespene=_GAS_BLEED_START + 100)
        bot.minerals = 1200
        await ex.apply(
            bot,
            None,
            [Command(command_type=CommandType.MINE_GAS, worker_count=6)],
        )
        assert ex._gas_bleed_active is False
        assert bot._gas_worker_quota == 6

    asyncio.run(_run())
