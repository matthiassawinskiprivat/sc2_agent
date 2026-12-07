"""Teacher executor gas quota: reset each frame, hard-cap at 24 (8×3)."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from sc2.position import Point2

from src.agent.commands import Command, CommandType
from src.teacher.executor import TeacherExecutor


def test_executor_resets_gas_quota_when_mine_gas_absent():
    async def _run():
        ex = TeacherExecutor(mining=MagicMock())
        ex.mining.step = AsyncMock()
        ex.combat = MagicMock()
        bot = SimpleNamespace(
            workers=[],
            _gas_worker_quota=99,
        )
        # First frame: standing MINE_GAS with 3.
        await ex.apply(
            bot,
            None,
            [Command(command_type=CommandType.MINE_GAS, worker_count=3)],
        )
        assert bot._gas_worker_quota == 3
        assert ex._gas_worker_quota == 3

        # Second frame: no MINE_GAS standing → must clear (not sticky).
        await ex.apply(bot, None, [Command(command_type=CommandType.MINE, target_pos=Point2((0, 0)))])
        assert bot._gas_worker_quota == 0
        assert ex._gas_worker_quota == 0

    asyncio.run(_run())


def _bot_with_extractors(n: int):
    ready = MagicMock()
    ready.exists = True
    ready.__iter__ = lambda self, _n=n: iter([MagicMock() for _ in range(_n)])
    ready.__len__ = lambda self, _n=n: _n
    structs = MagicMock(return_value=ready)
    # structures(EXTRACTOR).ready → list of n
    ready_attr = MagicMock()
    ready_attr.exists = True
    ready_attr.__iter__ = lambda self, _n=n: iter([object() for _ in range(_n)])

    class _Ext:
        ready = ready_attr

        def __iter__(self):
            return iter([object() for _ in range(n)])

    bot = SimpleNamespace(workers=[], structures=MagicMock(return_value=_Ext()))
    return bot


def test_executor_caps_gas_quota_to_three_per_ready_extractor():
    async def _run():
        ex = TeacherExecutor(mining=MagicMock())
        ex.mining.step = AsyncMock()
        ex.combat = MagicMock()
        bot = _bot_with_extractors(1)
        await ex.apply(
            bot,
            None,
            [Command(command_type=CommandType.MINE_GAS, worker_count=99)],
        )
        # One ready extractor → hard cap 3 (not 24).
        assert bot._gas_worker_quota == 3

    asyncio.run(_run())


def test_executor_allows_twelve_gas_workers_for_four_extractors():
    async def _run():
        ex = TeacherExecutor(mining=MagicMock())
        ex.mining.step = AsyncMock()
        ex.combat = MagicMock()
        bot = _bot_with_extractors(4)
        await ex.apply(
            bot,
            None,
            [Command(command_type=CommandType.MINE_GAS, worker_count=12)],
        )
        assert bot._gas_worker_quota == 12

    asyncio.run(_run())
