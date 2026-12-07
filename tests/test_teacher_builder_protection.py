"""Build orders must not be overwritten by mining in the same step."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2

from src.agent.commands import Command, CommandType
from src.runtime.mining_controller import NoOpMiningController
from src.teacher.executor import TeacherExecutor


class _RecordingMining(NoOpMiningController):
    def __init__(self):
        self.last_tags = None

    async def step(self, bot, worker_tags):
        self.last_tags = set(worker_tags)


@pytest.mark.asyncio
async def test_mining_skips_worker_that_just_received_build_order():
    worker = MagicMock()
    worker.tag = 42
    worker.is_idle = True
    worker.is_carrying_vespene = False
    worker.build = MagicMock(return_value="build_order")
    worker.distance_to = MagicMock(return_value=1.0)

    workers = MagicMock()
    workers.__bool__.return_value = True
    workers.__iter__ = lambda self: iter([worker])
    workers.idle = MagicMock()
    workers.idle.__bool__.return_value = True
    workers.idle.first = worker

    bot = SimpleNamespace(
        workers=workers,
        townhalls=MagicMock(),
        start_location=Point2((20.0, 20.0)),
        can_afford=MagicMock(return_value=True),
        do=MagicMock(),
        find_placement=AsyncMock(return_value=Point2((24.0, 18.0))),
        structures=lambda *_a, **_k: SimpleNamespace(amount=0),
        already_pending=MagicMock(return_value=0),
        state=SimpleNamespace(game_loop=10),
        mineral_field=[],
        vespene_geyser=[],
        gas_buildings=[],
        main_base_ramp=None,
        enemy_start_locations=[],
    )
    bot.townhalls.__bool__.return_value = True
    bot.townhalls.first = SimpleNamespace(position=Point2((20.0, 20.0)))

    mining = _RecordingMining()
    ex = TeacherExecutor(mining=mining)
    cmd = Command(command_type=CommandType.BUILD, unit_type_id=UnitTypeId.SPAWNINGPOOL)
    await ex.apply(bot, cmd, standing=[])

    assert bot.do.call_count == 1
    assert mining.last_tags is not None
    assert 42 not in mining.last_tags
