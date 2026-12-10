"""Tech buildings must not be double-queued while pending / just ordered."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2

from src.runtime.mining_controller import NoOpMiningController
from src.teacher.executor import TeacherExecutor


class _StructQuery:
    def __init__(self, amount: int):
        self.amount = amount


def _bot(*, structure_amount: int = 0, already_pending: int = 0, loop: int = 10):
    worker = MagicMock(name="worker")
    worker.tag = 7
    worker.is_idle = True
    worker.is_carrying_vespene = False
    worker.distance_to = MagicMock(return_value=1.0)
    worker.build = MagicMock(return_value="build_order")
    worker.build_gas = MagicMock(return_value="build_gas_order")

    workers = MagicMock()
    workers.__bool__.return_value = True
    workers.__iter__ = lambda self: iter([worker])
    workers.idle = MagicMock()
    workers.idle.__bool__.return_value = True
    workers.idle.first = worker
    workers.closest_to = MagicMock(return_value=worker)

    # Nest/warren placement needs a finished pool for creep/tech probes.
    pool = SimpleNamespace(
        type_id=UnitTypeId.SPAWNINGPOOL,
        position=Point2((24.0, 24.0)),
        tag=99,
    )

    def structures_call(unit_type=None):
        if unit_type is None:
            return [pool]
        if unit_type == UnitTypeId.SPAWNINGPOOL:
            q = _StructQuery(1)
            q.ready = [pool]
            q.__iter__ = lambda self: iter([pool])
            return q
        return _StructQuery(structure_amount)

    bot = SimpleNamespace(
        workers=workers,
        townhalls=MagicMock(),
        start_location=Point2((20.0, 20.0)),
        minerals=200,
        can_afford=MagicMock(return_value=True),
        do=MagicMock(),
        find_placement=AsyncMock(return_value=Point2((28.0, 22.0))),
        structures=structures_call,
        already_pending=MagicMock(return_value=already_pending),
        state=SimpleNamespace(game_loop=loop),
        mineral_field=[],
        vespene_geyser=[],
        gas_buildings=[],
        main_base_ramp=None,
        enemy_start_locations=[],
    )
    bot.townhalls.__bool__.return_value = True
    bot.townhalls.first = SimpleNamespace(position=Point2((20.0, 20.0)))
    return bot


@pytest.mark.asyncio
async def test_skips_second_roach_warren_after_issue():
    bot = _bot(structure_amount=0, already_pending=0, loop=5)
    ex = TeacherExecutor(mining=NoOpMiningController())
    await ex._build(bot, UnitTypeId.ROACHWARREN)
    assert bot.do.call_count == 1

    bot.state.game_loop = 15
    bot.already_pending.return_value = 0
    await ex._build(bot, UnitTypeId.ROACHWARREN)
    assert bot.do.call_count == 1


@pytest.mark.asyncio
async def test_skips_when_already_pending_warren():
    bot = _bot(structure_amount=0, already_pending=1, loop=20)
    ex = TeacherExecutor(mining=NoOpMiningController())
    await ex._build(bot, UnitTypeId.ROACHWARREN)
    assert bot.do.call_count == 0


@pytest.mark.asyncio
async def test_skips_when_warren_already_exists():
    bot = _bot(structure_amount=1, already_pending=0, loop=20)
    ex = TeacherExecutor(mining=NoOpMiningController())
    await ex._build(bot, UnitTypeId.ROACHWARREN)
    assert bot.do.call_count == 0


@pytest.mark.asyncio
async def test_skips_second_extractor_while_first_in_flight():
    from sc2.position import Point2

    bot = _bot(structure_amount=0, already_pending=0, loop=5)
    geyser = SimpleNamespace(position=Point2((25.0, 20.0)), tag=77, x=25.0, y=20.0)
    bot.vespene_geyser = [geyser]
    bot.gas_buildings = []
    bot.townhalls.first.position = Point2((20.0, 20.0))
    worker = bot.workers.idle.first
    worker.build_gas = MagicMock(return_value="build_gas_order")
    bot.workers.closest_to = MagicMock(return_value=worker)

    ex = TeacherExecutor(mining=NoOpMiningController())
    await ex._build(bot, UnitTypeId.EXTRACTOR)
    assert bot.do.call_count == 1
    assert UnitTypeId.EXTRACTOR.name in ex._build_issued_at

    bot.state.game_loop = 10
    await ex._build(bot, UnitTypeId.EXTRACTOR)
    assert bot.do.call_count == 1


@pytest.mark.asyncio
async def test_allows_second_extractor_after_first_ready():
    from sc2.position import Point2

    from src.teacher.executor import _BUILD_ORDER_GRACE_LOOPS

    bot = _bot(structure_amount=1, already_pending=1, loop=_BUILD_ORDER_GRACE_LOOPS + 5)
    g1 = SimpleNamespace(position=Point2((25.0, 20.0)), tag=77, x=25.0, y=20.0)
    g2 = SimpleNamespace(position=Point2((15.0, 20.0)), tag=78, x=15.0, y=20.0)
    bot.vespene_geyser = [g1, g2]
    bot.gas_buildings = [SimpleNamespace(position=Point2((25.0, 20.0)), tag=1)]
    bot.townhalls.first.position = Point2((20.0, 20.0))
    worker = bot.workers.idle.first
    worker.build_gas = MagicMock(return_value="build_gas_order")
    bot.workers.closest_to = MagicMock(return_value=worker)

    ex = TeacherExecutor(mining=NoOpMiningController())
    ex._build_issued_at[UnitTypeId.EXTRACTOR.name] = 0
    ex._sync_build_issued(bot)
    assert UnitTypeId.EXTRACTOR.name not in ex._build_issued_at
    await ex._build(bot, UnitTypeId.EXTRACTOR)
    assert bot.do.call_count == 1
    worker.build_gas.assert_called()
