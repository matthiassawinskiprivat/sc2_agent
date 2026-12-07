"""Queens train on the hatch with the fewest nearby Queens (one per base)."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2

from src.runtime.mining_controller import NoOpMiningController
from src.teacher.executor import TeacherExecutor, select_queen_train_hatch


def _hatch(*, tag: int, x: float, y: float, idle: bool = True):
    h = MagicMock()
    h.tag = tag
    h.type_id = UnitTypeId.HATCHERY
    h.position = Point2((x, y))
    h.is_idle = idle
    h.train = MagicMock(return_value=f"train_queen_{tag}")
    h.distance_to = lambda other, _p=Point2((x, y)): _p.distance_to(
        other if isinstance(other, Point2) else other.position
    )
    return h


def _queen(*, tag: int, x: float, y: float):
    q = MagicMock()
    q.tag = tag
    q.type_id = UnitTypeId.QUEEN
    q.position = Point2((x, y))
    return q


def test_select_queen_hatch_prefers_natural_without_queen():
    main = _hatch(tag=1, x=20.0, y=20.0)
    natural = _hatch(tag=2, x=40.0, y=20.0)
    queen_main = _queen(tag=10, x=21.0, y=20.0)
    units = MagicMock()
    units.side_effect = lambda tid: [queen_main] if tid == UnitTypeId.QUEEN else []
    townhalls = MagicMock()
    townhalls.ready = [main, natural]
    bot = SimpleNamespace(
        townhalls=townhalls,
        units=units,
        start_location=Point2((20.0, 20.0)),
    )
    assert select_queen_train_hatch(bot) is natural


@pytest.mark.asyncio
async def test_train_queen_uses_natural_when_main_already_has_one():
    main = _hatch(tag=1, x=20.0, y=20.0)
    natural = _hatch(tag=2, x=40.0, y=20.0)
    queen_main = _queen(tag=10, x=21.0, y=20.0)
    units = MagicMock()
    units.side_effect = lambda tid: [queen_main] if tid == UnitTypeId.QUEEN else []
    townhalls = MagicMock()
    townhalls.ready = [main, natural]
    bot = SimpleNamespace(
        townhalls=townhalls,
        units=units,
        start_location=Point2((20.0, 20.0)),
        minerals=150,
        vespene=0,
        supply_left=4,
        can_afford=MagicMock(return_value=True),
        do=MagicMock(),
        larva=MagicMock(),
    )
    ex = TeacherExecutor(mining=NoOpMiningController())
    await ex._train(bot, UnitTypeId.QUEEN)
    natural.train.assert_called_once_with(UnitTypeId.QUEEN)
    main.train.assert_not_called()
