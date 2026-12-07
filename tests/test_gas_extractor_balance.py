"""Gas workers must fill the emptiest extractor (never 6-into-1)."""

from types import SimpleNamespace
from unittest.mock import MagicMock

from sc2.position import Point2

from src.runtime.speed_mining_controller import SpeedMiningController


def _ext(tag: int, pos: Point2, assigned: int):
    e = MagicMock()
    e.tag = tag
    e.position = pos
    e.assigned_harvesters = assigned
    e.distance_to = lambda p, _pos=pos: float(
        _pos.distance_to(getattr(p, "position", p))
    )
    return e


def test_pick_gas_extractor_prefers_emptier():
    ctrl = SpeedMiningController()
    full = _ext(1, Point2((0.0, 0.0)), assigned=3)
    empty = _ext(2, Point2((10.0, 0.0)), assigned=0)
    worker = MagicMock()
    worker.position = Point2((1.0, 0.0))  # closer to full
    worker.distance_to = lambda p: float(
        Point2((1.0, 0.0)).distance_to(getattr(p, "position", p))
    )
    picked = ctrl._pick_gas_extractor(worker, [full, empty])
    assert picked is empty


def test_pick_gas_extractor_skips_full_when_vacancy_exists():
    ctrl = SpeedMiningController()
    a = _ext(1, Point2((0.0, 0.0)), assigned=3)
    b = _ext(2, Point2((5.0, 0.0)), assigned=2)
    worker = MagicMock()
    worker.distance_to = lambda p: 0.0
    picked = ctrl._pick_gas_extractor(worker, [a, b])
    assert picked is b
