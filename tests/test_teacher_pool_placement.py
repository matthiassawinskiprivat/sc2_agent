"""Spawning pool + perimeter tech anchors."""

from types import SimpleNamespace

from sc2.position import Point2

from src.teacher.executor import perimeter_building_anchor, spawning_pool_anchor


def _pt(x: float, y: float):
    return SimpleNamespace(position=Point2((x, y)), x=x, y=y)


def test_pool_anchor_between_hatch_and_gas():
    hatch = Point2((20.0, 20.0))
    gas = Point2((32.0, 20.0))  # east of hatch
    minerals = [_pt(20.0, 28.0), _pt(22.0, 28.0)]  # north mineral line

    anchor = spawning_pool_anchor(hatch=hatch, gas=gas, minerals=minerals)

    # Along hatch→gas (x increases), not past the geyser.
    assert hatch.x < anchor.x < gas.x
    # Nudged away from minerals (south of hatch–gas line).
    assert anchor.y < hatch.y


def test_pool_anchor_without_gas_stays_near_hatch():
    hatch = Point2((40.0, 40.0))
    minerals = [_pt(40.0, 48.0)]
    anchor = spawning_pool_anchor(hatch=hatch, gas=None, minerals=minerals)
    assert anchor.distance_to(hatch) <= 4.0
    assert anchor.y <= hatch.y


def test_pool_anchor_not_on_mineral_side_of_hatch_gas():
    """Pool should move opposite the mineral centroid relative to hatch–gas."""
    hatch = Point2((50.0, 50.0))
    gas = Point2((50.0, 60.0))  # north
    minerals = [_pt(58.0, 55.0), _pt(60.0, 55.0)]  # east of corridor

    anchor = spawning_pool_anchor(hatch=hatch, gas=gas, minerals=minerals)
    # Between hatch and gas in y.
    assert hatch.y < anchor.y < gas.y
    # Away from minerals → west.
    assert anchor.x < hatch.x


def test_perimeter_anchor_avoids_mineral_line():
    hatch = Point2((40.0, 40.0))
    gas = Point2((52.0, 40.0))  # east
    minerals = [_pt(40.0, 48.0), _pt(42.0, 50.0)]  # north
    pool = _pt(46.0, 38.0)

    anchor = perimeter_building_anchor(
        hatch=hatch,
        gas=gas,
        minerals=minerals,
        existing=[pool],
        radius=8.0,
    )
    # Not closer to minerals than the hatch is (stay off mineral side).
    mineral_c = Point2((41.0, 49.0))
    assert anchor.distance_to(mineral_c) >= hatch.distance_to(mineral_c) - 0.5
    # Keep clearance from hatch.
    assert anchor.distance_to(hatch) >= 5.0
