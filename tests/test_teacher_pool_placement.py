"""Spawning pool + perimeter tech anchors + mineral/gas path rejection."""

from types import SimpleNamespace

from sc2.position import Point2

from src.teacher.executor import (
    blocks_base_worker_paths,
    blocks_gas_worker_path,
    blocks_mineral_worker_path,
    perimeter_building_anchor,
    spawning_pool_anchor,
)


def _pt(x: float, y: float):
    return SimpleNamespace(position=Point2((x, y)), x=x, y=y)


def test_pool_anchor_off_mineral_and_gas_paths():
    """Pool must not sit on Hatch↔gas or Hatch↔minerals (income choke)."""
    hatch = Point2((20.0, 20.0))
    gas = Point2((32.0, 20.0))  # east of hatch
    minerals = [_pt(20.0, 28.0), _pt(22.0, 28.0)]  # north mineral line

    anchor = spawning_pool_anchor(hatch=hatch, gas=gas, minerals=minerals)

    assert not blocks_base_worker_paths(
        anchor, hatch=hatch, minerals=minerals, gas=gas
    )
    # Not on the east gas corridor.
    assert not (hatch.x < anchor.x < gas.x and abs(anchor.y - hatch.y) <= 3.0)
    # Clearance from hatch.
    assert anchor.distance_to(hatch) >= 4.0


def test_pool_anchor_without_gas_avoids_minerals():
    hatch = Point2((40.0, 40.0))
    minerals = [_pt(40.0, 48.0)]
    anchor = spawning_pool_anchor(hatch=hatch, gas=None, minerals=minerals)
    assert not blocks_mineral_worker_path(
        anchor, hatch=hatch, minerals=minerals
    )
    assert anchor.distance_to(hatch) >= 4.0


def test_pool_anchor_not_between_hatch_and_gas():
    """Regression: old pool placement sat on the gas corridor."""
    hatch = Point2((50.0, 50.0))
    gas = Point2((50.0, 60.0))  # north
    minerals = [_pt(58.0, 55.0), _pt(60.0, 55.0)]  # east of corridor

    anchor = spawning_pool_anchor(hatch=hatch, gas=gas, minerals=minerals)
    assert not blocks_gas_worker_path(anchor, hatch=hatch, gas=gas)
    assert not blocks_mineral_worker_path(
        anchor, hatch=hatch, minerals=minerals
    )
    # Must not be mid hatch→gas (legacy bug).
    assert not (hatch.y < anchor.y < gas.y and abs(anchor.x - hatch.x) <= 3.0)


def test_perimeter_anchor_avoids_mineral_and_gas():
    hatch = Point2((40.0, 40.0))
    gas = Point2((52.0, 40.0))  # east
    minerals = [_pt(40.0, 48.0), _pt(42.0, 50.0)]  # north
    pool = _pt(34.0, 34.0)

    anchor = perimeter_building_anchor(
        hatch=hatch,
        gas=gas,
        minerals=minerals,
        existing=[pool],
        radius=8.0,
    )
    mineral_c = Point2((41.0, 49.0))
    assert anchor.distance_to(mineral_c) >= hatch.distance_to(mineral_c) - 0.5
    assert anchor.distance_to(hatch) >= 5.0
    assert not blocks_base_worker_paths(
        anchor, hatch=hatch, minerals=minerals, gas=gas
    )


def test_blocks_mineral_worker_path_between_hatch_and_minerals():
    """Warren/nest mid mineral corridor must be rejected (income choke)."""
    hatch = Point2((20.0, 20.0))
    minerals = [_pt(20.0, 30.0), _pt(22.0, 30.0)]  # north
    mid = Point2((20.5, 25.0))
    assert blocks_mineral_worker_path(mid, hatch=hatch, minerals=minerals)
    south = Point2((20.0, 14.0))
    assert not blocks_mineral_worker_path(south, hatch=hatch, minerals=minerals)
    east = Point2((28.0, 20.0))
    assert not blocks_mineral_worker_path(east, hatch=hatch, minerals=minerals)
    assert not blocks_mineral_worker_path(mid, hatch=hatch, minerals=[])


def test_blocks_gas_worker_path_between_hatch_and_geyser():
    hatch = Point2((20.0, 20.0))
    gas = Point2((32.0, 20.0))  # east
    mid = Point2((26.0, 20.0))
    assert blocks_gas_worker_path(mid, hatch=hatch, gas=gas)
    # Off the corridor (north of hatch–gas line).
    north = Point2((26.0, 28.0))
    assert not blocks_gas_worker_path(north, hatch=hatch, gas=gas)
    # Combined helper catches either corridor.
    minerals = [_pt(20.0, 30.0)]
    assert blocks_base_worker_paths(
        mid, hatch=hatch, minerals=minerals, gas=gas
    )
    mineral_mid = Point2((20.0, 25.0))
    assert blocks_base_worker_paths(
        mineral_mid, hatch=hatch, minerals=minerals, gas=gas
    )
    clear = Point2((14.0, 14.0))
    assert not blocks_base_worker_paths(
        clear, hatch=hatch, minerals=minerals, gas=gas
    )


def test_pool_anchor_not_on_worker_paths():
    hatch = Point2((20.0, 20.0))
    gas = Point2((32.0, 20.0))
    minerals = [_pt(20.0, 28.0), _pt(22.0, 28.0)]
    anchor = spawning_pool_anchor(hatch=hatch, gas=gas, minerals=minerals)
    assert not blocks_base_worker_paths(
        anchor, hatch=hatch, minerals=minerals, gas=gas
    )
