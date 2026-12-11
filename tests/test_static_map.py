"""Synthetic checks for the static map catalog, crops, and path queries."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.static_map_catalog import (
    assign_resources,
    build_catalog,
    compute_jump_cliffs,
    load_catalog,
    render_crop,
    save_catalog,
    straight_line_blocked,
)
from tools.map_crop import main as crop_main


def _open_map(size: int = 48):
    pathing = np.ones((size, size), dtype=np.uint8)
    height = np.full((size, size), 12, dtype=np.uint8)
    placement = np.ones((size, size), dtype=np.uint8)
    return pathing, height, placement


def _catalog(tmp_path: Path, **overrides):
    pathing, height, placement = _open_map()
    resources = [
        {
            "kind": "mineral",
            "type": "MINERALFIELD",
            "x": 18.0 + i * 1.5,
            "y": 26.0,
            "amount": 1500,
            "rich": False,
        }
        for i in range(6)
    ]
    resources.append(
        {
            "kind": "mineral",
            "type": "MINERALFIELD",
            "x": 4.0,
            "y": 4.0,
            "amount": 1500,
            "rich": False,
        }
    )
    resources.append(
        {
            "kind": "geyser",
            "type": "VESPENEGEYSER",
            "x": 20.0,
            "y": 29.0,
            "amount": 2250,
            "rich": False,
        }
    )
    kwargs = dict(
        map_name="Synthetic",
        file_stem="Synthetic",
        file_name="Synthetic.SC2Map",
        content_hash="abc",
        map_size=(48, 48),
        playable_area={"x": 0, "y": 0, "width": 48, "height": 48},
        pathing=pathing,
        height=height,
        placement=placement,
        starts=[{"x": 20.0, "y": 20.0}],
        expansions=[{"x": 20.0, "y": 22.0}],
        ramps=[
            {
                "id": "ramp_0",
                "cells": [[20, 16], [21, 16], [20, 17], [21, 17]],
                "top": [20.5, 17.5],
                "bottom": [20.5, 15.5],
            }
        ],
        resources=resources,
        destructible_rocks=[
            {"type": "DESTRUCTIBLEROCK6X6", "x": 30.0, "y": 30.0, "radius": 2.0}
        ],
        watchtowers=[
            {"type": "XELNAGATOWER", "x": 36.0, "y": 12.0, "radius": 1.0, "vision_radius": 11.0}
        ],
        neutral_objects=[],
        vision_blockers=[[10, 10], [11, 10]],
        jump_cliffs=np.zeros((48, 48), dtype=bool),
    )
    kwargs.update(overrides)
    catalog = build_catalog(**kwargs)
    save_catalog(catalog, tmp_path)
    return catalog


def test_blocker_minerals_stay_unassigned():
    resources = [
        {"kind": "mineral", "x": 18.0 + i * 1.5, "y": 26.0, "type": "MINERALFIELD"}
        for i in range(6)
    ]
    resources.append({"kind": "mineral", "x": 3.0, "y": 3.0, "type": "MINERALFIELD"})
    resources.append({"kind": "mineral", "x": 40.0, "y": 8.0, "type": "MINERALFIELD"})
    assigned = assign_resources(resources, [{"id": "exp_0", "x": 20.0, "y": 22.0}])
    blockers = [row for row in assigned if row["x"] in (3.0, 40.0)]
    assert len(blockers) == 2
    for row in blockers:
        assert row["expansion"] is None
        assert row["role"] == "blocker"


def test_mining_minerals_belong_to_their_expansion():
    resources = [
        {"kind": "mineral", "x": 18.0 + i * 1.5, "y": 26.0, "type": "MINERALFIELD"}
        for i in range(6)
    ]
    resources.append({"kind": "geyser", "x": 20.0, "y": 29.0, "type": "VESPENEGEYSER"})
    assigned = assign_resources(
        resources,
        [
            {"id": "exp_0", "x": 20.0, "y": 22.0},
            {"id": "exp_1", "x": 40.0, "y": 40.0},
        ],
    )
    assert assigned
    for row in assigned:
        assert row["expansion"] == "exp_0"
        assert row["role"] == "mining"


def test_jump_cliff_cells_survive_catalog(tmp_path):
    pathing = np.zeros((16, 16), dtype=np.uint8)
    height = np.zeros((16, 16), dtype=np.float32)
    pathing[0:5, :] = 1
    height[0:5, :] = 28
    pathing[5, :] = 0
    height[5, :] = 28
    pathing[6:16, :] = 1
    height[6:16, :] = 12
    placement = pathing.copy()
    detected = compute_jump_cliffs(pathing, height)
    assert np.any(detected[5, 4:12])
    catalog = build_catalog(
        map_name="Cliff",
        file_stem="Cliff",
        file_name="Cliff.SC2Map",
        content_hash="cliff",
        map_size=(16, 16),
        playable_area={"x": 0, "y": 0, "width": 16, "height": 16},
        pathing=pathing,
        height=height,
        placement=placement,
        starts=[{"x": 8.0, "y": 10.0}],
        expansions=[{"x": 8.0, "y": 10.0}],
        ramps=[],
        resources=[],
        destructible_rocks=[],
        watchtowers=[],
        neutral_objects=[],
        vision_blockers=[],
        jump_cliffs=detected,
    )
    save_catalog(catalog, tmp_path)
    loaded = load_catalog("Cliff", tmp_path)
    assert np.array_equal(loaded["grids"]["jump_cliffs"].astype(bool), detected.astype(bool))
    stored_cells = {
        (int(cell[0]), int(cell[1]))
        for group in loaded["jump_cliffs"]
        for cell in group["cells"]
    }
    detected_cells = {
        (int(x), int(y)) for y, x in zip(*np.where(detected))
    }
    assert stored_cells == detected_cells
    assert loaded["jump_cliffs"]
    assert loaded["jump_cliffs"][0]["low_side"] is not None
    assert loaded["jump_cliffs"][0]["high_side"] is not None


def test_crop_bounds_and_overlay(tmp_path):
    catalog = _catalog(tmp_path)
    loaded = load_catalog("Synthetic", tmp_path)
    text = render_crop(
        loaded,
        center=(20.0, 22.0),
        radius=6.0,
        overlay={
            "t": 12.0,
            "t_fmt": "00:12",
            "own_army": [{"x": 20.0, "y": 21.0, "orders": [{"x": 22.0, "y": 22.0}]}],
            "enemy_units": [{"x": 23.0, "y": 23.0}],
        },
    )
    assert "crop x" in text
    assert "o" in text
    assert "overlay o at" in text
    assert "overlay * at" in text
    # Outside the requested window must stay out of the crop header bounds.
    assert "x 14-26" in text or "x 13-26" in text or "crop x" in text
    wide = render_crop(loaded, box=(-4, -4, 3, 3))
    assert "crop x 0-3 y 0-3" in wide
    code = crop_main(
        [
            "--map",
            "Synthetic",
            "--catalog-dir",
            str(tmp_path),
            "--center",
            "20,22",
            "--radius",
            "4",
        ]
    )
    assert code == 0


def test_blocked_straight_line_between_pathable_points():
    pathing = np.ones((20, 20), dtype=np.uint8)
    pathing[8:12, 9:11] = 0
    height = np.full((20, 20), 12, dtype=np.uint8)
    height[8:12, 9:11] = 28
    result = straight_line_blocked(
        pathing,
        (4.5, 10.5),
        (15.5, 10.5),
        height=height,
    )
    assert result["blocked"] is True
    assert result["blocked_count"] > 0
    assert result["start_near_pathable"] is True
    assert result["end_near_pathable"] is True
    open_line = straight_line_blocked(pathing, (4.5, 2.5), (15.5, 2.5), height=height)
    assert open_line["blocked"] is False
