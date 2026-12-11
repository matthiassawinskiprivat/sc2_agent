#!/usr/bin/env python3
"""Extract static map catalogs for ladder maps.

Starts one StarCraft II game per map, reads the opening layout, and writes
``data/static_maps``.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.static_map_catalog import (  # noqa: E402
    CATALOG_DIR,
    ROCK_MARKERS,
    build_catalog,
    file_sha256,
    save_catalog,
)


def _xy(point: Any) -> Tuple[float, float]:
    return float(point.x), float(point.y)


def _type_name(unit: Any) -> str:
    name = getattr(unit, "name", None)
    if name:
        return str(name)
    try:
        type_id = getattr(unit, "type_id", None)
    except (ValueError, AttributeError):
        type_id = None
    named = getattr(type_id, "name", None)
    if named:
        return str(named)
    raw = getattr(getattr(unit, "_proto", None), "unit_type", None)
    return str(raw or type_id or "UNKNOWN")


def _is_rock(unit: Any) -> bool:
    name = _type_name(unit).upper()
    return any(marker in name for marker in ROCK_MARKERS)


def _starting_amount(kind: str, name: str) -> int:
    """Fallback starting amount when snapshot contents are not populated."""
    upper = str(name or "").upper()
    if kind == "geyser":
        return 3000 if "RICH" in upper else 2250
    if "450" in upper:
        return 450
    if "RICH" in upper:
        return 1800
    if "750" in upper:
        return 900
    return 1500


def _resource_row(unit: Any, index: int, kind: str) -> Dict[str, Any]:
    name = _type_name(unit)
    if kind == "mineral":
        amount = int(getattr(unit, "mineral_contents", 0) or 0)
    else:
        amount = int(getattr(unit, "vespene_contents", 0) or 0)
    if amount <= 0:
        amount = _starting_amount(kind, name)
    radius = float(getattr(unit, "radius", 1.0) or 1.0)
    return {
        "id": f"{kind}_{index}",
        "kind": kind,
        "type": name,
        "x": round(float(unit.position.x), 2),
        "y": round(float(unit.position.y), 2),
        "amount": amount,
        "rich": "RICH" in name.upper(),
        "radius": round(radius, 2),
        "footprint": {
            "radius": round(radius, 2),
            "width": round(radius * 2.0, 2),
            "height": round(radius * 2.0, 2),
        },
        "blocks_ground": True,
    }


def _object_row(unit: Any, index: int, prefix: str, pathing, placement) -> Dict[str, Any]:
    from tools.static_map_catalog import cell_pathable, cell_placeable

    radius = float(getattr(unit, "radius", 1.0) or 1.0)
    footprint = getattr(unit, "footprint_radius", None)
    if footprint is not None:
        try:
            radius = max(radius, float(footprint))
        except (TypeError, ValueError):
            pass
    x = float(unit.position.x)
    y = float(unit.position.y)
    vision = None
    try:
        vision = float(getattr(unit, "sight_range", None))
    except (TypeError, ValueError):
        vision = None
    return {
        "id": f"{prefix}_{index}",
        "type": _type_name(unit),
        "x": round(x, 2),
        "y": round(y, 2),
        "radius": round(radius, 2),
        "footprint_radius": round(radius, 2),
        "footprint": {
            "radius": round(radius, 2),
            "width": round(radius * 2.0, 2),
            "height": round(radius * 2.0, 2),
        },
        "vision_radius": None if vision is None else round(vision, 2),
        "blocks_ground": not cell_pathable(pathing, x, y),
        "blocks_placement": not cell_placeable(placement, x, y),
        "blocks_vision": False,
    }


def snapshot_from_bot(bot: Any, map_path: Path) -> Dict[str, Any]:
    import numpy as np

    info = bot.game_info
    pathing = np.asarray(info.pathing_grid.data_numpy)
    height = np.asarray(info.terrain_height.data_numpy)
    placement = np.asarray(info.placement_grid.data_numpy)
    size = info.map_size
    area = info.playable_area

    starts = []
    seen = set()
    raw_starts = list(getattr(info, "start_locations", None) or [])
    own = getattr(info, "player_start_location", None) or getattr(bot, "start_location", None)
    if own is not None:
        raw_starts = [own] + raw_starts
    for point in raw_starts:
        x, y = _xy(point)
        key = (round(x, 1), round(y, 1))
        if key in seen:
            continue
        seen.add(key)
        starts.append({"x": x, "y": y})

    expansions = []
    raw_exp = None
    try:
        raw_exp = getattr(bot, "expansion_locations_list", None)
    except Exception:
        raw_exp = None
    if not raw_exp:
        raw_exp = getattr(bot, "_expansion_positions_list", None)
    for point in list(raw_exp or []):
        x, y = _xy(point)
        expansions.append({"x": x, "y": y})

    ramps = []
    for index, ramp in enumerate(list(getattr(info, "map_ramps", None) or [])):
        cells = []
        for point in list(getattr(ramp, "points", None) or []):
            cells.append([round(float(point.x) + 0.5, 2), round(float(point.y) + 0.5, 2)])
        top = getattr(ramp, "top_center", None)
        bottom = getattr(ramp, "bottom_center", None)
        ramps.append(
            {
                "id": f"ramp_{index}",
                "cells": cells,
                "top": [round(float(top.x), 2), round(float(top.y), 2)] if top is not None else None,
                "bottom": [round(float(bottom.x), 2), round(float(bottom.y), 2)]
                if bottom is not None
                else None,
            }
        )

    resources = []
    minerals = sorted(
        list(getattr(bot, "mineral_field", None) or []),
        key=lambda unit: (float(unit.position.y), float(unit.position.x)),
    )
    geysers = sorted(
        list(getattr(bot, "vespene_geyser", None) or []),
        key=lambda unit: (float(unit.position.y), float(unit.position.x)),
    )
    for index, unit in enumerate(minerals):
        resources.append(_resource_row(unit, index, "mineral"))
    for index, unit in enumerate(geysers):
        resources.append(_resource_row(unit, index, "geyser"))

    rocks = []
    neutrals = []
    for unit in list(getattr(bot, "destructables", None) or []):
        if _is_rock(unit):
            rocks.append(_object_row(unit, len(rocks), "rock", pathing, placement))
        else:
            neutrals.append(_object_row(unit, len(neutrals), "neutral", pathing, placement))

    towers = []
    for index, unit in enumerate(list(getattr(bot, "watchtowers", None) or [])):
        row = _object_row(unit, index, "tower", pathing, placement)
        if row.get("vision_radius") is None:
            row["vision_radius"] = 11.0
        towers.append(row)

    vision_cells = []
    for point in list(getattr(info, "vision_blockers", None) or []):
        vision_cells.append([int(point.x), int(point.y)])

    # Neutral objects that occupy a vision-blocker cell block vision.
    vision_set = {(int(c[0]), int(c[1])) for c in vision_cells}
    for row in neutrals + rocks + towers:
        cell = (int(float(row["x"])), int(float(row["y"])))
        if cell in vision_set:
            row["blocks_vision"] = True

    return build_catalog(
        map_name=str(getattr(info, "map_name", map_path.stem)),
        file_stem=map_path.stem,
        file_name=map_path.name,
        content_hash=file_sha256(map_path),
        map_size=(int(size.x), int(size.y)),
        playable_area={
            "x": float(area.x),
            "y": float(area.y),
            "width": float(area.width),
            "height": float(area.height),
        },
        pathing=pathing,
        height=height,
        placement=placement,
        starts=starts,
        expansions=expansions,
        ramps=ramps,
        resources=resources,
        destructible_rocks=rocks,
        watchtowers=towers,
        neutral_objects=neutrals,
        vision_blockers=vision_cells,
    )


def extract_one(map_path: Path, catalog_dir: Path) -> Path:
    from sc2 import maps
    from sc2.bot_ai import BotAI
    from sc2.data import Difficulty, Race
    from sc2.main import run_game
    from sc2.player import Bot, Computer

    holder: Dict[str, Any] = {}

    class SnapshotBot(BotAI):
        async def on_step(self, iteration: int) -> None:
            if holder.get("done"):
                return
            holder["done"] = True
            holder["catalog"] = snapshot_from_bot(self, map_path)
            await self.client.leave()

    run_game(
        maps.Map(map_path.resolve()),
        [
            Bot(Race.Zerg, SnapshotBot()),
            Computer(Race.Terran, Difficulty.Easy),
        ],
        realtime=False,
        disable_fog=True,
    )
    catalog = holder.get("catalog")
    if not catalog:
        raise RuntimeError(f"No catalog snapshot for {map_path}")
    return save_catalog(catalog, catalog_dir)


def season_map_paths() -> List[Path]:
    from tools.run_teacher_matrix import resolve_season_maps

    found, missing = resolve_season_maps()
    if missing:
        print(f"Missing season maps: {missing}", file=sys.stderr)
    return found


def resolve_requested_maps(spec: Optional[str]) -> List[Path]:
    from tools.run_teacher_matrix import LADDER_DIR, discover_ladder_maps, resolve_maps

    if spec is None or spec.strip().lower() in ("", "default", "season"):
        return season_map_paths()
    if spec.strip().lower() == "all":
        return discover_ladder_maps(LADDER_DIR)
    return resolve_maps(spec, LADDER_DIR)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Extract static map catalogs")
    parser.add_argument(
        "--maps",
        default="season",
        help="season (default), all, or a comma list of map stems",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=CATALOG_DIR,
        help="Catalog directory",
    )
    parser.add_argument("--sc2path", default=os.environ.get("SC2PATH"))
    args = parser.parse_args(argv)
    if args.sc2path:
        os.environ["SC2PATH"] = str(args.sc2path)
    maps_to_extract = resolve_requested_maps(args.maps)
    if not maps_to_extract:
        print("No maps to extract", file=sys.stderr)
        return 1
    args.out_dir.mkdir(parents=True, exist_ok=True)
    failed = 0
    for map_path in maps_to_extract:
        print(f"Extracting {map_path.name}", flush=True)
        try:
            written = extract_one(map_path, args.out_dir)
            print(f"  -> {written}", flush=True)
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAILED {map_path.name}: {exc}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
