"""Static ladder-map catalog: extract layout once, crop and query later.

Grids live in ``data/static_maps/<stem>.npz``. Object lists and derived
geometry live in the matching JSON. Full maps stay out of replay reports.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CATALOG_DIR = ROOT / "data" / "static_maps"
SCHEMA_VERSION = 1
HEIGHT_TIER = 16.0
MINING_CLUSTER_DIST = 3.8
MINING_EXPANSION_DIST = 16.0
MIN_MINING_MINERALS = 4

MAP_ALIASES = {
    "magannathaaie_v2": "magannathaaie",
    "magannathaaie": "magannathaaie",
    "ultraloveaie_v2": "ultraloveaie",
    "ultraloveaie": "ultraloveaie",
}

ROCK_MARKERS = (
    "ROCK",
    "DESTRUCTIBLE",
    "COLLAPSIBLE",
    "DEBRIS",
    "UNBUILDABLE",
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_map_key(name: str) -> str:
    key = Path(str(name)).stem.lower().replace(" ", "")
    return MAP_ALIASES.get(key, key)


def catalog_paths(stem: str, catalog_dir: Path = CATALOG_DIR) -> Tuple[Path, Path, Path]:
    base = Path(catalog_dir) / stem
    return base.with_suffix(".json"), base.with_suffix(".npz"), Path(str(base) + ".overview.txt")


def list_catalog_stems(catalog_dir: Path = CATALOG_DIR) -> List[str]:
    directory = Path(catalog_dir)
    if not directory.is_dir():
        return []
    return sorted(p.stem for p in directory.glob("*.json") if p.name != "index.json")


def resolve_catalog_stem(name: str, catalog_dir: Path = CATALOG_DIR) -> str:
    wanted = normalize_map_key(name)
    stems = list_catalog_stems(catalog_dir)
    for stem in stems:
        if normalize_map_key(stem) == wanted or stem.lower() == Path(str(name)).stem.lower():
            return stem
    directory = Path(catalog_dir)
    for stem in stems:
        meta_path = directory / f"{stem}.json"
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        names = {
            normalize_map_key(str(meta.get("map_name") or "")),
            normalize_map_key(str(meta.get("file_stem") or "")),
            normalize_map_key(str(meta.get("file_name") or "")),
        }
        if wanted in names:
            return stem
    raise FileNotFoundError(
        f"No static map catalog for {name!r} under {catalog_dir}"
    )


def _clamp_cell(pathing: np.ndarray, x: float, y: float) -> Tuple[int, int]:
    height, width = pathing.shape
    cx = int(math.floor(float(x)))
    cy = int(math.floor(float(y)))
    cx = max(0, min(width - 1, cx))
    cy = max(0, min(height - 1, cy))
    return cx, cy


def cell_height(height: np.ndarray, x: float, y: float) -> int:
    cx, cy = _clamp_cell(height, x, y)
    return int(height[cy, cx])


def cell_pathable(pathing: np.ndarray, x: float, y: float) -> bool:
    cx, cy = _clamp_cell(pathing, x, y)
    return bool(pathing[cy, cx])


def cell_placeable(placement: np.ndarray, x: float, y: float) -> bool:
    cx, cy = _clamp_cell(placement, x, y)
    return bool(placement[cy, cx])


def walkable_base_height(pathing: np.ndarray, height: np.ndarray) -> float:
    walkable = pathing > 0
    if not np.any(walkable):
        return float(height.min()) if height.size else 0.0
    return float(np.percentile(height[walkable].astype(np.float64), 5))


def height_level_of(raw_height: float, base_height: float) -> int:
    return int(round((float(raw_height) - float(base_height)) / HEIGHT_TIER))


def _load_climber_grid():
    """Load ObservationTransformer._compute_climber_grid, the existing jump-cliff detector."""
    try:
        from src.transformers.observation_transformer import ObservationTransformer

        return ObservationTransformer._compute_climber_grid
    except ModuleNotFoundError:
        import ast

        source = (ROOT / "src" / "transformers" / "observation_transformer.py").read_text(
            encoding="utf-8"
        )
        tree = ast.parse(source)
        for node in tree.body:
            if not isinstance(node, ast.ClassDef) or node.name != "ObservationTransformer":
                continue
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "_compute_climber_grid":
                    module = ast.Module(body=[item], type_ignores=[])
                    ast.fix_missing_locations(module)
                    namespace: Dict[str, Any] = {"np": np}
                    exec(compile(module, "observation_transformer.py", "exec"), namespace)
                    return namespace["_compute_climber_grid"]
        raise RuntimeError("Reaper jump cliff detector was not found")


def compute_jump_cliffs(pathing: np.ndarray, height: np.ndarray) -> np.ndarray:
    """Reuse the observation transformer's Reaper/Colossus cliff detector."""
    detector = _load_climber_grid()
    return np.asarray(detector(pathing, height), dtype=bool)


def _resource_kind(resource: Dict[str, Any]) -> str:
    return str(resource.get("kind") or "mineral")


def assign_resources(
    resources: Sequence[Dict[str, Any]],
    expansions: Sequence[Dict[str, Any]],
    height: Optional[np.ndarray] = None,
) -> List[Dict[str, Any]]:
    """Assign mining resources to expansions. Blocker minerals stay unassigned."""
    items = [dict(row) for row in resources]
    n = len(items)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(n):
        for j in range(i + 1, n):
            dx = float(items[i]["x"]) - float(items[j]["x"])
            dy = float(items[i]["y"]) - float(items[j]["y"])
            if math.hypot(dx, dy) > MINING_CLUSTER_DIST:
                continue
            if height is not None:
                hi = cell_height(height, items[i]["x"], items[i]["y"])
                hj = cell_height(height, items[j]["x"], items[j]["y"])
                if abs(hi - hj) > 12:
                    continue
            union(i, j)

    groups: Dict[int, List[int]] = defaultdict(list)
    for i in range(n):
        groups[find(i)].append(i)

    for row in items:
        row["expansion"] = None
        row["role"] = "blocker" if _resource_kind(row) == "mineral" else "unassigned"

    for members in groups.values():
        minerals = [i for i in members if _resource_kind(items[i]) == "mineral"]
        geysers = [i for i in members if _resource_kind(items[i]) == "geyser"]
        mining = len(minerals) >= MIN_MINING_MINERALS or (
            len(minerals) >= 3 and len(geysers) >= 1
        )
        if not mining or not expansions:
            continue
        cx = sum(float(items[i]["x"]) for i in members) / len(members)
        cy = sum(float(items[i]["y"]) for i in members) / len(members)
        best = None
        best_d = None
        for expansion in expansions:
            dist = math.hypot(cx - float(expansion["x"]), cy - float(expansion["y"]))
            if best_d is None or dist < best_d:
                best_d = dist
                best = expansion
        if best is None or best_d is None or best_d > MINING_EXPANSION_DIST:
            continue
        expansion_id = best.get("id")
        for i in members:
            items[i]["expansion"] = expansion_id
            items[i]["role"] = "mining"

    mining_minerals = [
        row for row in items if row.get("role") == "mining" and _resource_kind(row) == "mineral"
    ]
    for row in items:
        if _resource_kind(row) != "geyser" or row.get("role") == "mining":
            continue
        nearest = None
        nearest_d = None
        for mineral in mining_minerals:
            dist = math.hypot(
                float(row["x"]) - float(mineral["x"]),
                float(row["y"]) - float(mineral["y"]),
            )
            if nearest_d is None or dist < nearest_d:
                nearest_d = dist
                nearest = mineral
        if nearest is None or nearest_d is None or nearest_d > 9.0:
            continue
        if height is not None:
            hi = cell_height(height, row["x"], row["y"])
            hj = cell_height(height, nearest["x"], nearest["y"])
            if abs(hi - hj) > 12:
                continue
        row["expansion"] = nearest.get("expansion")
        row["role"] = "mining"

    blockers = [
        row for row in items if row.get("role") == "blocker" and _resource_kind(row) == "mineral"
    ]
    for row in items:
        if _resource_kind(row) != "geyser" or row.get("role") == "mining":
            continue
        near_blocker = any(
            math.hypot(float(row["x"]) - float(mineral["x"]), float(row["y"]) - float(mineral["y"]))
            <= 8.0
            for mineral in blockers
        )
        if near_blocker:
            row["expansion"] = None
            row["role"] = "blocker"
    return items


def nearest_pathable_cell(
    pathing: np.ndarray, x: float, y: float, radius: int = 8
) -> Optional[Tuple[int, int]]:
    cx, cy = _clamp_cell(pathing, x, y)
    if pathing[cy, cx]:
        return cx, cy
    height, width = pathing.shape
    best = None
    best_d = None
    for yy in range(max(0, cy - radius), min(height, cy + radius + 1)):
        for xx in range(max(0, cx - radius), min(width, cx + radius + 1)):
            if not pathing[yy, xx]:
                continue
            dist = (xx - cx) ** 2 + (yy - cy) ** 2
            if best_d is None or dist < best_d:
                best_d = dist
                best = (xx, yy)
    return best


_NEIGHBORS = (
    (-1, 0),
    (1, 0),
    (0, -1),
    (0, 1),
    (-1, -1),
    (-1, 1),
    (1, -1),
    (1, 1),
)


def flood_pathable(
    pathing: np.ndarray, start: Tuple[int, int]
) -> Dict[Tuple[int, int], int]:
    height, width = pathing.shape
    seen: Dict[Tuple[int, int], int] = {}
    queue: deque = deque()
    sx, sy = start
    if not (0 <= sx < width and 0 <= sy < height) or not pathing[sy, sx]:
        return seen
    seen[(sx, sy)] = 0
    queue.append((sx, sy))
    while queue:
        x, y = queue.popleft()
        dist = seen[(x, y)]
        for dx, dy in _NEIGHBORS:
            nx, ny = x + dx, y + dy
            if not (0 <= nx < width and 0 <= ny < height):
                continue
            if not pathing[ny, nx] or (nx, ny) in seen:
                continue
            seen[(nx, ny)] = dist + 1
            queue.append((nx, ny))
    return seen


def ground_distance(
    pathing: np.ndarray,
    a: Sequence[float],
    b: Sequence[float],
) -> Optional[float]:
    start = nearest_pathable_cell(pathing, float(a[0]), float(a[1]))
    goal = nearest_pathable_cell(pathing, float(b[0]), float(b[1]))
    if start is None or goal is None:
        return None
    reached = flood_pathable(pathing, start)
    steps = reached.get(goal)
    if steps is None:
        return None
    return float(steps)


def straight_line_blocked(
    pathing: np.ndarray,
    start: Sequence[float],
    end: Sequence[float],
    height: Optional[np.ndarray] = None,
    jump_cliffs: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Walk the straight line and report the first blocked ground cells."""
    x0, y0 = float(start[0]), float(start[1])
    x1, y1 = float(end[0]), float(end[1])
    steps = max(int(math.hypot(x1 - x0, y1 - y0) * 2), 1)
    blocked: List[Dict[str, Any]] = []
    seen = set()
    for i in range(steps + 1):
        t = i / steps
        x = x0 + (x1 - x0) * t
        y = y0 + (y1 - y0) * t
        cx, cy = _clamp_cell(pathing, x, y)
        if (cx, cy) in seen:
            continue
        seen.add((cx, cy))
        if pathing[cy, cx]:
            continue
        cell = {
            "x": cx,
            "y": cy,
            "height": int(height[cy, cx]) if height is not None else None,
            "jump_cliff": bool(jump_cliffs[cy, cx]) if jump_cliffs is not None else False,
        }
        blocked.append(cell)
    start_pathable = cell_pathable(pathing, x0, y0) or nearest_pathable_cell(pathing, x0, y0) is not None
    end_pathable = cell_pathable(pathing, x1, y1) or nearest_pathable_cell(pathing, x1, y1) is not None
    return {
        "from": [round(x0, 2), round(y0, 2)],
        "to": [round(x1, 2), round(y1, 2)],
        "start_near_pathable": bool(start_pathable),
        "end_near_pathable": bool(end_pathable),
        "blocked": bool(blocked),
        "blocked_cells": blocked[:40],
        "blocked_count": len(blocked),
        "ground_distance": ground_distance(pathing, start, end),
    }


def _connected_components(mask: np.ndarray) -> List[List[Tuple[int, int]]]:
    height, width = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    groups: List[List[Tuple[int, int]]] = []
    for y in range(height):
        for x in range(width):
            if not mask[y, x] or seen[y, x]:
                continue
            stack = [(x, y)]
            seen[y, x] = True
            cells: List[Tuple[int, int]] = []
            while stack:
                cx, cy = stack.pop()
                cells.append((cx, cy))
                for dx, dy in _NEIGHBORS:
                    nx, ny = cx + dx, cy + dy
                    if not (0 <= nx < width and 0 <= ny < height):
                        continue
                    if seen[ny, nx] or not mask[ny, nx]:
                        continue
                    seen[ny, nx] = True
                    stack.append((nx, ny))
            groups.append(cells)
    return groups


def cliff_edge_cells(pathing: np.ndarray, height: np.ndarray) -> List[List[int]]:
    rows, cols = pathing.shape
    edges: List[List[int]] = []
    for y in range(1, rows - 1):
        for x in range(1, cols - 1):
            h = int(height[y, x])
            cliff = False
            for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                if abs(int(height[y + dy, x + dx]) - h) >= 8:
                    cliff = True
                    break
            if cliff and (pathing[y, x] or any(
                pathing[y + dy, x + dx] for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1))
            )):
                edges.append([x, y, h])
    return edges


def jump_cliff_groups(
    jump: np.ndarray, pathing: np.ndarray, height: np.ndarray
) -> List[Dict[str, Any]]:
    groups = []
    for index, cells in enumerate(_connected_components(jump)):
        if not cells:
            continue
        cx = sum(x for x, _y in cells) / len(cells)
        cy = sum(y for _x, y in cells) / len(cells)
        low = None
        high = None
        low_h = None
        high_h = None
        for x, y in cells:
            for dx, dy in _NEIGHBORS:
                nx, ny = x + dx, y + dy
                if not (0 <= nx < pathing.shape[1] and 0 <= ny < pathing.shape[0]):
                    continue
                if not pathing[ny, nx]:
                    continue
                h = int(height[ny, nx])
                if low_h is None or h < low_h:
                    low_h = h
                    low = [nx, ny, h]
                if high_h is None or h > high_h:
                    high_h = h
                    high = [nx, ny, h]
        groups.append(
            {
                "id": f"jump_{index}",
                "cells": [[int(x), int(y)] for x, y in cells],
                "centroid": [round(cx + 0.5, 2), round(cy + 0.5, 2)],
                "low_side": low,
                "high_side": high,
                "cell_count": len(cells),
            }
        )
    return groups


def detect_chokes(pathing: np.ndarray) -> List[Dict[str, Any]]:
    try:
        from scipy.ndimage import distance_transform_edt
    except ImportError:
        return []
    walkable = pathing > 0
    if not np.any(walkable):
        return []
    clearance = distance_transform_edt(walkable)
    rows, cols = pathing.shape
    candidates = np.zeros_like(walkable, dtype=bool)
    for y in range(1, rows - 1):
        for x in range(1, cols - 1):
            if not walkable[y, x]:
                continue
            width = float(clearance[y, x])
            if width < 1.5 or width > 4.2:
                continue
            neighborhood = clearance[y - 1 : y + 2, x - 1 : x + 2]
            local_walk = walkable[y - 1 : y + 2, x - 1 : x + 2]
            local_clear = neighborhood[local_walk]
            if local_clear.size == 0:
                continue
            if width + 0.01 >= float(local_clear.max()):
                candidates[y, x] = True
    chokes = []
    for index, cells in enumerate(_connected_components(candidates)):
        if len(cells) < 1 or len(cells) > 48:
            continue
        widths = [float(clearance[y, x]) * 2.0 for x, y in cells]
        cx = sum(x for x, _y in cells) / len(cells) + 0.5
        cy = sum(y for _x, y in cells) / len(cells) + 0.5
        chokes.append(
            {
                "id": f"choke_{index}",
                "x": round(cx, 2),
                "y": round(cy, 2),
                "width": round(float(min(widths)), 2),
                "cell_count": len(cells),
            }
        )
    chokes.sort(key=lambda row: (row["y"], row["x"]))
    for index, row in enumerate(chokes):
        row["id"] = f"choke_{index}"
    return chokes


def ground_regions_from_starts(
    pathing: np.ndarray, starts: Sequence[Dict[str, Any]]
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    reached = set()
    connectivity = []
    for start in starts:
        cell = nearest_pathable_cell(pathing, float(start["x"]), float(start["y"]), radius=10)
        if cell is None:
            connectivity.append({"start": start.get("id"), "reachable_cells": 0})
            continue
        flooded = flood_pathable(pathing, cell)
        reached.update(flooded)
        connectivity.append(
            {
                "start": start.get("id"),
                "reachable_cells": len(flooded),
                "seed": [cell[0], cell[1]],
            }
        )
    mask = pathing > 0
    unreachable = np.zeros_like(mask, dtype=bool)
    rows, cols = pathing.shape
    for y in range(rows):
        for x in range(cols):
            if mask[y, x] and (x, y) not in reached:
                unreachable[y, x] = True
    regions = []
    for index, cells in enumerate(_connected_components(unreachable)):
        if len(cells) < 8:
            continue
        cx = sum(x for x, _y in cells) / len(cells) + 0.5
        cy = sum(y for _x, y in cells) / len(cells) + 0.5
        regions.append(
            {
                "id": f"region_{index}",
                "centroid": [round(cx, 2), round(cy, 2)],
                "cell_count": len(cells),
            }
        )
    return connectivity, regions


def _ramp_width(cells: Sequence[Sequence[float]], top: Sequence[float], bottom: Sequence[float]) -> float:
    if not cells:
        return 0.0
    dx = float(top[0]) - float(bottom[0])
    dy = float(top[1]) - float(bottom[1])
    length = math.hypot(dx, dy) or 1.0
    px, py = -dy / length, dx / length
    projections = [float(c[0]) * px + float(c[1]) * py for c in cells]
    return round(max(projections) - min(projections) + 1.0, 2)


def describe_ramps(
    ramps: Sequence[Dict[str, Any]],
    height: np.ndarray,
    base_height: float,
    bases: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    described = []
    for index, ramp in enumerate(ramps):
        cells = [list(c) for c in (ramp.get("cells") or [])]
        top = ramp.get("top") or (cells[0] if cells else [0.0, 0.0])
        bottom = ramp.get("bottom") or top
        top_h = cell_height(height, float(top[0]), float(top[1]))
        bottom_h = cell_height(height, float(bottom[0]), float(bottom[1]))
        nearest = None
        nearest_d = None
        for base in bases:
            dist = math.hypot(float(base["x"]) - float(top[0]), float(base["y"]) - float(top[1]))
            if nearest_d is None or dist < nearest_d:
                nearest_d = dist
                nearest = base.get("id")
        described.append(
            {
                "id": ramp.get("id") or f"ramp_{index}",
                "cells": cells,
                "width": _ramp_width(cells, top, bottom) if cells else float(ramp.get("width") or 0),
                "top": [round(float(top[0]), 2), round(float(top[1]), 2)],
                "bottom": [round(float(bottom[0]), 2), round(float(bottom[1]), 2)],
                "top_height": top_h,
                "bottom_height": bottom_h,
                "top_level": height_level_of(top_h, base_height),
                "bottom_level": height_level_of(bottom_h, base_height),
                "connected_height_levels": sorted(
                    {height_level_of(top_h, base_height), height_level_of(bottom_h, base_height)}
                ),
                "nearest_base": nearest,
                "cell_count": len(cells),
            }
        )
    return described


def _compass(dx: float, dy: float) -> str:
    if abs(dx) < 0.4 and abs(dy) < 0.4:
        return "center"
    angle = math.degrees(math.atan2(dy, dx))
    names = ["east", "northeast", "north", "northwest", "west", "southwest", "south", "southeast"]
    index = int(round(angle / 45.0)) % 8
    return names[index]


def describe_bases(
    starts: Sequence[Dict[str, Any]],
    expansions: Sequence[Dict[str, Any]],
    resources: Sequence[Dict[str, Any]],
    ramps: Sequence[Dict[str, Any]],
    pathing: np.ndarray,
    height: np.ndarray,
    base_height: float,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    starts_out = [dict(row) for row in starts]
    expansions_out = [dict(row) for row in expansions]
    for start in starts_out:
        raw = cell_height(height, start["x"], start["y"])
        start["height"] = raw
        start["height_level"] = height_level_of(raw, base_height)
    distances = []
    for expansion in expansions_out:
        raw = cell_height(height, expansion["x"], expansion["y"])
        expansion["height"] = raw
        expansion["height_level"] = height_level_of(raw, base_height)
        owned = [
            row
            for row in resources
            if row.get("expansion") == expansion.get("id") and row.get("role") == "mining"
        ]
        minerals = [row for row in owned if row.get("kind") == "mineral"]
        if minerals:
            mx = sum(float(row["x"]) for row in minerals) / len(minerals)
            my = sum(float(row["y"]) for row in minerals) / len(minerals)
        else:
            mx, my = float(expansion["x"]), float(expansion["y"])
        expansion["mineral_centroid"] = [round(mx, 2), round(my, 2)]
        expansion["mineral_count"] = len(minerals)
        expansion["geyser_count"] = sum(1 for row in owned if row.get("kind") == "geyser")
        nearest_ramp = None
        nearest_d = None
        for ramp in ramps:
            top = ramp.get("top") or [0, 0]
            dist = math.hypot(float(expansion["x"]) - float(top[0]), float(expansion["y"]) - float(top[1]))
            if nearest_d is None or dist < nearest_d:
                nearest_d = dist
                nearest_ramp = ramp
        expansion["nearest_ramp"] = None if nearest_ramp is None else nearest_ramp.get("id")
        mdx = mx - float(expansion["x"])
        mdy = my - float(expansion["y"])
        expansion["mineral_line_compass"] = _compass(mdx, mdy)
        relation = "unknown"
        if nearest_ramp is not None:
            top = nearest_ramp.get("top") or [expansion["x"], expansion["y"]]
            rdx = float(top[0]) - float(expansion["x"])
            rdy = float(top[1]) - float(expansion["y"])
            dot = mdx * rdx + mdy * rdy
            cross = mdx * rdy - mdy * rdx
            if abs(dot) >= abs(cross):
                relation = "same_side_as_ramp" if dot > 0 else "opposite_ramp"
            else:
                relation = "left_of_ramp" if cross > 0 else "right_of_ramp"
        expansion["mineral_line_relative_to_ramp"] = relation

        nearest_start = None
        nearest_start_d = None
        for start in starts_out:
            dist = ground_distance(
                pathing,
                (start["x"], start["y"]),
                (expansion["x"], expansion["y"]),
            )
            if dist is None:
                dist = math.hypot(
                    float(start["x"]) - float(expansion["x"]),
                    float(start["y"]) - float(expansion["y"]),
                )
            if nearest_start_d is None or dist < nearest_start_d:
                nearest_start_d = dist
                nearest_start = start
        expansion["nearest_start"] = None if nearest_start is None else nearest_start.get("id")
        expansion["ground_distance_to_nearest_start"] = (
            None if nearest_start_d is None else round(float(nearest_start_d), 2)
        )

    for start in starts_out:
        ranked = []
        for expansion in expansions_out:
            dist = ground_distance(
                pathing,
                (start["x"], start["y"]),
                (expansion["x"], expansion["y"]),
            )
            ranked.append((dist if dist is not None else 1e9, expansion))
        ranked.sort(key=lambda item: item[0])
        natural = None
        for dist, expansion in ranked:
            if math.hypot(
                float(start["x"]) - float(expansion["x"]),
                float(start["y"]) - float(expansion["y"]),
            ) <= 8.0:
                start["expansion"] = expansion.get("id")
                continue
            if natural is None:
                natural = expansion
                start["natural"] = expansion.get("id")
                start["natural_ground_distance"] = None if dist >= 1e8 else round(float(dist), 2)
                distances.append(
                    {
                        "from": start.get("id"),
                        "to": expansion.get("id"),
                        "kind": "main_to_natural",
                        "ground_distance": None if dist >= 1e8 else round(float(dist), 2),
                    }
                )
                break
        later = []
        for dist, expansion in ranked:
            if expansion.get("id") in {start.get("expansion"), start.get("natural")}:
                continue
            later.append(expansion.get("id"))
            if len(later) >= 4:
                break
        start["later_bases"] = later

    for i, left in enumerate(expansions_out):
        nearest = None
        nearest_d = None
        for j, right in enumerate(expansions_out):
            if i == j:
                continue
            dist = ground_distance(
                pathing,
                (left["x"], left["y"]),
                (right["x"], right["y"]),
            )
            if dist is None:
                continue
            if nearest_d is None or dist < nearest_d:
                nearest_d = dist
                nearest = right
        if nearest is not None and nearest_d is not None and str(left.get("id")) < str(nearest.get("id")):
            distances.append(
                {
                    "from": left.get("id"),
                    "to": nearest.get("id"),
                    "kind": "neighbor_bases",
                    "ground_distance": round(float(nearest_d), 2),
                }
            )
    return starts_out, expansions_out, distances


def describe_rocks(
    rocks: Sequence[Dict[str, Any]], pathing: np.ndarray
) -> List[Dict[str, Any]]:
    described = []
    rows, cols = pathing.shape
    for index, rock in enumerate(rocks):
        item = dict(rock)
        item["id"] = rock.get("id") or f"rock_{index}"
        radius = float(rock.get("radius") or rock.get("footprint_radius") or 1.5)
        item["footprint_radius"] = radius
        cx, cy = float(rock["x"]), float(rock["y"])
        openings = []
        blocked = 0
        span = int(math.ceil(radius)) + 2
        x0, y0 = _clamp_cell(pathing, cx, cy)
        for y in range(max(0, y0 - span), min(rows, y0 + span + 1)):
            for x in range(max(0, x0 - span), min(cols, x0 + span + 1)):
                if math.hypot((x + 0.5) - cx, (y + 0.5) - cy) > radius + 0.6:
                    continue
                if not pathing[y, x]:
                    blocked += 1
                for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < cols and 0 <= ny < rows and pathing[ny, nx]:
                        point = [round(nx + 0.5, 1), round(ny + 0.5, 1)]
                        if point not in openings:
                            openings.append(point)
        item["path_closed"] = {
            "blocked_cells": blocked,
            "adjacent_openings": openings[:12],
        }
        described.append(item)
    return described


def group_vision_blockers(cells: Sequence[Sequence[int]]) -> List[Dict[str, Any]]:
    if not cells:
        return []
    points = {(int(c[0]), int(c[1])) for c in cells}
    remaining = set(points)
    groups = []
    index = 0
    while remaining:
        start = remaining.pop()
        stack = [start]
        group = [start]
        while stack:
            x, y = stack.pop()
            for dx, dy in _NEIGHBORS:
                nxt = (x + dx, y + dy)
                if nxt in remaining:
                    remaining.remove(nxt)
                    stack.append(nxt)
                    group.append(nxt)
        cx = sum(x for x, _y in group) / len(group)
        cy = sum(y for _x, y in group) / len(group)
        groups.append(
            {
                "id": f"vision_{index}",
                "centroid": [round(cx + 0.5, 2), round(cy + 0.5, 2)],
                "cell_count": len(group),
                "cells": [[x, y] for x, y in group],
            }
        )
        index += 1
    return groups


def render_overview(catalog: Dict[str, Any], target_width: int = 72) -> str:
    pathing = catalog["grids"]["pathing"]
    height = catalog["grids"]["height"]
    jump = catalog["grids"].get("jump_cliffs")
    rows, cols = pathing.shape
    scale = max(1, int(math.ceil(cols / target_width)))
    out_w = int(math.ceil(cols / scale))
    out_h = int(math.ceil(rows / scale))
    grid = [[" " for _ in range(out_w)] for _ in range(out_h)]
    base_h = float(catalog.get("height_base") or 0.0)

    def put(x: float, y: float, char: str, priority: int) -> None:
        gx = int(math.floor(float(x))) // scale
        gy = int(math.floor(float(y))) // scale
        if not (0 <= gx < out_w and 0 <= gy < out_h):
            return
        current = grid[gy][gx]
        ranks = {
            " ": 0,
            ".": 1,
            ":": 1,
            "^": 1,
            "#": 2,
            "J": 3,
            "v": 3,
            "r": 4,
            "M": 5,
            "G": 5,
            "B": 6,
            "X": 6,
            "N": 6,
            "T": 7,
            "E": 8,
            "S": 9,
        }
        if ranks.get(char, 0) >= ranks.get(current, 0):
            grid[gy][gx] = char

    for y in range(rows):
        for x in range(cols):
            if pathing[y, x]:
                level = height_level_of(int(height[y, x]), base_h)
                char = "." if level <= 0 else (":" if level == 1 else "^")
            else:
                char = "#"
            if jump is not None and jump[y, x]:
                char = "J"
            put(x + 0.5, y + 0.5, char, 0)

    for ramp in catalog.get("ramps") or []:
        for cell in ramp.get("cells") or []:
            put(float(cell[0]), float(cell[1]), "r", 0)
    for blocker in catalog.get("vision_blockers") or []:
        for cell in blocker.get("cells") or []:
            put(float(cell[0]), float(cell[1]), "v", 0)
    for resource in catalog.get("resources") or []:
        if resource.get("role") == "blocker":
            put(resource["x"], resource["y"], "B", 0)
        elif resource.get("kind") == "geyser":
            put(resource["x"], resource["y"], "G", 0)
        else:
            put(resource["x"], resource["y"], "M", 0)
    for rock in catalog.get("destructible_rocks") or []:
        put(rock["x"], rock["y"], "X", 0)
    for obj in catalog.get("neutral_objects") or []:
        put(obj["x"], obj["y"], "N", 0)
    for tower in catalog.get("watchtowers") or []:
        put(tower["x"], tower["y"], "T", 0)
    for expansion in catalog.get("expansions") or []:
        put(expansion["x"], expansion["y"], "E", 0)
    for start in catalog.get("starts") or []:
        put(start["x"], start["y"], "S", 0)

    header = "    " + "".join(str((i * scale) % 10) for i in range(out_w))
    lines = [
        f"{catalog.get('file_stem') or catalog.get('map_name')} overview, {scale} cells per character",
        header,
    ]
    for gy in range(out_h - 1, -1, -1):
        world_y = gy * scale
        lines.append(f"{world_y:3d} " + "".join(grid[gy]))
    lines.append(
        "legend: S start, E expansion, M mineral, G geyser, B blocker mineral, "
        "X rock, N neutral, T tower, r ramp, J jump cliff, v vision blocker, "
        "# blocked, . low ground, : mid ground, ^ high ground"
    )
    return "\n".join(lines) + "\n"


def build_catalog(
    *,
    map_name: str,
    file_stem: str,
    file_name: str,
    content_hash: str,
    map_size: Sequence[int],
    playable_area: Dict[str, float],
    pathing: np.ndarray,
    height: np.ndarray,
    placement: np.ndarray,
    starts: Sequence[Dict[str, Any]],
    expansions: Sequence[Dict[str, Any]],
    ramps: Sequence[Dict[str, Any]],
    resources: Sequence[Dict[str, Any]],
    destructible_rocks: Sequence[Dict[str, Any]],
    watchtowers: Sequence[Dict[str, Any]],
    neutral_objects: Sequence[Dict[str, Any]],
    vision_blockers: Sequence[Sequence[int]],
    jump_cliffs: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    pathing = np.asarray(pathing)
    height = np.asarray(height)
    placement = np.asarray(placement)
    if jump_cliffs is None:
        jump_cliffs = compute_jump_cliffs(pathing, height)
    else:
        jump_cliffs = np.asarray(jump_cliffs, dtype=bool)
    base_height = walkable_base_height(pathing, height)
    start_rows = []
    for index, start in enumerate(starts):
        row = dict(start)
        row["id"] = start.get("id") or f"start_{index}"
        row["x"] = round(float(start["x"]), 2)
        row["y"] = round(float(start["y"]), 2)
        start_rows.append(row)
    expansion_rows = []
    for index, expansion in enumerate(expansions):
        row = dict(expansion)
        row["id"] = expansion.get("id") or f"exp_{index}"
        row["x"] = round(float(expansion["x"]), 2)
        row["y"] = round(float(expansion["y"]), 2)
        expansion_rows.append(row)
    assigned = assign_resources(resources, expansion_rows, height)
    owned = {row.get("expansion") for row in assigned if row.get("role") == "mining"}
    if owned:
        expansion_rows = [row for row in expansion_rows if row.get("id") in owned]
    ramp_rows = describe_ramps(ramps, height, base_height, list(start_rows) + expansion_rows)
    starts_out, expansions_out, distances = describe_bases(
        start_rows,
        expansion_rows,
        assigned,
        ramp_rows,
        pathing,
        height,
        base_height,
    )
    connectivity, regions = ground_regions_from_starts(pathing, starts_out)
    catalog = {
        "schema_version": SCHEMA_VERSION,
        "map_name": map_name,
        "file_stem": file_stem,
        "file_name": file_name,
        "content_hash": content_hash,
        "map_size": [int(map_size[0]), int(map_size[1])],
        "playable_area": {
            "x": float(playable_area.get("x", 0)),
            "y": float(playable_area.get("y", 0)),
            "width": float(playable_area.get("width", map_size[0])),
            "height": float(playable_area.get("height", map_size[1])),
        },
        "coordinate_frame": {
            "origin": "world",
            "x_increases": "east, higher column",
            "y_increases": "north, higher row",
            "cell_lookup": "floor(x), floor(y)",
            "grid_index": "[y, x]",
            "units": "game units; one pathing cell is 1 by 1",
            "same_frame_as_replay_positions": True,
        },
        "movement": {
            "ground": "pathing grid, 0 blocked and 1 walkable",
            "air": "air ignores ground pathing and cliff faces",
        },
        "height_base": round(base_height, 3),
        "height_tier": HEIGHT_TIER,
        "starts": starts_out,
        "expansions": expansions_out,
        "base_distances": distances,
        "ground_connectivity": connectivity,
        "unconnected_ground_regions": regions,
        "ramps": ramp_rows,
        "cliff_edges": cliff_edge_cells(pathing, height),
        "jump_cliffs": jump_cliff_groups(jump_cliffs, pathing, height),
        "chokes": detect_chokes(pathing),
        "resources": assigned,
        "destructible_rocks": describe_rocks(destructible_rocks, pathing),
        "vision_blockers": group_vision_blockers(vision_blockers),
        "watchtowers": [dict(row) for row in watchtowers],
        "neutral_objects": [dict(row) for row in neutral_objects],
        "grids": {
            "pathing": (pathing > 0).astype(np.uint8),
            "height": height.astype(np.uint8),
            "placement": (placement > 0).astype(np.uint8),
            "jump_cliffs": jump_cliffs.astype(np.uint8),
        },
    }
    catalog["overview"] = render_overview(catalog)
    return catalog


def save_catalog(catalog: Dict[str, Any], catalog_dir: Path = CATALOG_DIR) -> Path:
    directory = Path(catalog_dir)
    directory.mkdir(parents=True, exist_ok=True)
    stem = str(catalog["file_stem"])
    json_path, npz_path, overview_path = catalog_paths(stem, directory)
    grids = catalog["grids"]
    np.savez_compressed(
        npz_path,
        pathing=grids["pathing"],
        height=grids["height"],
        placement=grids["placement"],
        jump_cliffs=grids["jump_cliffs"],
    )
    meta = {key: value for key, value in catalog.items() if key != "grids"}
    json_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    overview_path.write_text(str(catalog.get("overview") or ""), encoding="utf-8")
    index_path = directory / "index.json"
    index: Dict[str, Any] = {"maps": []}
    if index_path.exists():
        try:
            index = json.loads(index_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            index = {"maps": []}
    maps = [row for row in index.get("maps") or [] if row.get("file_stem") != stem]
    maps.append(
        {
            "file_stem": stem,
            "map_name": catalog.get("map_name"),
            "content_hash": catalog.get("content_hash"),
            "schema_version": catalog.get("schema_version"),
        }
    )
    maps.sort(key=lambda row: str(row.get("file_stem")))
    index_path.write_text(json.dumps({"maps": maps}, indent=2), encoding="utf-8")
    return json_path


def load_catalog(name: str, catalog_dir: Path = CATALOG_DIR) -> Dict[str, Any]:
    stem = resolve_catalog_stem(name, catalog_dir)
    json_path, npz_path, overview_path = catalog_paths(stem, catalog_dir)
    meta = json.loads(json_path.read_text(encoding="utf-8"))
    with np.load(npz_path) as data:
        meta["grids"] = {
            "pathing": np.asarray(data["pathing"]),
            "height": np.asarray(data["height"]),
            "placement": np.asarray(data["placement"]),
            "jump_cliffs": np.asarray(data["jump_cliffs"]),
        }
    if overview_path.exists():
        meta["overview"] = overview_path.read_text(encoding="utf-8")
    return meta


def _in_box(x: float, y: float, box: Tuple[float, float, float, float]) -> bool:
    x0, y0, x1, y1 = box
    return x0 <= x <= x1 and y0 <= y <= y1


def crop_bounds(
    catalog: Dict[str, Any],
    *,
    center: Optional[Sequence[float]] = None,
    radius: float = 16.0,
    box: Optional[Sequence[float]] = None,
) -> Tuple[int, int, int, int]:
    pathing = catalog["grids"]["pathing"]
    rows, cols = pathing.shape
    if box is not None:
        x0, y0, x1, y1 = [float(v) for v in box]
        if x1 < x0:
            x0, x1 = x1, x0
        if y1 < y0:
            y0, y1 = y1, y0
    elif center is not None:
        cx, cy = float(center[0]), float(center[1])
        x0, y0, x1, y1 = cx - radius, cy - radius, cx + radius, cy + radius
    else:
        raise ValueError("crop needs a center or a box")
    ix0 = max(0, int(math.floor(x0)))
    iy0 = max(0, int(math.floor(y0)))
    ix1 = min(cols - 1, int(math.ceil(x1)))
    iy1 = min(rows - 1, int(math.ceil(y1)))
    if ix1 < ix0 or iy1 < iy0:
        raise ValueError("crop is outside the map")
    return ix0, iy0, ix1, iy1


def _overlay_marks(overlay: Optional[Dict[str, Any]]) -> List[Tuple[float, float, str]]:
    if not overlay:
        return []
    marks: List[Tuple[float, float, str]] = []

    def add_rows(rows: Iterable[Any], char: str) -> None:
        for row in rows or []:
            if not isinstance(row, dict):
                continue
            if "x" not in row or "y" not in row:
                continue
            marks.append((float(row["x"]), float(row["y"]), char))
            for order in row.get("orders") or []:
                if isinstance(order, dict) and order.get("x") is not None:
                    marks.append((float(order["x"]), float(order["y"]), "*"))
                elif isinstance(order, (list, tuple)) and len(order) >= 2:
                    marks.append((float(order[0]), float(order[1]), "*"))

    add_rows(overlay.get("own_army") or overlay.get("own") or [], "o")
    add_rows(overlay.get("own_overlords") or [], "O")
    add_rows(overlay.get("enemy_units") or [], "e")
    add_rows(overlay.get("enemy_structures") or [], "b")
    add_rows(overlay.get("enemy") or [], "e")
    return marks


def select_overlay_frame(
    report: Dict[str, Any], at_time: Optional[float]
) -> Optional[Dict[str, Any]]:
    frames = list(report.get("position_timeline") or [])
    if not frames:
        frames = list(report.get("frames") or [])
    if not frames:
        return None
    if at_time is None:
        return frames[0]
    return min(frames, key=lambda row: abs(float(row.get("t") or 0.0) - float(at_time)))


def render_crop(
    catalog: Dict[str, Any],
    *,
    center: Optional[Sequence[float]] = None,
    radius: float = 16.0,
    box: Optional[Sequence[float]] = None,
    overlay: Optional[Dict[str, Any]] = None,
) -> str:
    ix0, iy0, ix1, iy1 = crop_bounds(catalog, center=center, radius=radius, box=box)
    pathing = catalog["grids"]["pathing"]
    height = catalog["grids"]["height"]
    placement = catalog["grids"]["placement"]
    jump = catalog["grids"]["jump_cliffs"]
    base_h = float(catalog.get("height_base") or 0.0)
    width = ix1 - ix0 + 1
    height_n = iy1 - iy0 + 1
    chars = [["." for _ in range(width)] for _ in range(height_n)]

    def mark(x: float, y: float, char: str) -> None:
        gx = int(math.floor(float(x))) - ix0
        gy = int(math.floor(float(y))) - iy0
        if 0 <= gx < width and 0 <= gy < height_n:
            chars[gy][gx] = char

    for y in range(iy0, iy1 + 1):
        for x in range(ix0, ix1 + 1):
            if pathing[y, x]:
                level = height_level_of(int(height[y, x]), base_h)
                char = "." if level <= 0 else (":" if level == 1 else "^")
                if not placement[y, x]:
                    char = ","
            else:
                char = "#"
            if jump[y, x]:
                char = "J"
            chars[y - iy0][x - ix0] = char

    box_world = (ix0, iy0, ix1 + 1, iy1 + 1)
    nearby: List[str] = []
    for ramp in catalog.get("ramps") or []:
        hit = False
        for cell in ramp.get("cells") or []:
            if _in_box(float(cell[0]), float(cell[1]), box_world):
                mark(float(cell[0]), float(cell[1]), "r")
                hit = True
        if hit:
            nearby.append(
                f"ramp {ramp.get('id')} top {ramp.get('top')} bottom {ramp.get('bottom')} "
                f"width {ramp.get('width')} levels {ramp.get('connected_height_levels')}"
            )
    for resource in catalog.get("resources") or []:
        if not _in_box(float(resource["x"]), float(resource["y"]), box_world):
            continue
        if resource.get("role") == "blocker":
            mark(resource["x"], resource["y"], "B")
        elif resource.get("kind") == "geyser":
            mark(resource["x"], resource["y"], "G")
        else:
            mark(resource["x"], resource["y"], "M")
        nearby.append(
            f"{resource.get('kind')} {resource.get('type')} at "
            f"({resource['x']}, {resource['y']}) role {resource.get('role')} "
            f"expansion {resource.get('expansion')} amount {resource.get('amount')}"
        )
    for rock in catalog.get("destructible_rocks") or []:
        if _in_box(float(rock["x"]), float(rock["y"]), box_world):
            mark(rock["x"], rock["y"], "X")
            nearby.append(f"rock {rock.get('type')} at ({rock['x']}, {rock['y']})")
    for blocker in catalog.get("vision_blockers") or []:
        hit = False
        for cell in blocker.get("cells") or []:
            if _in_box(float(cell[0]), float(cell[1]), box_world):
                mark(float(cell[0]) + 0.5, float(cell[1]) + 0.5, "v")
                hit = True
        if hit:
            nearby.append(f"vision blocker {blocker.get('id')} at {blocker.get('centroid')}")
    for tower in catalog.get("watchtowers") or []:
        if _in_box(float(tower["x"]), float(tower["y"]), box_world):
            mark(tower["x"], tower["y"], "T")
            nearby.append(
                f"watchtower at ({tower['x']}, {tower['y']}) vision {tower.get('vision_radius')}"
            )
    for obj in catalog.get("neutral_objects") or []:
        if _in_box(float(obj["x"]), float(obj["y"]), box_world):
            mark(obj["x"], obj["y"], "N")
            nearby.append(f"neutral {obj.get('type')} at ({obj['x']}, {obj['y']})")
    for group in catalog.get("jump_cliffs") or []:
        cells = group.get("cells") or []
        if any(_in_box(float(c[0]), float(c[1]), box_world) for c in cells):
            nearby.append(
                f"jump cliff {group.get('id')} centroid {group.get('centroid')} "
                f"low {group.get('low_side')} high {group.get('high_side')}"
            )
    for start in catalog.get("starts") or []:
        if _in_box(float(start["x"]), float(start["y"]), box_world):
            mark(start["x"], start["y"], "S")
    for expansion in catalog.get("expansions") or []:
        if _in_box(float(expansion["x"]), float(expansion["y"]), box_world):
            mark(expansion["x"], expansion["y"], "E")
            nearby.append(
                f"expansion {expansion.get('id')} at ({expansion['x']}, {expansion['y']}) "
                f"level {expansion.get('height_level')} minerals "
                f"{expansion.get('mineral_line_relative_to_ramp')}"
            )
    for x, y, char in _overlay_marks(overlay):
        if _in_box(x, y, box_world):
            mark(x, y, char)
            nearby.append(f"overlay {char} at ({round(x, 1)}, {round(y, 1)})")

    lines = [
        f"{catalog.get('file_stem')} crop x {ix0}-{ix1} y {iy0}-{iy1}",
        "    " + "".join(str(x % 10) for x in range(ix0, ix1 + 1)),
    ]
    for gy in range(height_n - 1, -1, -1):
        lines.append(f"{iy0 + gy:3d} " + "".join(chars[gy]))
    lines.append(
        "legend: . low path, : mid path, ^ high path, , path not placeable, "
        "# blocked, J jump cliff, r ramp, M mineral, G geyser, B blocker mineral, "
        "X rock, v vision blocker, T tower, N neutral, S start, E expansion, "
        "o own unit, e enemy unit, b building, * order target"
    )
    if overlay is not None:
        lines.append(f"overlay t={overlay.get('t')} {overlay.get('t_fmt') or ''}".strip())
    if nearby:
        lines.append("nearby:")
        lines.extend(f"- {item}" for item in nearby[:80])
    # Height summary helps when characters collapse tiers.
    sample_h = int(height[(iy0 + iy1) // 2, (ix0 + ix1) // 2])
    lines.append(
        f"center height {sample_h}, level "
        f"{height_level_of(sample_h, base_h)}, crop cells {width}x{height_n}"
    )
    return "\n".join(lines) + "\n"


def query_point(catalog: Dict[str, Any], x: float, y: float) -> Dict[str, Any]:
    pathing = catalog["grids"]["pathing"]
    height = catalog["grids"]["height"]
    placement = catalog["grids"]["placement"]
    jump = catalog["grids"]["jump_cliffs"]
    raw = cell_height(height, x, y)
    nearest = None
    nearest_d = None
    for ramp in catalog.get("ramps") or []:
        top = ramp.get("top") or [0, 0]
        dist = math.hypot(float(top[0]) - float(x), float(top[1]) - float(y))
        if nearest_d is None or dist < nearest_d:
            nearest_d = dist
            nearest = {
                "id": ramp.get("id"),
                "top": ramp.get("top"),
                "bottom": ramp.get("bottom"),
                "distance": round(dist, 2),
            }
    cx, cy = _clamp_cell(pathing, x, y)
    return {
        "x": round(float(x), 2),
        "y": round(float(y), 2),
        "cell": [cx, cy],
        "height": raw,
        "height_level": height_level_of(raw, float(catalog.get("height_base") or 0.0)),
        "pathable": bool(pathing[cy, cx]),
        "placeable": bool(placement[cy, cx]),
        "jump_cliff": bool(jump[cy, cx]),
        "nearest_ramp": nearest,
    }


def query_height_difference(
    catalog: Dict[str, Any], a: Sequence[float], b: Sequence[float]
) -> Dict[str, Any]:
    left = query_point(catalog, float(a[0]), float(a[1]))
    right = query_point(catalog, float(b[0]), float(b[1]))
    return {
        "from": left,
        "to": right,
        "height_difference": int(right["height"]) - int(left["height"]),
        "different_height_levels": left["height_level"] != right["height_level"],
    }


def map_name_from_replay(replay_name: str) -> Optional[str]:
    stem = Path(str(replay_name)).stem
    parts = stem.split("__")
    if len(parts) >= 5:
        return parts[4]
    return None
