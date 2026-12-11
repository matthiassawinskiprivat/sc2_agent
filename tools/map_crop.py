#!/usr/bin/env python3
"""Crop and query a stored static map catalog."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.static_map_catalog import (  # noqa: E402
    CATALOG_DIR,
    load_catalog,
    query_height_difference,
    query_point,
    render_crop,
    select_overlay_frame,
    straight_line_blocked,
)


def parse_xy(raw: str) -> Tuple[float, float]:
    parts = [part.strip() for part in str(raw).replace(";", ",").split(",")]
    if len(parts) != 2:
        raise ValueError(f"Expected x,y, got {raw!r}")
    return float(parts[0]), float(parts[1])


def parse_box(raw: str) -> Tuple[float, float, float, float]:
    parts = [part.strip() for part in str(raw).replace(";", ",").split(",")]
    if len(parts) != 4:
        raise ValueError(f"Expected x0,y0,x1,y1, got {raw!r}")
    return float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3])


def parse_time(raw: Optional[str]) -> Optional[float]:
    if raw is None or raw == "":
        return None
    text = str(raw).strip()
    if ":" in text:
        minutes, seconds = text.split(":", 1)
        return float(minutes) * 60.0 + float(seconds)
    return float(text)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Crop or query a static map catalog")
    parser.add_argument("--map", required=True, help="Map stem, file name, or alias")
    parser.add_argument("--catalog-dir", type=Path, default=CATALOG_DIR)
    parser.add_argument("--center", default=None, help="Crop center x,y")
    parser.add_argument("--radius", type=float, default=16.0)
    parser.add_argument("--box", default=None, help="Crop box x0,y0,x1,y1")
    parser.add_argument("--overlay", type=Path, default=None, help="Detailed or combat JSON report")
    parser.add_argument("--at", default=None, help="Overlay time, seconds or mm:ss")
    parser.add_argument(
        "--query",
        choices=("point", "height", "pathable", "nearest-ramp", "height-level", "height-diff"),
        default=None,
    )
    parser.add_argument("--at-point", default=None, help="Query point x,y")
    parser.add_argument("--from-point", default=None, help="Start x,y for height difference or path check")
    parser.add_argument("--to-point", default=None, help="End x,y for height difference or path check")
    parser.add_argument(
        "--path-check",
        action="store_true",
        help="Report whether the straight ground line is blocked",
    )
    parser.add_argument("--overview", action="store_true", help="Print the stored coarse overview")
    args = parser.parse_args(argv)

    try:
        catalog = load_catalog(args.map, args.catalog_dir)
    except (FileNotFoundError, OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1

    try:
        if args.overview:
            sys.stdout.write(str(catalog.get("overview") or ""))
            return 0
        if args.path_check:
            if not args.from_point or not args.to_point:
                raise ValueError("--path-check needs --from-point and --to-point")
            result = straight_line_blocked(
                catalog["grids"]["pathing"],
                parse_xy(args.from_point),
                parse_xy(args.to_point),
                height=catalog["grids"]["height"],
                jump_cliffs=catalog["grids"]["jump_cliffs"],
            )
            print(json.dumps(result, indent=2))
            return 0
        if args.query:
            if args.query == "height-diff":
                if not args.from_point or not args.to_point:
                    raise ValueError("--query height-diff needs --from-point and --to-point")
                result = query_height_difference(
                    catalog, parse_xy(args.from_point), parse_xy(args.to_point)
                )
                print(json.dumps(result, indent=2))
                return 0
            point = args.at_point or args.center
            if not point:
                raise ValueError("point query needs --at-point or --center")
            info = query_point(catalog, *parse_xy(point))
            if args.query == "height":
                print(json.dumps({"height": info["height"], "cell": info["cell"]}, indent=2))
            elif args.query == "pathable":
                print(json.dumps({"pathable": info["pathable"], "cell": info["cell"]}, indent=2))
            elif args.query == "nearest-ramp":
                print(json.dumps({"nearest_ramp": info["nearest_ramp"]}, indent=2))
            elif args.query == "height-level":
                print(
                    json.dumps(
                        {"height_level": info["height_level"], "height": info["height"]},
                        indent=2,
                    )
                )
            else:
                print(json.dumps(info, indent=2))
            return 0

        overlay = None
        if args.overlay is not None:
            report = json.loads(Path(args.overlay).read_text(encoding="utf-8"))
            overlay = select_overlay_frame(report, parse_time(args.at))
        if args.box:
            text = render_crop(catalog, box=parse_box(args.box), overlay=overlay)
        elif args.center:
            text = render_crop(
                catalog,
                center=parse_xy(args.center),
                radius=float(args.radius),
                overlay=overlay,
            )
        else:
            raise ValueError("crop needs --center or --box")
        sys.stdout.write(text)
        return 0
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
