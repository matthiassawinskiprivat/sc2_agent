#!/usr/bin/env python3
"""
Isolated SpeedMining assignment debugger (no StarCraft II process).

Runs the same ``SpeedMiningController.step`` path the Teacher uses against
synthetic 1-base / 2-base fixtures and prints a seat map. Use this to iterate
on long-distance / saturation bugs without combat, BO, or a live game.

Examples:
  python tools/debug_mining_assign.py
  python tools/debug_mining_assign.py --scenario underfill_main
  python tools/debug_mining_assign.py --scenario oversat_ld --workers 22
  python tools/debug_mining_assign.py --list

Scenarios encode the E2 contracts in ``src/teacher/ECONOMY.md``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from unittest.mock import MagicMock

# Repo root on sys.path when run as ``python tools/debug_mining_assign.py``.
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from sc2.position import Point2

from src.runtime.mining_controller import (
    WORKERS_PER_MINERAL_FIELD,
    mining_assignment_minerals,
    mining_line_status,
)
from src.runtime.speed_mining_controller import SpeedMiningController


def _make_townhall(tag: int, pos: Point2, *, is_ready: bool = True) -> MagicMock:
    th = MagicMock()
    th.tag = tag
    th.position = pos
    th.is_ready = is_ready
    th.build_progress = 1.0 if is_ready else 0.4
    return th


def _make_mineral(tag: int, pos: Point2, *, contents: float = 1500.0) -> MagicMock:
    m = MagicMock()
    m.tag = tag
    m.position = pos
    m.mineral_contents = contents
    m.radius = 1.125
    m.distance_to = lambda p, _pos=pos: (
        (_pos.x - getattr(p, "x", getattr(p, "position", p).x)) ** 2
        + (_pos.y - getattr(p, "y", getattr(p, "position", p).y)) ** 2
    ) ** 0.5
    return m


def _make_worker(tag: int, pos: Point2) -> MagicMock:
    w = MagicMock()
    w.tag = tag
    w.position = pos
    w.orders = []
    w.is_idle = True
    w.is_gathering = False
    w.is_returning = False
    w.is_carrying_minerals = False
    w.is_carrying_vespene = False
    w.is_constructing = False
    w.order_target = None
    w.distance_to = lambda p, _pos=pos: (
        (_pos.x - getattr(p, "x", getattr(p, "position", p).x)) ** 2
        + (_pos.y - getattr(p, "y", getattr(p, "position", p).y)) ** 2
    ) ** 0.5
    w.move = MagicMock(return_value=f"move-{tag}")
    w.gather = MagicMock(return_value=f"gather-{tag}")
    return w


def _patches_line(origin: Point2, start_tag: int, n: int = 8) -> List[MagicMock]:
    return [
        _make_mineral(
            start_tag + i,
            Point2((origin.x + 5.0 + 0.5 * i, origin.y)),
        )
        for i in range(n)
    ]


SCENARIOS = {
    "underfill_main": {
        "doc": "1-base, 12 drones, 8 local patches (+ distant third). Expect 12 on main, 0 LD.",
        "bases": [(100, (0.0, 0.0))],
        "local_tags": 10,
        "distant": [(80, (90.0, 0.0))],
        "workers": 12,
        "allow_ld": True,
        "gas_quota": 0,
        "expect_on_local": 12,
        "expect_on_distant": 0,
    },
    "oversat_ld": {
        "doc": "1-base, 22 drones, 8 local. Expect 16 on main, 6 on closest distant.",
        "bases": [(100, (0.0, 0.0))],
        "local_tags": 10,
        "distant": [(80, (90.0, 0.0))],
        "workers": 22,
        "allow_ld": True,
        "gas_quota": 0,
        "expect_on_local": 16,
        "expect_on_distant": 6,
    },
    "two_base_underfill": {
        "doc": "2-base (16+16 seats), 20 drones. Expect all on local bases, 0 third-base LD.",
        "bases": [(100, (0.0, 0.0)), (101, (40.0, 0.0))],
        "local_tags": 10,
        "distant": [(80, (120.0, 0.0))],
        "workers": 20,
        "allow_ld": True,
        "gas_quota": 0,  # no extractors in fixture — pure mineral assign
        "expect_on_local": 20,
        "expect_on_distant": 0,
    },
    "unfinished_natural": {
        "doc": (
            "Ready main + unfinished natural, 12 drones. "
            "Expect all 12 on main; 0 on morphing expo line."
        ),
        "bases": [(100, (0.0, 0.0))],
        "unfinished_bases": [(101, (40.0, 0.0))],
        "local_tags": 10,
        "distant": [],
        "workers": 12,
        "allow_ld": True,
        "gas_quota": 0,
        "expect_on_local": 12,
        "expect_on_distant": 0,
    },
}


def build_bot(
    *,
    bases: Sequence[Tuple[int, Tuple[float, float]]],
    local_tag_start: int,
    distant: Sequence[Tuple[int, Tuple[float, float]]],
    n_workers: int,
    allow_ld: bool,
    gas_quota: int,
    unfinished_bases: Sequence[Tuple[int, Tuple[float, float]]] = (),
) -> Tuple[MagicMock, List[MagicMock], List[MagicMock], List[MagicMock]]:
    townhalls = [
        _make_townhall(tag, Point2(pos), is_ready=True) for tag, pos in bases
    ]
    unfinished = [
        _make_townhall(tag, Point2(pos), is_ready=False)
        for tag, pos in unfinished_bases
    ]
    local: List[MagicMock] = []
    tag = local_tag_start
    for th in townhalls:
        line = _patches_line(th.position, tag, 8)
        local.extend(line)
        tag += 10
    # Morphing-expo patches must sit on the map but must NOT count as local.
    unfinished_mins: List[MagicMock] = []
    for th in unfinished:
        line = _patches_line(th.position, tag, 8)
        unfinished_mins.extend(line)
        tag += 10
    distant_mins: List[MagicMock] = []
    for start_tag, pos in distant:
        distant_mins.extend(_patches_line(Point2(pos), start_tag, 8))
    # Count unfinished-line sticky as "distant" so scenarios can assert 0.
    distant_mins = unfinished_mins + distant_mins
    workers = [
        _make_worker(i, Point2((1.0 + 0.05 * i, 0.0)))
        for i in range(1, n_workers + 1)
    ]
    bot = MagicMock()
    bot._mine_anchor_pos = townhalls[0].position
    bot._allow_long_distance_mining = allow_ld
    bot._gas_worker_quota = gas_quota
    bot._executor_owns_gas = True  # Teacher path: mining does not recruit gas
    bot.townhalls = townhalls + unfinished
    bot.mineral_field = local + distant_mins
    bot.workers = workers
    bot.structures = MagicMock(
        return_value=MagicMock(ready=MagicMock(exists=False))
    )
    bot.vespene_geyser = []
    bot.do = MagicMock()
    return bot, workers, local, distant_mins


def summarize(
    ctrl: SpeedMiningController,
    local: Sequence[MagicMock],
    distant: Sequence[MagicMock],
    bot: MagicMock,
) -> Dict[str, Any]:
    local_tags = {int(m.tag) for m in local}
    distant_tags = {int(m.tag) for m in distant}
    on_local = sum(
        1 for t in ctrl._worker_to_patch.values() if int(t) in local_tags
    )
    on_distant = sum(
        1 for t in ctrl._worker_to_patch.values() if int(t) in distant_tags
    )
    per_local: Dict[int, int] = {int(m.tag): 0 for m in local}
    for mtag in ctrl._worker_to_patch.values():
        if int(mtag) in per_local:
            per_local[int(mtag)] += 1
    empty_local = sorted(t for t, n in per_local.items() if n == 0)
    under_local = sorted(t for t, n in per_local.items() if 0 < n < 2)
    assign_local, assign_distant = mining_assignment_minerals(bot)
    needs_ld, needs_replace = mining_line_status(bot)
    return {
        "allow_ld": bool(getattr(bot, "_allow_long_distance_mining", False)),
        "needs_ld": bool(needs_ld),
        "needs_replace": bool(needs_replace),
        "assignment_pool_local": len(assign_local),
        "assignment_pool_distant": len(assign_distant),
        "sticky_on_local": on_local,
        "sticky_on_distant": on_distant,
        "empty_local_patches": empty_local,
        "underfilled_local_patches": under_local,
        "gas_quota": int(getattr(bot, "_gas_worker_quota", 0) or 0),
        "workers": len(list(bot.workers)),
        "local_seats": len(local) * WORKERS_PER_MINERAL_FIELD,
    }


async def run_scenario(
    name: str,
    *,
    workers_override: Optional[int] = None,
) -> Dict[str, Any]:
    if name not in SCENARIOS:
        raise SystemExit(f"Unknown scenario {name!r}. Use --list.")
    cfg = SCENARIOS[name]
    n_workers = int(workers_override if workers_override is not None else cfg["workers"])
    bot, workers, local, distant = build_bot(
        bases=cfg["bases"],
        local_tag_start=int(cfg["local_tags"]),
        distant=cfg["distant"],
        n_workers=n_workers,
        allow_ld=bool(cfg["allow_ld"]),
        gas_quota=int(cfg["gas_quota"]),
        unfinished_bases=cfg.get("unfinished_bases") or (),
    )
    ctrl = SpeedMiningController()
    await ctrl.step(bot, {int(w.tag) for w in workers})
    summary = summarize(ctrl, local, distant, bot)
    summary["scenario"] = name
    summary["doc"] = cfg["doc"]
    summary["expect_on_local"] = cfg.get("expect_on_local")
    summary["expect_on_distant"] = cfg.get("expect_on_distant")
    ok = True
    if cfg.get("expect_on_local") is not None:
        ok = ok and summary["sticky_on_local"] == cfg["expect_on_local"]
    if cfg.get("expect_on_distant") is not None:
        ok = ok and summary["sticky_on_distant"] == cfg["expect_on_distant"]
    # Hard E2 invariant: never LD while a local patch is empty/underfilled.
    if summary["sticky_on_distant"] > 0 and (
        summary["empty_local_patches"] or summary["underfilled_local_patches"]
    ):
        ok = False
        summary["invariant_fail"] = "LD while local seats open"
    summary["ok"] = ok
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scenario",
        default="all",
        help="Scenario name, or 'all' (default).",
    )
    parser.add_argument("--workers", type=int, default=None, help="Override drone count.")
    parser.add_argument("--list", action="store_true", help="List scenarios and exit.")
    parser.add_argument("--json", action="store_true", help="Machine-readable output.")
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.list:
        for name, cfg in SCENARIOS.items():
            print(f"{name}: {cfg['doc']}")
        return 0

    names = list(SCENARIOS) if args.scenario == "all" else [args.scenario]
    results = [
        asyncio.run(run_scenario(n, workers_override=args.workers)) for n in names
    ]
    if args.json:
        print(json.dumps(results, indent=2))
    else:
        for row in results:
            status = "OK" if row["ok"] else "FAIL"
            print(f"[{status}] {row['scenario']}: {row['doc']}")
            print(
                f"  sticky local={row['sticky_on_local']}/{row['local_seats']} "
                f"distant={row['sticky_on_distant']} "
                f"pool_distant={row['assignment_pool_distant']} "
                f"needs_ld={row['needs_ld']}"
            )
            if row["empty_local_patches"]:
                print(f"  empty local patches: {row['empty_local_patches']}")
            if row["underfilled_local_patches"]:
                print(f"  underfilled local: {row['underfilled_local_patches']}")
            if row.get("invariant_fail"):
                print(f"  INVARIANT: {row['invariant_fail']}")
            exp_l, exp_d = row.get("expect_on_local"), row.get("expect_on_distant")
            if exp_l is not None or exp_d is not None:
                print(f"  expected local={exp_l} distant={exp_d}")
            print()
    return 0 if all(r["ok"] for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
