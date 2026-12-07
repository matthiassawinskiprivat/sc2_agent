#!/usr/bin/env python3
"""
Run TeacherBot matrix games locally (no Docker).

Default: ling_rush × Hard × T/Z/P × all top-level ladder AIE maps × 3 repeats.
Parallel SC2 processes, JSONL results, loss-only replays, abort after >max_losses.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

LADDER_DIR = ROOT / "train" / "maps" / "ladder"
DEFAULT_OUT_DIR = ROOT / "artifacts" / "teacher_matrix"
DEFAULT_REPLAY_DIR = ROOT / "replays" / "teacher_matrix"
DEFAULT_RACES = ("Terran", "Zerg", "Protoss")
DEFAULT_REPEATS = 3
DEFAULT_WORKERS = 2
DEFAULT_MAX_LOSSES = 10
LOSS_RESULTS = frozenset({"Defeat", "Error", "Unknown"})


@dataclass(frozen=True)
class MatrixJob:
    job_id: str
    strategy: str
    difficulty: str
    enemy_race: str
    map_name: str
    map_path: str
    rep: int


def discover_ladder_maps(ladder_dir: Path = LADDER_DIR) -> List[Path]:
    """Top-level ``*.SC2Map`` only (skip build_agent / drop / …)."""
    if not ladder_dir.is_dir():
        return []
    return sorted(p for p in ladder_dir.glob("*.SC2Map") if p.is_file())


def resolve_maps(spec: Optional[str], ladder_dir: Path = LADDER_DIR) -> List[Path]:
    """
    ``None`` / ``all`` → every top-level ladder map.
    Comma list of stems or paths otherwise.
    """
    all_maps = discover_ladder_maps(ladder_dir)
    by_stem = {p.stem.lower(): p for p in all_maps}
    if spec is None or spec.strip().lower() in ("", "all"):
        return all_maps
    out: List[Path] = []
    for part in spec.split(","):
        token = part.strip()
        if not token:
            continue
        path = Path(token)
        if path.suffix.lower() != ".sc2map":
            # Stem match against ladder dir.
            hit = by_stem.get(token.lower()) or by_stem.get(
                token.lower().removesuffix(".sc2map")
            )
            if hit is None:
                candidate = ladder_dir / f"{token}.SC2Map"
                if candidate.exists():
                    hit = candidate
            if hit is None:
                raise FileNotFoundError(f"Unknown map stem: {token}")
            out.append(hit)
            continue
        if not path.is_absolute():
            path = (ROOT / path).resolve() if not path.exists() else path.resolve()
        if not path.exists():
            raise FileNotFoundError(f"Map not found: {path}")
        out.append(path)
    return out


def make_job_id(
    strategy: str, difficulty: str, enemy_race: str, map_name: str, rep: int
) -> str:
    return f"{strategy}__{difficulty}__{enemy_race}__{map_name}__r{rep:02d}"


def expand_matrix(
    *,
    maps: Sequence[Path],
    races: Sequence[str],
    strategy: str,
    difficulty: str,
    repeats: int,
) -> List[MatrixJob]:
    jobs: List[MatrixJob] = []
    for map_path in maps:
        for race in races:
            for rep in range(1, int(repeats) + 1):
                map_name = map_path.stem
                job_id = make_job_id(strategy, difficulty, race, map_name, rep)
                try:
                    rel = str(map_path.resolve().relative_to(ROOT))
                except ValueError:
                    rel = str(map_path)
                jobs.append(
                    MatrixJob(
                        job_id=job_id,
                        strategy=strategy,
                        difficulty=difficulty,
                        enemy_race=race,
                        map_name=map_name,
                        map_path=rel.replace("\\", "/"),
                        rep=rep,
                    )
                )
    return jobs


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def normalize_result(raw: Any) -> Tuple[str, bool]:
    """Return ``(result_label, won)``."""
    if raw is None:
        return "Unknown", False
    name = getattr(raw, "name", None) or str(raw)
    name = str(name)
    if name.startswith("Result."):
        name = name.split(".", 1)[1]
    # python-sc2 uses Victory / Defeat / Tie / Undecided
    if name == "Victory":
        return "Victory", True
    if name == "Defeat":
        return "Defeat", False
    if name == "Tie":
        return "Tie", False
    if name in ("Undecided", "Unknown"):
        return "Unknown", False
    return name, False


def counts_as_loss(result_label: str) -> bool:
    return result_label in LOSS_RESULTS


def load_results_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def done_job_ids(rows: Iterable[Dict[str, Any]]) -> Set[str]:
    return {str(r["job_id"]) for r in rows if r.get("job_id")}


def count_losses(rows: Iterable[Dict[str, Any]]) -> int:
    n = 0
    for r in rows:
        label = str(r.get("result") or "")
        if counts_as_loss(label):
            n += 1
    return n


def append_result(path: Path, row: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        fh.flush()


def _patch_sc2_window(slot: int) -> None:
    """
    Small, side-by-side SC2 windows so two parallel games are visible.

    python-sc2 ``run_game`` does not expose resolution/placement; patch
    ``SC2Process.__init__`` defaults for this worker process only.
    """
    import sc2.sc2process as sc2proc

    orig_init = sc2proc.SC2Process.__init__

    def _init(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        kwargs.setdefault("fullscreen", False)
        kwargs.setdefault("resolution", (640, 360))
        # Slot 0 left, slot 1 right, wrap for workers>2.
        col = int(slot) % 2
        row = int(slot) // 2
        kwargs.setdefault("placement", (20 + col * 660, 40 + row * 400))
        return orig_init(self, *args, **kwargs)

    sc2proc.SC2Process.__init__ = _init  # type: ignore[method-assign]


def _run_job_worker(payload: Dict[str, Any]) -> Dict[str, Any]:
    """
    Child-process entry: play one game, keep replay only on Defeat.

    Import ``run_one_game`` inside the worker so the parent stays light.
    """
    started = _utc_now_iso()
    t0 = datetime.now(timezone.utc)
    job_id = str(payload["job_id"])
    slot = int(payload.get("worker_slot", 0) or 0)
    stagger_s = float(payload.get("launch_stagger_s", 0) or 0)
    map_path = Path(payload["map_path"])
    if not map_path.is_absolute():
        map_path = (ROOT / map_path).resolve()
    replay_dir = Path(payload["replay_dir"])
    replay_dir.mkdir(parents=True, exist_ok=True)
    final_replay = replay_dir / f"{job_id}.SC2Replay"

    row: Dict[str, Any] = {
        "job_id": job_id,
        "strategy": payload["strategy"],
        "difficulty": payload["difficulty"],
        "enemy_race": payload["enemy_race"],
        "map": payload["map_name"],
        "map_path": payload["map_path"],
        "rep": int(payload["rep"]),
        "result": "Error",
        "result_raw": None,
        "won": False,
        "error": None,
        "replay_path": None,
        "started_at": started,
        "finished_at": None,
        "duration_s": None,
        "worker_pid": os.getpid(),
        "worker_slot": slot,
    }

    # Stagger SC2 launches so two clients do not hit the same install mutex.
    if slot > 0 and stagger_s > 0:
        time.sleep(stagger_s * slot)

    tmp_replay: Optional[Path] = None
    try:
        _patch_sc2_window(slot)
        from run_teacher import run_one_game

        fd, tmp_name = tempfile.mkstemp(suffix=".SC2Replay", prefix=f"tm_{job_id}_")
        os.close(fd)
        tmp_replay = Path(tmp_name)
        # SC2 may refuse to overwrite odd temp names — start empty file ok.
        if tmp_replay.exists():
            tmp_replay.unlink(missing_ok=True)

        print(
            f"START slot={slot} pid={os.getpid()} {job_id}",
            flush=True,
        )
        raw = run_one_game(
            map_path=map_path,
            strategy=str(payload["strategy"]),
            enemy_race=str(payload["enemy_race"]),
            difficulty=str(payload["difficulty"]),
            realtime=False,
            disable_fog=False,
            max_steps=payload.get("max_steps"),
            save_replay_as=str(tmp_replay),
            fullscreen=False,
            sc2path=payload.get("sc2path"),
        )
        label, won = normalize_result(raw)
        row["result"] = label
        row["result_raw"] = f"Result.{getattr(raw, 'name', raw)}"
        row["won"] = bool(won)

        if label == "Defeat" and tmp_replay is not None and tmp_replay.exists():
            if final_replay.exists():
                final_replay.unlink()
            shutil.move(str(tmp_replay), str(final_replay))
            try:
                rel = str(final_replay.resolve().relative_to(ROOT))
            except ValueError:
                rel = str(final_replay)
            row["replay_path"] = rel.replace("\\", "/")
            tmp_replay = None
    except Exception as exc:  # noqa: BLE001 — suite must record failures
        row["result"] = "Error"
        row["result_raw"] = None
        row["won"] = False
        row["error"] = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
    finally:
        if tmp_replay is not None and tmp_replay.exists():
            try:
                tmp_replay.unlink()
            except OSError:
                pass
        finished = datetime.now(timezone.utc)
        row["finished_at"] = finished.astimezone().isoformat(timespec="seconds")
        row["duration_s"] = round((finished - t0).total_seconds(), 1)
    return row


def write_summary(
    rows: Sequence[Dict[str, Any]],
    path: Path,
    *,
    aborted: Optional[str] = None,
    max_losses: int = DEFAULT_MAX_LOSSES,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    total = len(rows)
    wins = sum(1 for r in rows if r.get("won"))
    losses = count_losses(rows)
    by_race: Dict[str, List[Dict[str, Any]]] = {}
    by_map: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        by_race.setdefault(str(r.get("enemy_race")), []).append(r)
        by_map.setdefault(str(r.get("map")), []).append(r)

    lines = [
        "# Teacher matrix summary",
        "",
        f"- games: **{total}**",
        f"- wins: **{wins}**",
        f"- losses (Defeat/Error/Unknown): **{losses}**"
        + (f" / budget {max_losses}" if max_losses > 0 else ""),
    ]
    if aborted:
        lines.append(f"- **aborted:** {aborted}")
    lines.extend(["", "## By race", ""])
    for race, group in sorted(by_race.items()):
        w = sum(1 for r in group if r.get("won"))
        lines.append(f"- {race}: {w}/{len(group)} wins")
    lines.extend(["", "## By map", ""])
    for mname, group in sorted(by_map.items()):
        w = sum(1 for r in group if r.get("won"))
        lines.append(f"- {mname}: {w}/{len(group)} wins")
    loss_replays = [
        str(r.get("replay_path"))
        for r in rows
        if r.get("replay_path") and counts_as_loss(str(r.get("result")))
    ]
    lines.extend(["", "## Loss replays", ""])
    if loss_replays:
        for p in loss_replays:
            lines.append(f"- `{p}`")
    else:
        lines.append("- (none)")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def clear_previous_run(out_dir: Path, replay_dir: Path) -> Dict[str, int]:
    """
    Wipe prior matrix artifacts so a **new** suite starts clean.

    Only called with ``--fresh``. Default runs never delete loss replays so you
    can inspect them after the suite finishes (or aborts on loss budget).
    """
    removed = {"results": 0, "summary": 0, "replays": 0}
    results_path = out_dir / "results.jsonl"
    summary_path = out_dir / "summary.md"
    if results_path.is_file():
        results_path.unlink()
        removed["results"] = 1
    if summary_path.is_file():
        summary_path.unlink()
        removed["summary"] = 1
    if replay_dir.is_dir():
        for p in replay_dir.glob("*.SC2Replay"):
            try:
                p.unlink()
                removed["replays"] += 1
            except OSError:
                pass
    return removed


def run_suite(
    *,
    jobs: Sequence[MatrixJob],
    out_dir: Path,
    replay_dir: Path,
    workers: int,
    max_losses: int,
    sc2path: Optional[str],
    max_steps: Optional[int],
    fresh: bool = False,
) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    replay_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.jsonl"
    summary_path = out_dir / "summary.md"

    if fresh:
        cleared = clear_previous_run(out_dir, replay_dir)
        print(
            f"--fresh: removed results={cleared['results']} "
            f"summary={cleared['summary']} replays={cleared['replays']}",
            flush=True,
        )

    existing = load_results_jsonl(results_path)
    done = done_job_ids(existing)
    losses = count_losses(existing)
    pending = [j for j in jobs if j.job_id not in done]

    print(
        f"Matrix: {len(jobs)} jobs total, {len(done)} done, {len(pending)} pending, "
        f"losses so far={losses}, max_losses={max_losses}, workers={workers}",
        flush=True,
    )

    aborted: Optional[str] = None
    if max_losses > 0 and losses > max_losses:
        aborted = f"loss budget already exceeded ({losses} > {max_losses})"
        print(f"Abort before start: {aborted}", flush=True)
        all_rows = existing
        write_summary(
            all_rows, summary_path, aborted=aborted, max_losses=max_losses
        )
        return 2

    if not pending:
        write_summary(existing, summary_path, max_losses=max_losses)
        print("Nothing to do — all jobs already in results.jsonl.", flush=True)
        return 0

    payloads = [
        {
            **asdict(job),
            "replay_dir": str(replay_dir),
            "sc2path": sc2path,
            "max_steps": max_steps,
        }
        for job in pending
    ]

    all_rows = list(existing)
    stop_submitting = False

    # Submit in waves so we can stop after loss budget without queuing everything.
    idx = 0
    in_flight = {}
    with ProcessPoolExecutor(max_workers=max(1, int(workers))) as pool:
        def _submit_next() -> None:
            nonlocal idx
            while (
                not stop_submitting
                and idx < len(payloads)
                and len(in_flight) < max(1, int(workers))
            ):
                if max_losses > 0 and losses > max_losses:
                    break
                fut = pool.submit(_run_job_worker, payloads[idx])
                in_flight[fut] = payloads[idx]["job_id"]
                idx += 1

        _submit_next()
        while in_flight:
            done_futs, _ = wait(in_flight.keys(), return_when=FIRST_COMPLETED)
            for fut in done_futs:
                job_id = in_flight.pop(fut)
                try:
                    row = fut.result()
                except Exception as exc:  # noqa: BLE001
                    row = {
                        "job_id": job_id,
                        "result": "Error",
                        "won": False,
                        "error": f"{type(exc).__name__}: {exc}",
                        "replay_path": None,
                        "finished_at": _utc_now_iso(),
                    }
                append_result(results_path, row)
                all_rows.append(row)
                if counts_as_loss(str(row.get("result"))):
                    losses += 1
                print(
                    f"[{len(all_rows)}/{len(jobs)}] {row.get('job_id')} → "
                    f"{row.get('result')} (losses={losses})",
                    flush=True,
                )
                if max_losses > 0 and losses > max_losses:
                    stop_submitting = True
                    aborted = f"loss budget exceeded ({losses} > {max_losses})"
                    print(f"Abort: {aborted} — draining in-flight only.", flush=True)
            if not stop_submitting:
                _submit_next()
            # When aborting, do not submit more; wait for remaining in_flight.

    write_summary(all_rows, summary_path, aborted=aborted, max_losses=max_losses)
    print(f"Wrote {results_path}", flush=True)
    print(f"Wrote {summary_path}", flush=True)
    return 2 if aborted else 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="TeacherBot ladder matrix (local, no Docker)")
    p.add_argument("--strategy", default="ling_rush")
    p.add_argument(
        "--difficulty",
        default="Hard",
        choices=[
            "VeryEasy",
            "Easy",
            "Medium",
            "Hard",
            "VeryHard",
            "CheatVision",
            "CheatMoney",
            "CheatInsane",
        ],
    )
    p.add_argument(
        "--races",
        default=",".join(DEFAULT_RACES),
        help="Comma-separated enemy races (default: Terran,Zerg,Protoss)",
    )
    p.add_argument(
        "--maps",
        default="all",
        help="all | comma-separated map stems/paths (default: all ladder top-level)",
    )
    p.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    p.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    p.add_argument(
        "--max-losses",
        type=int,
        default=DEFAULT_MAX_LOSSES,
        help="Abort when losses > this (0 = no abort). Default 10.",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="results.jsonl + summary.md directory",
    )
    p.add_argument(
        "--replay-dir",
        type=Path,
        default=DEFAULT_REPLAY_DIR,
        help="Defeat replays directory",
    )
    p.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Smoke: leave each game after N bot steps",
    )
    p.add_argument(
        "--sc2path",
        default=os.environ.get("SC2PATH"),
        help="StarCraft II install dir",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print job count / first jobs and exit (no SC2)",
    )
    p.add_argument(
        "--fresh",
        action="store_true",
        help=(
            "New suite: delete prior results.jsonl/summary.md and "
            "replays/teacher_matrix/*.SC2Replay before starting. "
            "Default keeps loss replays for manual review / resume."
        ),
    )
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        maps = resolve_maps(args.maps)
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    if not maps:
        print(f"No maps found under {LADDER_DIR}", file=sys.stderr)
        return 1

    races = [r.strip() for r in str(args.races).split(",") if r.strip()]
    jobs = expand_matrix(
        maps=maps,
        races=races,
        strategy=args.strategy,
        difficulty=args.difficulty,
        repeats=int(args.repeats),
    )
    if args.dry_run:
        print(f"maps={len(maps)} races={races} repeats={args.repeats} → {len(jobs)} jobs")
        for job in jobs[:8]:
            print(f"  {job.job_id}")
        if len(jobs) > 8:
            print(f"  … +{len(jobs) - 8} more")
        return 0

    return run_suite(
        jobs=jobs,
        out_dir=Path(args.out_dir),
        replay_dir=Path(args.replay_dir),
        workers=int(args.workers),
        max_losses=int(args.max_losses),
        sc2path=args.sc2path,
        max_steps=args.max_steps,
        fresh=bool(args.fresh),
    )


if __name__ == "__main__":
    raise SystemExit(main())
