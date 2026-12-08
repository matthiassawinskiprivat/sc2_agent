#!/usr/bin/env python3
"""
Run TeacherBot matrix games locally (no Docker).

Default: **``ling_rush`` only** (the sole top-level opening) × Hard × **all
named Blizzard AI builds** (Rush/Timing/Power/Macro/Air) × T/Z/P × **current
AI Arena season map pool** × **1** game each. Midgame YAMLs
(``bane_transition``, ``roach_transition``, ``roach_contain``, ``roach_timing``)
are **transitions** reached in-game via ``ling_rush`` switches — not default
matrix starts. Pass ``--strategies all`` / a comma list only to force those BO
starts (still race-gated). ``--maps all`` uses every local ladder file.
``Random`` race / strategy and ``RandomBuild`` are excluded. Loss replays:
``{strategy}__{difficulty}__{race}__{ai_build}__{map}__r{rep}.SC2Replay``.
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
# Blizzard Computer personalities — default = every named build; never RandomBuild.
NAMED_AI_BUILDS = ("Rush", "Timing", "Power", "Macro", "Air")
DEFAULT_AI_BUILDS = NAMED_AI_BUILDS
_SKIP_AI_BUILDS = frozenset({"randombuild", "random"})
# Sc2 AI Arena 2026 Season 2 — https://aiarena.net/competitions/38/
# Keep in sync with the open competition map list; update when the season rolls.
AI_ARENA_SEASON_MAPS = (
    "MagannathaAIE_v2",
    "UltraloveAIE_v2",
    "LeyLinesAIE_v3",
    "TorchesAIE_v4",
    "PersephoneAIE_v4",
    "IncorporealAIE_v4",
    "PylonAIE_v4",
)
# Local ``train/maps/ladder`` may still ship unversioned Magannatha/Ultralove.
_MAP_STEM_ALIASES: Dict[str, Tuple[str, ...]] = {
    "MagannathaAIE_v2": ("MagannathaAIE",),
    "UltraloveAIE_v2": ("UltraloveAIE",),
}
DEFAULT_REPEATS = 1
DEFAULT_WORKERS = 2
DEFAULT_MAX_LOSSES = 10
LOSS_RESULTS = frozenset({"Defeat", "Error", "Unknown"})
# Opening / named BO YAMLs only — never treat ``random`` as a strategy.
_SKIP_STRATEGY_NAMES = frozenset({"random"})
# Sole top-level opening. Everything else under strategies/ is a midgame
# transition switched into from ling_rush (not a default matrix start).
DEFAULT_STRATEGIES = ("ling_rush",)
# Midgame BO race gates (when forced via --strategies) — DO NOT widen to full
# T/Z/P without updating AGENTS.md § Ladder matrix suite + tests.
# Aligned with ``ling_rush.yaml`` switches + ``roach_timing`` header.
# Strategies omitted here (e.g. ling_rush) face every requested race.
_STRATEGY_ENEMY_RACES: Dict[str, frozenset] = {
    "bane_transition": frozenset({"Terran"}),  # never Z/P
    "roach_transition": frozenset({"Zerg", "Protoss"}),  # never T
    "roach_contain": frozenset({"Protoss"}),
    "roach_timing": frozenset({"Zerg", "Protoss"}),  # never T
}


@dataclass(frozen=True)
class MatrixJob:
    job_id: str
    strategy: str
    difficulty: str
    enemy_race: str
    ai_build: str
    map_name: str
    map_path: str
    rep: int


def discover_ladder_maps(ladder_dir: Path = LADDER_DIR) -> List[Path]:
    """Top-level ``*.SC2Map`` only (skip build_agent / drop / …)."""
    if not ladder_dir.is_dir():
        return []
    return sorted(p for p in ladder_dir.glob("*.SC2Map") if p.is_file())


def _resolve_map_stem(token: str, by_stem: Dict[str, Path], ladder_dir: Path) -> Path:
    """Match a map stem (exact, then season aliases) under ``ladder_dir``."""
    key = token.lower().removesuffix(".sc2map")
    candidates: List[str] = [key]
    for canon, aliases in _MAP_STEM_ALIASES.items():
        alias_keys = {canon.lower(), *(a.lower() for a in aliases)}
        if key in alias_keys:
            candidates.extend([canon.lower(), *(a.lower() for a in aliases)])
            break
    seen: Set[str] = set()
    for cand in candidates:
        if cand in seen:
            continue
        seen.add(cand)
        hit = by_stem.get(cand)
        if hit is not None:
            return hit
    candidate = ladder_dir / f"{Path(token).stem}.SC2Map"
    if candidate.exists():
        return candidate
    raise FileNotFoundError(
        f"Unknown map stem: {token!r} (looked in {ladder_dir})"
    )


def resolve_season_maps(
    ladder_dir: Path = LADDER_DIR,
) -> Tuple[List[Path], List[str]]:
    """
    Current AI Arena season pool (``AI_ARENA_SEASON_MAPS``).

    Returns ``(found_paths, missing_canonical_stems)``. Raises if none found.
    """
    all_maps = discover_ladder_maps(ladder_dir)
    by_stem = {p.stem.lower(): p for p in all_maps}
    out: List[Path] = []
    missing: List[str] = []
    for stem in AI_ARENA_SEASON_MAPS:
        try:
            path = _resolve_map_stem(stem, by_stem, ladder_dir)
        except FileNotFoundError:
            missing.append(stem)
            continue
        if path not in out:
            out.append(path)
    if not out:
        raise FileNotFoundError(
            "No AI Arena season maps found under "
            f"{ladder_dir}. Expected one of {list(AI_ARENA_SEASON_MAPS)}"
            + (f"; missing={missing}" if missing else "")
        )
    return out, missing


def resolve_maps(spec: Optional[str], ladder_dir: Path = LADDER_DIR) -> List[Path]:
    """
    ``None`` / empty / ``default`` / ``season`` → current AI Arena season pool.
    ``all`` → every top-level ladder map.
    Comma list of stems or paths otherwise.
    """
    all_maps = discover_ladder_maps(ladder_dir)
    by_stem = {p.stem.lower(): p for p in all_maps}
    raw = "" if spec is None else str(spec).strip()
    if raw.lower() in ("", "default", "season"):
        found, _missing = resolve_season_maps(ladder_dir)
        return found
    if raw.lower() == "all":
        return all_maps
    out: List[Path] = []
    for part in raw.split(","):
        token = part.strip()
        if not token:
            continue
        path = Path(token)
        if path.suffix.lower() != ".sc2map":
            out.append(_resolve_map_stem(token, by_stem, ladder_dir))
            continue
        if not path.is_absolute():
            path = (ROOT / path).resolve() if not path.exists() else path.resolve()
        if not path.exists():
            raise FileNotFoundError(f"Map not found: {path}")
        out.append(path)
    return out


def make_job_id(
    strategy: str,
    difficulty: str,
    enemy_race: str,
    ai_build: str,
    map_name: str,
    rep: int,
) -> str:
    """Stable id — also the Defeat replay stem (strategy is always first)."""
    return (
        f"{strategy}__{difficulty}__{enemy_race}__{ai_build}__"
        f"{map_name}__r{rep:02d}"
    )


def discover_strategies() -> List[str]:
    """All Teacher YAML strategies except ``random``."""
    from src.teacher.strategy import load_strategies

    names = sorted(load_strategies().keys())
    return [n for n in names if str(n).lower() not in _SKIP_STRATEGY_NAMES]


def resolve_strategies(spec: Optional[str]) -> List[str]:
    """
    Default / ``None`` / empty / ``default`` → ``ling_rush`` only (opening).

    ``all`` → every non-random YAML (includes midgame transitions as starts —
    for explicit drills only). Comma list otherwise (``random`` dropped).
    """
    available = discover_strategies()
    by_lower = {n.lower(): n for n in available}
    raw = "" if spec is None else str(spec).strip()
    if raw.lower() in ("", "default"):
        missing = [n for n in DEFAULT_STRATEGIES if n.lower() not in by_lower]
        if missing:
            raise FileNotFoundError(
                f"Default opening strategies missing: {missing}. Have: {available}"
            )
        return [by_lower[n.lower()] for n in DEFAULT_STRATEGIES]
    if raw.lower() == "all":
        return available
    out: List[str] = []
    for part in raw.split(","):
        token = part.strip()
        if not token:
            continue
        if token.lower() in _SKIP_STRATEGY_NAMES:
            continue
        hit = by_lower.get(token.lower())
        if hit is None:
            raise FileNotFoundError(
                f"Unknown strategy: {token!r}. Have: {available}"
            )
        if hit not in out:
            out.append(hit)
    if not out:
        raise FileNotFoundError(
            f"No strategies resolved from {spec!r} (random excluded). "
            f"Have: {available}"
        )
    return out


def resolve_races(spec: str) -> List[str]:
    """Comma races; ``Random`` is never included."""
    out: List[str] = []
    for part in str(spec).split(","):
        token = part.strip()
        if not token:
            continue
        if token.lower() == "random":
            continue
        if token not in out:
            out.append(token)
    if not out:
        raise ValueError(
            "No enemy races left after excluding Random "
            f"(got {spec!r})"
        )
    return out


def resolve_ai_builds(spec: Optional[str]) -> List[str]:
    """
    Default / ``all`` / empty → every named build (Rush/Timing/Power/Macro/Air).

    ``RandomBuild`` is never included (matrix must be reproducible).
    """
    by_lower = {b.lower(): b for b in NAMED_AI_BUILDS}
    raw = "all" if spec is None else str(spec).strip()
    if raw.lower() in ("", "default", "all"):
        return list(DEFAULT_AI_BUILDS)
    out: List[str] = []
    for part in raw.split(","):
        token = part.strip()
        if not token:
            continue
        if token.lower() in _SKIP_AI_BUILDS:
            continue
        hit = by_lower.get(token.lower())
        if hit is None:
            raise ValueError(
                f"Unknown ai_build={token!r}. Choose from {list(NAMED_AI_BUILDS)} "
                f"(RandomBuild excluded) or 'all'."
            )
        if hit not in out:
            out.append(hit)
    if not out:
        raise ValueError(
            "No AI builds left after excluding RandomBuild "
            f"(got {spec!r})"
        )
    return out


def strategy_allows_enemy_race(strategy: str, enemy_race: str) -> bool:
    """True if this strategy should be matrix-tested vs ``enemy_race``."""
    allowed = _STRATEGY_ENEMY_RACES.get(str(strategy))
    if allowed is None:
        return True
    return str(enemy_race) in allowed


def expand_matrix(
    *,
    maps: Sequence[Path],
    races: Sequence[str],
    strategies: Sequence[str],
    difficulty: str,
    repeats: int,
    ai_builds: Optional[Sequence[str]] = None,
) -> List[MatrixJob]:
    """1 game (default) × compatible race × AI build × map × strategy."""
    builds = list(ai_builds) if ai_builds is not None else list(DEFAULT_AI_BUILDS)
    builds = [b for b in builds if str(b).lower() not in _SKIP_AI_BUILDS]
    if not builds:
        raise ValueError("expand_matrix: no AI builds after excluding RandomBuild")
    jobs: List[MatrixJob] = []
    for strategy in strategies:
        if str(strategy).lower() in _SKIP_STRATEGY_NAMES:
            continue
        for map_path in maps:
            for race in races:
                if str(race).lower() == "random":
                    continue
                if not strategy_allows_enemy_race(strategy, race):
                    continue
                for ai_build in builds:
                    for rep in range(1, int(repeats) + 1):
                        map_name = map_path.stem
                        job_id = make_job_id(
                            strategy,
                            difficulty,
                            race,
                            ai_build,
                            map_name,
                            rep,
                        )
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
                                ai_build=ai_build,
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

    Defeat replays keep the job id stem so Teacher strategy **and** enemy
    AI build are in the filename:
    ``{strategy}__{difficulty}__{race}__{ai_build}__{map}__r{rep}.SC2Replay``.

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
    # Strategy is the first job_id segment — required for multi-strategy suites.
    final_replay = replay_dir / f"{job_id}.SC2Replay"

    ai_build = str(payload.get("ai_build") or DEFAULT_AI_BUILDS[0])
    row: Dict[str, Any] = {
        "job_id": job_id,
        "strategy": payload["strategy"],
        "difficulty": payload["difficulty"],
        "enemy_race": payload["enemy_race"],
        "ai_build": ai_build,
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
            ai_build=ai_build,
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
    by_strategy: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        by_race.setdefault(str(r.get("enemy_race")), []).append(r)
        by_map.setdefault(str(r.get("map")), []).append(r)
        by_strategy.setdefault(str(r.get("strategy")), []).append(r)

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
    lines.extend(["", "## By strategy", ""])
    for sname, group in sorted(by_strategy.items()):
        w = sum(1 for r in group if r.get("won"))
        lines.append(f"- {sname}: {w}/{len(group)} wins")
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
    p.add_argument(
        "--strategies",
        default="default",
        help=(
            "default | all | comma-separated YAML names. "
            "Default is ``ling_rush`` only (sole opening; midgame "
            "bane/roach YAMLs are in-game transitions). "
            "``all`` forces every non-random YAML as a start (race-gated). "
            "``random`` is always skipped."
        ),
    )
    p.add_argument(
        "--strategy",
        default=None,
        help="Single strategy (alias for --strategies NAME). Overrides --strategies.",
    )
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
        help="Comma-separated enemy races (default: Terran,Zerg,Protoss; Random excluded)",
    )
    p.add_argument(
        "--ai-builds",
        default="all",
        help=(
            "all | comma Blizzard AI builds "
            f"(default: all of {','.join(NAMED_AI_BUILDS)}; "
            "RandomBuild always excluded)"
        ),
    )
    p.add_argument(
        "--maps",
        default="season",
        help=(
            "season | default | all | comma-separated map stems/paths "
            "(default: current AI Arena season pool; "
            "``all`` = every local ladder top-level file)"
        ),
    )
    p.add_argument(
        "--repeats",
        type=int,
        default=DEFAULT_REPEATS,
        help="Games per strategy×race×map (default: 1)",
    )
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
    maps_spec = "" if args.maps is None else str(args.maps).strip()
    try:
        if maps_spec.lower() in ("", "default", "season"):
            maps, missing_season = resolve_season_maps()
            if missing_season:
                print(
                    "Warning: season maps not found locally "
                    f"(skipped): {', '.join(missing_season)}",
                    file=sys.stderr,
                )
        else:
            maps = resolve_maps(args.maps)
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    if not maps:
        print(f"No maps found under {LADDER_DIR}", file=sys.stderr)
        return 1

    try:
        races = resolve_races(str(args.races))
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    try:
        ai_builds = resolve_ai_builds(str(args.ai_builds))
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    strat_spec = (
        str(args.strategy) if args.strategy else str(args.strategies)
    )
    try:
        strategies = resolve_strategies(strat_spec)
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    jobs = expand_matrix(
        maps=maps,
        races=races,
        strategies=strategies,
        difficulty=args.difficulty,
        repeats=int(args.repeats),
        ai_builds=ai_builds,
    )
    if args.dry_run:
        print(
            f"strategies={strategies} maps={len(maps)} races={races} "
            f"ai_builds={ai_builds} repeats={args.repeats} → {len(jobs)} jobs"
        )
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
