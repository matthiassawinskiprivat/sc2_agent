"""Unit tests for teacher matrix expansion / resume / loss budget (no SC2)."""

from __future__ import annotations

from pathlib import Path

from tools.run_teacher_matrix import (
    clear_previous_run,
    count_losses,
    done_job_ids,
    expand_matrix,
    make_job_id,
    normalize_result,
    resolve_maps,
    write_summary,
)


def test_expand_matrix_counts(tmp_path: Path):
    maps = [
        tmp_path / "AbyssalReefAIE.SC2Map",
        tmp_path / "TorchesAIE_v4.SC2Map",
    ]
    for p in maps:
        p.write_bytes(b"x")
    jobs = expand_matrix(
        maps=maps,
        races=["Terran", "Zerg", "Protoss"],
        strategy="ling_rush",
        difficulty="Hard",
        repeats=3,
    )
    assert len(jobs) == 2 * 3 * 3
    assert jobs[0].job_id == make_job_id(
        "ling_rush", "Hard", "Terran", "AbyssalReefAIE", 1
    )


def test_resolve_maps_all_and_subset(tmp_path: Path):
    for name in ("A.SC2Map", "B.SC2Map"):
        (tmp_path / name).write_bytes(b"x")
    (tmp_path / "subdir").mkdir()
    (tmp_path / "subdir" / "C.SC2Map").write_bytes(b"x")

    all_maps = resolve_maps("all", ladder_dir=tmp_path)
    assert {p.stem for p in all_maps} == {"A", "B"}

    subset = resolve_maps("B,A", ladder_dir=tmp_path)
    assert [p.stem for p in subset] == ["B", "A"]


def test_normalize_and_loss_counting():
    class _R:
        name = "Victory"

    label, won = normalize_result(_R())
    assert label == "Victory" and won is True
    rows = [
        {"job_id": "a", "result": "Victory"},
        {"job_id": "b", "result": "Defeat"},
        {"job_id": "c", "result": "Error"},
        {"job_id": "d", "result": "Unknown"},
    ]
    assert count_losses(rows) == 3
    assert done_job_ids(rows) == {"a", "b", "c", "d"}


def test_clear_previous_run_only_with_explicit_wipe(tmp_path: Path):
    out = tmp_path / "out"
    replays = tmp_path / "replays"
    out.mkdir()
    replays.mkdir()
    (out / "results.jsonl").write_text("{}\n", encoding="utf-8")
    (out / "summary.md").write_text("# x\n", encoding="utf-8")
    keep_me_elsewhere = tmp_path / "other.SC2Replay"
    keep_me_elsewhere.write_bytes(b"x")
    (replays / "loss_a.SC2Replay").write_bytes(b"a")
    (replays / "loss_b.SC2Replay").write_bytes(b"b")
    (replays / "notes.txt").write_text("keep", encoding="utf-8")

    cleared = clear_previous_run(out, replays)
    assert cleared == {"results": 1, "summary": 1, "replays": 2}
    assert not (out / "results.jsonl").exists()
    assert not (replays / "loss_a.SC2Replay").exists()
    assert (replays / "notes.txt").exists()
    assert keep_me_elsewhere.exists()


def test_write_summary_mentions_abort(tmp_path: Path):
    rows = [
        {
            "job_id": "x",
            "enemy_race": "Terran",
            "map": "AbyssalReefAIE",
            "won": False,
            "result": "Defeat",
            "replay_path": "replays/teacher_matrix/x.SC2Replay",
        }
    ]
    out = tmp_path / "summary.md"
    write_summary(rows, out, aborted="loss budget exceeded (11 > 10)", max_losses=10)
    text = out.read_text(encoding="utf-8")
    assert "aborted" in text.lower()
    assert "Terran" in text
    assert "replays/teacher_matrix/x.SC2Replay" in text
