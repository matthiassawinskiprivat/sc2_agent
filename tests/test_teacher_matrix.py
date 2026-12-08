"""Unit tests for teacher matrix expansion / resume / loss budget (no SC2)."""

from __future__ import annotations

from pathlib import Path

import pytest

from tools.run_teacher_matrix import (
    AI_ARENA_SEASON_MAPS,
    clear_previous_run,
    count_losses,
    discover_strategies,
    done_job_ids,
    expand_matrix,
    make_job_id,
    normalize_result,
    resolve_ai_builds,
    resolve_maps,
    resolve_races,
    resolve_season_maps,
    resolve_strategies,
    strategy_allows_enemy_race,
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
        strategies=["ling_rush"],
        difficulty="Hard",
        repeats=1,
        ai_builds=["Timing"],
    )
    assert len(jobs) == 2 * 3 * 1
    assert jobs[0].ai_build == "Timing"
    assert jobs[0].job_id == make_job_id(
        "ling_rush", "Hard", "Terran", "Timing", "AbyssalReefAIE", 1
    )
    # Default ai_builds = all named personalities.
    jobs_all = expand_matrix(
        maps=maps,
        races=["Terran"],
        strategies=["ling_rush"],
        difficulty="Hard",
        repeats=1,
    )
    assert {j.ai_build for j in jobs_all} == {
        "Rush",
        "Timing",
        "Power",
        "Macro",
        "Air",
    }
    assert len(jobs_all) == 2 * 5


def test_expand_matrix_multi_strategy_skips_random(tmp_path: Path):
    maps = [tmp_path / "AbyssalReefAIE.SC2Map"]
    maps[0].write_bytes(b"x")
    jobs = expand_matrix(
        maps=maps,
        races=["Terran", "Random", "Zerg"],
        strategies=["ling_rush", "random", "bane_transition"],
        difficulty="Hard",
        repeats=1,
        ai_builds=["Timing", "RandomBuild"],
    )
    # Random race/strategy/RandomBuild dropped; bane_transition only vs Terran.
    # → ling_rush×{T,Z} + bane×{T} = 3 jobs (Timing only).
    assert len(jobs) == 3
    assert {j.strategy for j in jobs} == {"ling_rush", "bane_transition"}
    assert {j.enemy_race for j in jobs} == {"Terran", "Zerg"}
    assert {j.ai_build for j in jobs} == {"Timing"}
    bane_jobs = [j for j in jobs if j.strategy == "bane_transition"]
    assert len(bane_jobs) == 1 and bane_jobs[0].enemy_race == "Terran"
    # Loss replay stem always starts with strategy and includes AI build.
    assert all(j.job_id.startswith(j.strategy + "__") for j in jobs)
    assert all("__Timing__" in j.job_id for j in jobs)


def test_strategy_enemy_race_gates():
    assert strategy_allows_enemy_race("bane_transition", "Terran")
    assert not strategy_allows_enemy_race("bane_transition", "Zerg")
    assert not strategy_allows_enemy_race("bane_transition", "Protoss")
    assert strategy_allows_enemy_race("roach_transition", "Zerg")
    assert strategy_allows_enemy_race("roach_transition", "Protoss")
    assert not strategy_allows_enemy_race("roach_transition", "Terran")
    assert strategy_allows_enemy_race("roach_contain", "Protoss")
    assert not strategy_allows_enemy_race("roach_contain", "Zerg")
    assert strategy_allows_enemy_race("ling_rush", "Terran")
    assert strategy_allows_enemy_race("ling_rush", "Zerg")


def test_expand_matrix_bane_only_terran_roach_pz(tmp_path: Path):
    maps = [tmp_path / "AbyssalReefAIE.SC2Map"]
    maps[0].write_bytes(b"x")
    jobs = expand_matrix(
        maps=maps,
        races=["Terran", "Zerg", "Protoss"],
        strategies=["bane_transition", "roach_transition"],
        difficulty="Hard",
        repeats=1,
        ai_builds=["Timing"],
    )
    by_strat = {}
    for j in jobs:
        by_strat.setdefault(j.strategy, set()).add(j.enemy_race)
    assert by_strat["bane_transition"] == {"Terran"}
    assert by_strat["roach_transition"] == {"Zerg", "Protoss"}
    assert len(jobs) == 3


def test_resolve_strategies_default_is_ling_rush_only():
    """Sole top-level opening — midgame YAMLs are transitions, not defaults."""
    assert resolve_strategies(None) == ["ling_rush"]
    assert resolve_strategies("") == ["ling_rush"]
    assert resolve_strategies("default") == ["ling_rush"]


def test_resolve_strategies_all_excludes_random():
    names = discover_strategies()
    assert names
    assert all(n.lower() != "random" for n in names)
    assert "ling_rush" in names
    assert resolve_strategies("all") == names
    assert resolve_strategies("ling_rush,bane_transition") == [
        "ling_rush",
        "bane_transition",
    ]
    with pytest.raises(FileNotFoundError):
        resolve_strategies("not_a_real_strategy")
    with pytest.raises(FileNotFoundError):
        resolve_strategies("random")


def test_resolve_races_drops_random():
    assert resolve_races("Terran,Random,Zerg") == ["Terran", "Zerg"]
    with pytest.raises(ValueError):
        resolve_races("Random")


def test_resolve_ai_builds_excludes_randombuild():
    named = ["Rush", "Timing", "Power", "Macro", "Air"]
    assert resolve_ai_builds(None) == named
    assert resolve_ai_builds("default") == named
    assert resolve_ai_builds("all") == named
    assert resolve_ai_builds("Timing") == ["Timing"]
    assert resolve_ai_builds("Timing,RandomBuild,Rush") == ["Timing", "Rush"]
    with pytest.raises(ValueError):
        resolve_ai_builds("RandomBuild")
    with pytest.raises(ValueError):
        resolve_ai_builds("ForgeFE")


def test_resolve_maps_all_and_subset(tmp_path: Path):
    for name in ("A.SC2Map", "B.SC2Map"):
        (tmp_path / name).write_bytes(b"x")
    (tmp_path / "subdir").mkdir()
    (tmp_path / "subdir" / "C.SC2Map").write_bytes(b"x")

    all_maps = resolve_maps("all", ladder_dir=tmp_path)
    assert {p.stem for p in all_maps} == {"A", "B"}

    subset = resolve_maps("B,A", ladder_dir=tmp_path)
    assert [p.stem for p in subset] == ["B", "A"]


def test_resolve_maps_default_is_ai_arena_season(tmp_path: Path):
    """Default / season → AI Arena pool only; aliases fill Magannatha/Ultralove."""
    # Season canonicals + aliases + filler ladder junk that must NOT be selected.
    for name in (
        "MagannathaAIE.SC2Map",  # alias for MagannathaAIE_v2
        "UltraloveAIE.SC2Map",  # alias for UltraloveAIE_v2
        "LeyLinesAIE_v3.SC2Map",
        "TorchesAIE_v4.SC2Map",
        "PersephoneAIE_v4.SC2Map",
        "IncorporealAIE_v4.SC2Map",
        "PylonAIE_v4.SC2Map",
        "AbyssalReefAIE.SC2Map",
        "AcropolisAIE.SC2Map",
    ):
        (tmp_path / name).write_bytes(b"x")

    for spec in (None, "", "default", "season"):
        found = resolve_maps(spec, ladder_dir=tmp_path)
        stems = {p.stem for p in found}
        assert stems == {
            "MagannathaAIE",
            "UltraloveAIE",
            "LeyLinesAIE_v3",
            "TorchesAIE_v4",
            "PersephoneAIE_v4",
            "IncorporealAIE_v4",
            "PylonAIE_v4",
        }, spec
        assert "AbyssalReefAIE" not in stems
        assert len(found) == len(AI_ARENA_SEASON_MAPS)

    season_paths, missing = resolve_season_maps(ladder_dir=tmp_path)
    assert missing == []
    assert len(season_paths) == 7

    # Opt-in full ladder still works.
    assert len(resolve_maps("all", ladder_dir=tmp_path)) == 9


def test_resolve_season_maps_partial_when_some_missing(tmp_path: Path):
    (tmp_path / "TorchesAIE_v4.SC2Map").write_bytes(b"x")
    (tmp_path / "PylonAIE_v4.SC2Map").write_bytes(b"x")
    found, missing = resolve_season_maps(ladder_dir=tmp_path)
    assert {p.stem for p in found} == {"TorchesAIE_v4", "PylonAIE_v4"}
    assert "MagannathaAIE_v2" in missing
    assert len(missing) == len(AI_ARENA_SEASON_MAPS) - 2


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
            "job_id": "ling_rush__Hard__Terran__Timing__AbyssalReefAIE__r01",
            "strategy": "ling_rush",
            "enemy_race": "Terran",
            "ai_build": "Timing",
            "map": "AbyssalReefAIE",
            "won": False,
            "result": "Defeat",
            "replay_path": (
                "replays/teacher_matrix/"
                "ling_rush__Hard__Terran__Timing__AbyssalReefAIE__r01.SC2Replay"
            ),
        }
    ]
    out = tmp_path / "summary.md"
    write_summary(rows, out, aborted="loss budget exceeded (11 > 10)", max_losses=10)
    text = out.read_text(encoding="utf-8")
    assert "aborted" in text.lower()
    assert "Terran" in text
    assert "ling_rush" in text
    assert "By strategy" in text
    assert "ling_rush__Hard__Terran__Timing__AbyssalReefAIE__r01.SC2Replay" in text
