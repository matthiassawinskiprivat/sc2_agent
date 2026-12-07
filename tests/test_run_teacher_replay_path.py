"""CLI helpers for fast teacher runs with replay paths."""

from pathlib import Path

import pytest
from sc2.data import AIBuild

from run_teacher import (
    DEFAULT_REPLAY_DIR,
    default_replay_path,
    resolve_ai_build,
)


def test_default_replay_path_under_teacher_dir():
    p = default_replay_path(
        strategy="ling_rush",
        enemy_race="Terran",
        map_path=Path("train/maps/ladder/AbyssalReefAIE.SC2Map"),
        difficulty="Hard",
        ai_build="Timing",
    )
    assert p.parent == DEFAULT_REPLAY_DIR
    assert p.suffix == ".SC2Replay"
    assert "ling_rush__Hard__Terran__Timing__AbyssalReefAIE__" in p.name


def test_resolve_ai_build_accepts_known_names():
    assert resolve_ai_build("Timing") is AIBuild.Timing
    assert resolve_ai_build("rush") is AIBuild.Rush
    assert resolve_ai_build("RandomBuild") is AIBuild.RandomBuild


def test_resolve_ai_build_rejects_unknown():
    with pytest.raises(ValueError, match="Unknown ai_build"):
        resolve_ai_build("ForgeFE")
