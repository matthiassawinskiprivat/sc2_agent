"""Economy flags in teacher replay analysis (no SC2 process)."""

from tools.analyze_teacher_replay import (
    Sample,
    diagnose_game,
    idle_workers_seconds,
    peak_surplus_workers,
)


def _s(
    t: float,
    *,
    workers: int = 12,
    bases: int = 1,
    idle: int = 0,
    army: int = 0,
    enemy: int = 0,
    contact: bool = False,
) -> Sample:
    return Sample(
        t=t,
        loop=int(t * 22),
        own_army_n=army,
        enemy_combat_n=enemy,
        own_workers=workers,
        own_bases=bases,
        idle_workers=idle,
        own_comp={},
        enemy_comp={},
        own_hp=0.0,
        enemy_hp=0.0,
        contact=contact,
        local_own=0,
        local_enemy=0,
        near_structure_own=0,
        own_cx=None,
        own_cy=None,
        enemy_cx=None,
        enemy_cy=None,
        dist_to_enemy_main=None,
    )


def test_idle_workers_seconds():
    samples = [
        _s(0.0, idle=0),
        _s(10.0, idle=8),
        _s(40.0, idle=8),
        _s(50.0, idle=0),
    ]
    # Intervals credited from the idle sample: 10→40 and 40→50.
    assert idle_workers_seconds(samples) == 40.0


def test_surplus_and_expand_stall_flags():
    samples = [
        _s(0.0, workers=12, bases=1, idle=0),
        _s(400.0, workers=55, bases=2, idle=20),
        _s(420.0, workers=55, bases=2, idle=20),
        _s(480.0, workers=55, bases=2, idle=20),
    ]
    assert peak_surplus_workers(samples) >= 6
    flags = diagnose_game(samples, [])
    assert "surplus_workers" in flags
    assert "expand_stall" in flags
    assert "idle_workers" in flags
