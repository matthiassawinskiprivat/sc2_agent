"""Economy flags in teacher replay analysis (no SC2 process)."""

from __future__ import annotations

from tools.analyze_teacher_replay import (
    Sample,
    depleted_no_expand_seconds,
    diagnose_game,
    floating_bank_peak_trip,
    floating_bank_seconds,
    idle_workers_seconds,
    peak_surplus_workers,
    premature_expand_mining_seconds,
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
    ready_bases: int | None = None,
    building_bases: int = 0,
    workers_at_building_hatch: int = 0,
    workers_on_minerals: int = 0,
    minerals: int = 0,
    vespene: int = 0,
    min_local_minerals: float | None = None,
) -> Sample:
    ready = int(bases if ready_bases is None else ready_bases)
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
        minerals=minerals,
        vespene=vespene,
        workers_on_minerals=workers_on_minerals,
        ready_bases=ready,
        building_bases=building_bases,
        workers_at_building_hatch=workers_at_building_hatch,
        min_local_minerals=min_local_minerals,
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


def test_premature_expand_mining_flag():
    """E2: drones at unfinished Hatch while ready main under-mines."""
    samples = [
        _s(
            0.0,
            workers=14,
            bases=2,
            ready_bases=1,
            building_bases=1,
            workers_at_building_hatch=0,
            workers_on_minerals=12,
        ),
        _s(
            10.0,
            workers=14,
            bases=2,
            ready_bases=1,
            building_bases=1,
            workers_at_building_hatch=4,
            workers_on_minerals=10,
        ),
        _s(
            30.0,
            workers=14,
            bases=2,
            ready_bases=1,
            building_bases=1,
            workers_at_building_hatch=4,
            workers_on_minerals=10,
        ),
        _s(
            40.0,
            workers=16,
            bases=2,
            ready_bases=2,
            building_bases=0,
            workers_at_building_hatch=0,
            workers_on_minerals=16,
        ),
    ]
    # Credited on 10→30 and 30→40 while waste condition holds.
    assert premature_expand_mining_seconds(samples) == 30.0
    flags = diagnose_game(samples, [])
    assert "premature_expand_mining" in flags


def test_premature_expand_mining_ignores_saturated_ready_line():
    samples = [
        _s(
            0.0,
            workers=20,
            bases=2,
            ready_bases=1,
            building_bases=1,
            workers_at_building_hatch=4,
            workers_on_minerals=16,  # ready main full — LD/expo wait OK
        ),
        _s(
            20.0,
            workers=20,
            bases=2,
            ready_bases=1,
            building_bases=1,
            workers_at_building_hatch=4,
            workers_on_minerals=16,
        ),
    ]
    assert premature_expand_mining_seconds(samples) == 0.0
    assert "premature_expand_mining" not in diagnose_game(samples, [])


def test_floating_bank_flag_sustained_dual_bank():
    """Skew flags miss both-high banks — floating_bank must catch spend fails."""
    samples = [
        _s(0.0, workers=23, bases=2, minerals=400, vespene=100),
        _s(600.0, workers=23, bases=2, minerals=2700, vespene=1600),
        _s(650.0, workers=23, bases=2, minerals=2800, vespene=1700),
    ]
    assert floating_bank_seconds(samples) == 50.0
    assert "floating_bank" in diagnose_game(samples, [])


def test_floating_bank_peak_red_flag():
    samples = [
        _s(0.0, minerals=100, vespene=50),
        _s(10.0, minerals=6200, vespene=3700),
    ]
    assert floating_bank_peak_trip(samples) is True
    assert "floating_bank" in diagnose_game(samples, [])


def test_depleted_no_expand_flag():
    """E4: dying local field on 2-base with Hatch bank must flag."""
    samples = [
        _s(0.0, bases=2, minerals=400, min_local_minerals=80.0),
        _s(30.0, bases=2, minerals=500, min_local_minerals=60.0),
        _s(60.0, bases=2, minerals=600, min_local_minerals=40.0),
    ]
    assert depleted_no_expand_seconds(samples) == 60.0
    assert "depleted_no_expand" in diagnose_game(samples, [])


def test_depleted_no_expand_clears_after_third():
    samples = [
        _s(0.0, bases=3, minerals=400, min_local_minerals=50.0),
        _s(20.0, bases=3, minerals=100, min_local_minerals=50.0),
        _s(40.0, bases=3, minerals=200, min_local_minerals=40.0),
    ]
    assert depleted_no_expand_seconds(samples) == 0.0
    assert "depleted_no_expand" not in diagnose_game(samples, [])
