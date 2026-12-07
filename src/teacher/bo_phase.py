"""
Hard build-order phases for pipeline strategies.

YAML goals and planner intents are advisory. This module is the single
authority that forbids illegal gas / warren / lair actions. Live regressions
(gas→warren→lair on 1-base after switch) happen when speculative expand
orders or YAML gaps bypass the planner — phase checks close those holes.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Optional, Tuple

from src.teacher.world_state import WorldState


class RoachTransitionPhase(str, Enum):
    """Strict order: expand → saturate → warren → 20 roaches → lair/tech."""

    PRE_EXPAND = "pre_expand"
    SATURATE = "saturate"
    WARREN = "warren"
    ROACH_BALL = "roach_ball"
    LAIR = "lair"
    ARMY_TECH = "army_tech"


def game_townhalls_started(world: WorldState) -> int:
    """
    Ready townhalls + Hatcheries morphing in-game.

    Does **not** count a speculative teacher expand order (drone still walking).
    That latch used to set townhalls_started≥2 → YAML warren + gas on 1-base.
    """
    return int(world.townhall_count or 0) + int(world.game_pending("HATCHERY") or 0)


def townhalls_committed(world: WorldState) -> int:
    """Game-started townhalls + in-flight expand order (walk-to-build)."""
    return game_townhalls_started(world) + int(world.issued("HATCHERY") or 0)


def early_bo_mineral_bases(world: WorldState) -> int:
    """
    Bases that count toward mineral saturate until the warren exists.

    Always cap at 2: a premature 3rd Hatch must not raise the target to 48
    drones and strand the BO in SATURATE with gas=0.
    """
    th = max(1, int(game_townhalls_started(world)))
    if int(world.total("ROACHWARREN") or 0) < 1:
        return min(th, 2)
    return th


def roach_transition_phase(world: WorldState) -> RoachTransitionPhase:
    """Derive the only legal BO phase from world (roach_transition / contain)."""
    th = game_townhalls_started(world)
    if th < 2:
        return RoachTransitionPhase.PRE_EXPAND

    # Warren started → never fall back to SATURATE when the build-drone is
    # spent (31 drones). That used to zero gas right as Roaches should start.
    if int(world.total("ROACHWARREN") or 0) >= 1:
        if int(world.ready("ROACH") or 0) < 20:
            return RoachTransitionPhase.ROACH_BALL
        if int(world.total("LAIR") or 0) < 1:
            return RoachTransitionPhase.LAIR
        return RoachTransitionPhase.ARMY_TECH

    drones = int(world.ready("DRONE") or 0)
    # Rush eco stop (EXPAND_SATURATE_DRONES) — not full 16/base. Do not wait on
    # gas drones before warren.
    from src.teacher.milestones import EXPAND_SATURATE_DRONES

    if drones < int(EXPAND_SATURATE_DRONES):
        return RoachTransitionPhase.SATURATE

    return RoachTransitionPhase.WARREN


def saturate_gas_workers(world: WorldState) -> int:
    """
    Gas drones after the rush eco stop (or warren already started).

    Default: at most 3 on the opening extractor. When mineral-bank dual gas
    (minerals > 500 after warren) is unlocked, fill up to 3 per ready
    extractor. Until ``EXPAND_SATURATE_DRONES`` exist, gas stays 0 so the BO
    fills minerals first — **except** once a Roach Warren is started, keep
    gas filled even if the morphing drone briefly dips below that stop.
    """
    from src.teacher.economy_planner import bank_skew_allows_dual_gas
    from src.teacher.milestones import EXPAND_SATURATE_DRONES

    drones = int(world.ready("DRONE") or 0)
    warren_started = int(world.total("ROACHWARREN") or 0) >= 1
    if not warren_started:
        if drones < int(EXPAND_SATURATE_DRONES):
            return 0
    ready_ext = int(world.ready("EXTRACTOR") or 0)
    max_ext = 2 if bank_skew_allows_dual_gas(world) else 1
    slots = 3 * min(max_ext, ready_ext)
    return min(slots, max(0, drones))


def enforce_roach_transition(
    world: WorldState,
    *,
    gas_workers: int,
    macro: Any = None,
) -> Tuple[int, Any]:
    """
    Clamp gas + macro to the legal phase.

    Returns ``(gas_workers, macro)``. Macro commands that violate the phase
    are replaced with EXPAND (pre-natural) or cleared (pre-warren / pre-ball).
    """
    from sc2.ids.unit_typeid import UnitTypeId

    from src.agent.commands import Command, CommandType
    from src.teacher.economy_planner import command_for_milestone
    from src.teacher.milestones import Milestone

    phase = roach_transition_phase(world)
    gas = int(gas_workers)
    new_macro = macro

    def _is_build(cmd: Any, *types: UnitTypeId) -> bool:
        if cmd is None:
            return False
        if getattr(cmd, "command_type", None) != CommandType.BUILD:
            return False
        return getattr(cmd, "unit_type_id", None) in types

    def _is_expand(cmd: Any) -> bool:
        if cmd is None:
            return False
        if getattr(cmd, "command_type", None) == CommandType.EXPAND:
            return True
        return _is_build(cmd, UnitTypeId.HATCHERY)

    def _expand_cmd() -> Command:
        return command_for_milestone(
            Milestone(
                "expand_natural",
                "EXPAND",
                unit="HATCHERY",
                count=2,
                cost_minerals=300,
            ),
            world,
        ) or Command(
            command_type=CommandType.EXPAND,
            unit_type_id=UnitTypeId.HATCHERY,
        )

    banned_tech = (UnitTypeId.ROACHWARREN, UnitTypeId.LAIR)

    def _strip_third_expand() -> None:
        """No hatch beyond 2 until ARMY_TECH (contain 3rd is after lair/upgrades)."""
        nonlocal new_macro
        if phase == RoachTransitionPhase.ARMY_TECH:
            return
        if townhalls_committed(world) >= 2 and _is_expand(new_macro):
            new_macro = None

    if phase == RoachTransitionPhase.PRE_EXPAND:
        gas = 0
        if _is_build(new_macro, *banned_tech) or _is_build(
            new_macro, UnitTypeId.EXTRACTOR
        ):
            # Never second-guess expand for an illegal tech/gas build.
            if _is_build(new_macro, UnitTypeId.EXTRACTOR):
                # Keep single opening extractor if missing; block only extras.
                if int(world.total("EXTRACTOR") or 0) >= 1:
                    new_macro = _expand_cmd()
            else:
                new_macro = _expand_cmd()
        elif new_macro is None:
            new_macro = _expand_cmd()

    elif phase == RoachTransitionPhase.SATURATE:
        # Minerals only on both bases — never bank gas mid-saturate (warren is 0 gas).
        gas = 0
        if _is_build(new_macro, *banned_tech):
            new_macro = None
        _strip_third_expand()
        # Prefer drones via planner; do not force expand here.

    elif phase == RoachTransitionPhase.WARREN:
        # Mineral lines full → warren is minerals-only (150/0 on AI Arena);
        # fill opening gas anyway for the imminent Roach ball (25 each).
        # Force the quota (do not inherit a surplus pull-off of 0).
        gas = int(saturate_gas_workers(world))
        if _is_build(new_macro, UnitTypeId.LAIR):
            new_macro = None
        _strip_third_expand()

    elif phase == RoachTransitionPhase.ROACH_BALL:
        # Train the 20-Roach ball — keep gas filled; no Lair yet.
        from src.teacher.economy_planner import bank_skew_allows_dual_gas

        gas = int(saturate_gas_workers(world))
        if _is_build(new_macro, UnitTypeId.LAIR):
            new_macro = None
        if _is_build(new_macro, UnitTypeId.EXTRACTOR):
            max_ext = 2 if bank_skew_allows_dual_gas(world) else 1
            if int(world.total("EXTRACTOR") or 0) >= max_ext:
                new_macro = None
        _strip_third_expand()

    elif phase in (
        RoachTransitionPhase.LAIR,
        RoachTransitionPhase.ARMY_TECH,
    ):
        # Keep gas filled for continuous Roach + upgrade spends.
        # Planner optimal_gas zeros workers once a research/compose cost is
        # already banked — that pulled drones off gas with minerals > 1k.
        gas = int(saturate_gas_workers(world))
        if phase == RoachTransitionPhase.LAIR:
            _strip_third_expand()
        # ARMY_TECH: extractor / 3rd Hatch caps stay with planner + kernel.

    return gas, new_macro


def live_game_townhalls_started(bot: Any) -> int:
    """Executor-side count: ready townhalls + incomplete hatcheries in game."""
    n = 0
    townhalls = getattr(bot, "townhalls", None)
    if townhalls is not None:
        for th in list(townhalls):
            n += 1
        return n
    structures = getattr(bot, "structures", None)
    if structures is None:
        return 0
    for s in list(structures):
        name = str(getattr(getattr(s, "type_id", None), "name", "") or "")
        if name in ("HATCHERY", "LAIR", "HIVE"):
            n += 1
    return n


def executor_blocks_tech_pre_expand(bot: Any) -> bool:
    """True → executor must refuse warren/lair and force gas=0."""
    from src.teacher.milestones import uses_expand_saturate_warren

    strategy = str(getattr(bot, "_teacher_strategy", "") or "")
    if not uses_expand_saturate_warren(strategy):
        # Still honor explicit pre-natural flag from the bot.
        return getattr(bot, "_teacher_pre_natural", False) is True
    return live_game_townhalls_started(bot) < 2


def executor_blocks_warren_pre_saturate(bot: Any) -> bool:
    """True → warren/lair illegal until EXPAND_SATURATE_DRONES on 2 bases."""
    from src.teacher.milestones import (
        EXPAND_SATURATE_DRONES,
        uses_expand_saturate_warren,
    )

    strategy = str(getattr(bot, "_teacher_strategy", "") or "")
    if not uses_expand_saturate_warren(strategy):
        return False
    th = live_game_townhalls_started(bot)
    if th < 2:
        return True
    drones = 0
    workers = getattr(bot, "workers", None)
    if workers is not None:
        drones = len(list(workers))
    return drones < int(EXPAND_SATURATE_DRONES)


def executor_blocks_third_pre_army_tech(bot: Any) -> bool:
    """True → refuse Hatchery beyond 2 until lair/tech phase (contain 3rd)."""
    from src.teacher.milestones import uses_expand_saturate_warren

    strategy = str(getattr(bot, "_teacher_strategy", "") or "")
    if not uses_expand_saturate_warren(strategy):
        return False
    th = live_game_townhalls_started(bot)
    if th < 2:
        return False  # Natural expand still allowed.
    # Mirror roach_transition_phase without a WorldState: block until Lair started
    # and 20 Roaches ready (ARMY_TECH).
    structures = getattr(bot, "structures", None) or []
    units = getattr(bot, "units", None) or []
    from sc2.ids.unit_typeid import UnitTypeId

    warren = sum(
        1
        for s in list(structures)
        if getattr(s, "type_id", None) == UnitTypeId.ROACHWARREN
    )
    lair = sum(
        1
        for s in list(structures)
        if getattr(s, "type_id", None) in (UnitTypeId.LAIR, UnitTypeId.HIVE)
    )
    roaches = sum(
        1
        for u in list(units)
        if getattr(u, "type_id", None) == UnitTypeId.ROACH
        and bool(getattr(u, "is_ready", True))
    )
    if warren < 1 or roaches < 20 or lair < 1:
        return True
    return False


def executor_blocks_lair_pre_roach_ball(bot: Any) -> bool:
    """True → Lair illegal until 20 ready Roaches."""
    from src.teacher.milestones import uses_expand_saturate_warren

    strategy = str(getattr(bot, "_teacher_strategy", "") or "")
    if not uses_expand_saturate_warren(strategy):
        return False
    units = getattr(bot, "units", None)
    if units is None:
        return True
    from sc2.ids.unit_typeid import UnitTypeId

    roaches = sum(
        1
        for u in list(units)
        if getattr(u, "type_id", None) == UnitTypeId.ROACH
        and bool(getattr(u, "is_ready", True))
    )
    return roaches < 20
