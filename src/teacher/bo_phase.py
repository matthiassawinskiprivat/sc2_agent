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


class BaneTransitionPhase(str, Enum):
    """
    Baneling rush BO: gas trio + nest → natural → Lair/Hooks in parallel with
    drone cap + Lings → second gas after Hooks → mass Ling/Bane waves.
    """

    PRE_NEST = "pre_nest"
    EXPAND = "expand"
    LAIR = "lair"
    HOOKS = "hooks"
    ARMY = "army"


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


def bane_transition_phase(world: WorldState) -> BaneTransitionPhase:
    """
    Derive the legal ``bane_transition`` BO phase from world.

    Expand the natural **before** the Baneling Nest (matrix Magannatha:
    nest-first floated the Hatch bank on 1-base after the Terran switch).
    Nest / Lair follow once 2-base is started.
    """
    th = game_townhalls_started(world)
    if th < 2:
        return BaneTransitionPhase.EXPAND
    nest = int(world.total("BANELINGNEST") or 0)
    if nest < 1:
        return BaneTransitionPhase.PRE_NEST
    # Lair as soon as nest + natural are in — do not wait for a drone cap or
    # a Ling count (Hooks is the timing; larva keep making Lings in parallel).
    if int(world.total("LAIR") or 0) < 1:
        return BaneTransitionPhase.LAIR
    if not world.has_upgrade("CENTRIFICALHOOKS"):
        return BaneTransitionPhase.HOOKS
    return BaneTransitionPhase.ARMY


def bane_gas_workers(world: WorldState) -> int:
    """
    Gas quota for ``bane_transition``.

    PRE_NEST / EXPAND: keep the opening trio (nest 50 gas, then Lair bank) —
    never zero gas to chase a drone count. LAIR / HOOKS / ARMY: fill every
    ready extractor seat (second geyser unlocks after Hooks).
    """
    phase = bane_transition_phase(world)
    ready_ext = int(world.ready("EXTRACTOR") or 0)
    slots = 3 * max(0, ready_ext)
    drones = int(world.ready("DRONE") or 0)
    if phase in (BaneTransitionPhase.PRE_NEST, BaneTransitionPhase.EXPAND):
        return min(3, slots, max(0, drones))
    return min(slots, max(0, drones))


def enforce_bane_transition(
    world: WorldState,
    *,
    gas_workers: int,
    macro: Any = None,
) -> Tuple[int, Any]:
    """Clamp gas + macro for ``bane_transition`` phases."""
    from sc2.ids.unit_typeid import UnitTypeId

    from src.agent.commands import Command, CommandType

    phase = bane_transition_phase(world)
    gas = int(bane_gas_workers(world))  # phase owns quota

    if macro is None:
        return gas, None
    ut = getattr(macro, "unit_type_id", None)
    ct = getattr(macro, "command_type", None)

    # 1-base: natural first — block nest / Lair until the Hatch is started.
    if phase == BaneTransitionPhase.EXPAND:
        if ut in (UnitTypeId.BANELINGNEST, UnitTypeId.LAIR):
            return gas, None
        return gas, macro

    # 2-base, nest missing: build nest; no Lair / no 3rd yet.
    if phase == BaneTransitionPhase.PRE_NEST:
        if ut == UnitTypeId.LAIR:
            return gas, None
        if ct == CommandType.EXPAND or ut == UnitTypeId.HATCHERY:
            if game_townhalls_started(world) >= 2:
                return gas, None
        return gas, macro

    # No 3rd Hatch until Hooks (macro Hatch allowed in ARMY with mineral bank).
    if phase != BaneTransitionPhase.ARMY:
        if ct == CommandType.EXPAND or ut == UnitTypeId.HATCHERY:
            if game_townhalls_started(world) >= 2:
                return gas, None

    return gas, macro


def saturate_gas_workers(world: WorldState) -> int:
    """
    Gas drones after the rush eco stop (or warren already started).

    Fill **every ready extractor** (3 seats each). How many extractors exist
    is gated by ``_phase_max_extractors`` / want_extractor — do not hard-cap
    at 2 here (that left contain's 3rd gas and multi-base lines empty while
    minerals banked — G14 / season-2 matrix). Until ``EXPAND_SATURATE_DRONES``
    exist, gas stays 0 so the BO fills minerals first — **except** once a
    Roach Warren is started, keep gas filled even if the morphing drone
    briefly dips below that stop.

    **G19:** a critical worker wipe (militia leftovers) still forces gas=0 so
    minerals recover — do not park the last 3–4 drones on extractors.
    """
    from src.teacher.economy_planner import clamp_gas_for_mineral_recovery
    from src.teacher.milestones import EXPAND_SATURATE_DRONES

    drones = int(world.ready("DRONE") or 0)
    warren_started = int(world.total("ROACHWARREN") or 0) >= 1
    if not warren_started:
        if drones < int(EXPAND_SATURATE_DRONES):
            return 0
    ready_ext = int(world.ready("EXTRACTOR") or 0)
    slots = 3 * max(0, ready_ext)
    return int(
        clamp_gas_for_mineral_recovery(drones, min(slots, max(0, drones)))
    )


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
    """
    True → warren/lair illegal until EXPAND_SATURATE_DRONES on 2 bases.

    Once a Roach Warren is already started, never block Lair on a drone dip
    (militia deaths / morph spend). Phase derivation already leaves SATURATE
    when the warren exists; the executor must match or Lair stays chat-blocked
    forever, tip-12 never yields to the upgrade attack gate, and the 3rd Hatch
    keeps failing ``executor_blocks_third_pre_army_tech``.
    """
    from src.teacher.milestones import (
        EXPAND_SATURATE_DRONES,
        uses_expand_saturate_warren,
    )

    strategy = str(getattr(bot, "_teacher_strategy", "") or "")
    if not uses_expand_saturate_warren(strategy):
        return False
    # Warren already in → ROACH_BALL / LAIR / ARMY_TECH. Do not re-enter the
    # saturate drone gate (matches ``roach_transition_phase``).
    if _live_warren_started(bot):
        return False
    th = live_game_townhalls_started(bot)
    if th < 2:
        return True
    drones = 0
    workers = getattr(bot, "workers", None)
    if workers is not None:
        drones = len(list(workers))
    return drones < int(EXPAND_SATURATE_DRONES)


def _live_roach_count(bot: Any) -> int:
    """Ready Roaches including burrowed (matches WorldState.ready('ROACH'))."""
    from sc2.ids.unit_typeid import UnitTypeId

    units = getattr(bot, "units", None)
    if units is None:
        return 0
    n = 0
    try:
        items = list(units)
    except TypeError:
        return 0
    for u in items:
        tid = getattr(u, "type_id", None)
        if tid in (UnitTypeId.ROACH, UnitTypeId.ROACHBURROWED) and bool(
            getattr(u, "is_ready", True)
        ):
            n += 1
    return n


def _live_lair_started(bot: Any) -> bool:
    """
    True when Lair/Hive exists or is morphing / already_pending.

    Planner ARMY_TECH uses ``world.total('LAIR')`` (pending counts). Executor
    used to only see finished ``type_id == LAIR`` structures → every frame
    requested a 3rd Hatch, hit the block, and flooded the console.
    """
    from sc2.ids.unit_typeid import UnitTypeId

    structures = getattr(bot, "structures", None)
    if structures is not None:
        try:
            for s in list(structures):
                tid = getattr(s, "type_id", None)
                if tid in (UnitTypeId.LAIR, UnitTypeId.HIVE):
                    return True
        except TypeError:
            pass
    already = getattr(bot, "already_pending", None)
    if callable(already):
        try:
            if int(already(UnitTypeId.LAIR) or 0) > 0:
                return True
            if int(already(UnitTypeId.HIVE) or 0) > 0:
                return True
        except Exception:
            pass
    return False


def _live_warren_started(bot: Any) -> bool:
    from sc2.ids.unit_typeid import UnitTypeId

    structures = getattr(bot, "structures", None)
    if structures is not None:
        try:
            for s in list(structures):
                if getattr(s, "type_id", None) == UnitTypeId.ROACHWARREN:
                    return True
        except TypeError:
            pass
    already = getattr(bot, "already_pending", None)
    if callable(already):
        try:
            if int(already(UnitTypeId.ROACHWARREN) or 0) > 0:
                return True
        except Exception:
            pass
    return False


def executor_blocks_third_pre_army_tech(bot: Any) -> bool:
    """True → refuse Hatchery beyond 2 until ARMY_TECH (warren+20 Roaches+Lair)."""
    from src.teacher.milestones import uses_expand_saturate_warren

    strategy = str(getattr(bot, "_teacher_strategy", "") or "")
    if not uses_expand_saturate_warren(strategy):
        return False
    th = live_game_townhalls_started(bot)
    if th < 2:
        return False  # Natural expand still allowed.
    # E4: mined-out / fading local field → never refuse the next Hatch.
    # Ultralove contain sat on 2-base after "Mineral field depleted" because
    # this gate waited on Lair/20 Roaches while income died.
    # ``is True`` — MagicMock bots must not look like E4 income crisis.
    if getattr(bot, "_needs_base_replace", False) is True:
        return False
    # Same gate as ``roach_transition_phase`` → ARMY_TECH.
    if not _live_warren_started(bot):
        return True
    if _live_roach_count(bot) < 20:
        return True
    if not _live_lair_started(bot):
        return True
    return False


def executor_blocks_lair_pre_roach_ball(bot: Any) -> bool:
    """True → Lair illegal until 20 ready Roaches (incl. burrowed)."""
    from src.teacher.milestones import uses_expand_saturate_warren

    strategy = str(getattr(bot, "_teacher_strategy", "") or "")
    if not uses_expand_saturate_warren(strategy):
        return False
    return _live_roach_count(bot) < 20
