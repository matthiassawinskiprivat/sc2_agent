"""Goal-conditioned economy: primary milestone + slack lookahead + eco/defense."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional, Tuple

from src.teacher.milestones import (
    EXPAND_SATURATE_DRONES,
    Milestone,
    ROACH_TRANSITION_PRE_EXPAND_DRONES,
    StrategyPipeline,
    pipeline_for,
)
from src.teacher.world_state import WorldState

# Faster-ish income proxies (resources per second per worker). Tunable.
_K_MINERALS = 0.7
_K_GAS = 0.63


class MacroPreference(str, Enum):
    PRIMARY = "primary"
    LOOKAHEAD_BUILD = "lookahead_build"
    DRONE = "drone"
    ARMY = "army"
    NONE = "none"


class MilestoneStatus(str, Enum):
    DONE = "done"
    PENDING = "pending"
    AFFORDABLE = "affordable"
    WAITING = "waiting"


@dataclass(frozen=True)
class EconomyIntent:
    gas_workers: int
    want_extractor: bool
    macro_preference: MacroPreference
    primary_id: Optional[str] = None
    lookahead_id: Optional[str] = None
    drone_cap: int = 0
    army_floor: int = 0


def mineral_drone_cap(bases: int) -> int:
    """16 mineral drones per started base (before gas drones)."""
    return 16 * max(1, int(bases))


def drone_cap(bases: int, ready_extractors: int) -> int:
    return mineral_drone_cap(bases) + 3 * max(0, int(ready_extractors))


def optimal_gas_workers(
    *,
    minerals: int,
    vespene: int,
    cost_m: int,
    cost_g: int,
    workers: int,
    extractor_slots: int,
) -> int:
    """
    Pick gas worker count minimizing max(t_m, t_g) for remaining costs.

    ``extractor_slots`` = 3 * ready extractors (hard cap).
    """
    workers = max(0, int(workers))
    cap = max(0, min(int(extractor_slots), workers))
    need_m = max(0, int(cost_m) - int(minerals))
    need_g = max(0, int(cost_g) - int(vespene))
    if need_g <= 0 and need_m <= 0:
        return 0
    if need_g <= 0:
        # Only minerals left — pull off gas.
        return 0

    best_g = min(3, cap) if cap > 0 else 0
    best_t = float("inf")
    for g in range(0, cap + 1):
        m_w = max(0, workers - g)
        inc_m = max(1e-6, _K_MINERALS * max(1, m_w))
        t_m = need_m / inc_m if need_m > 0 else 0.0
        if need_g > 0 and g <= 0:
            t_g = 1e12
        elif need_g > 0:
            t_g = need_g / max(1e-6, _K_GAS * g)
        else:
            t_g = 0.0
        t = max(t_m, t_g)
        if t < best_t - 1e-9 or (abs(t - best_t) <= 1e-9 and g < best_g):
            best_t = t
            best_g = g
    return int(best_g)


def milestone_status(world: WorldState, ms: Milestone) -> MilestoneStatus:
    kind = (ms.kind or "").upper()
    if kind == "HAVE":
        name = str(ms.unit or "").upper()
        # Started (pending) counts as done — never stall the BO on morph timers.
        if world.total(name) >= int(ms.count):
            return MilestoneStatus.DONE
        if world.minerals >= int(ms.cost_minerals) and world.vespene >= int(
            ms.cost_vespene
        ):
            return MilestoneStatus.AFFORDABLE
        return MilestoneStatus.WAITING
    if kind == "RESEARCH":
        up = str(ms.upgrade or "").upper()
        if world.has_upgrade(up) or world.upgrade_started(up):
            return MilestoneStatus.DONE
        if world.minerals >= int(ms.cost_minerals) and world.vespene >= int(
            ms.cost_vespene
        ):
            return MilestoneStatus.AFFORDABLE
        return MilestoneStatus.WAITING
    if kind == "EXPAND":
        # Committed = morphing in game OR expand order in flight (walk-to-build).
        # Do not wait for the natural to finish morphing.
        started = int(world.townhalls_committed())
        if started >= int(ms.count):
            return MilestoneStatus.DONE
        if world.minerals >= int(ms.cost_minerals):
            return MilestoneStatus.AFFORDABLE
        return MilestoneStatus.WAITING
    if kind == "SATURATE":
        # Done at EXPAND_SATURATE_DRONES (rush eco — not full 16/base), OR warren
        # already started (drone spent on warren must not keep SATURATE primary
        # → drone flood instead of Roaches, with gas stuck undersaturated).
        if int(world.total("ROACHWARREN") or 0) >= 1:
            return MilestoneStatus.DONE
        drones = int(world.ready("DRONE") or 0)
        if drones >= int(EXPAND_SATURATE_DRONES):
            return MilestoneStatus.DONE
        # Never AFFORDABLE — forces drone spend while this is primary.
        return MilestoneStatus.WAITING
    if kind == "MINERAL_SATURATE":
        # Post-Lair: fill 16 minerals / base (+ gas seats). Keep gas filled.
        from src.teacher.bo_phase import game_townhalls_started

        bases = max(1, int(game_townhalls_started(world)))
        ready_ext = int(world.ready("EXTRACTOR") or 0)
        drones = int(world.ready("DRONE") or 0)
        if drones >= drone_cap(bases, ready_ext):
            return MilestoneStatus.DONE
        return MilestoneStatus.WAITING
    if kind == "COMPOSE":
        name = str(ms.unit or "").upper()
        if world.ready(name) >= int(ms.count):
            return MilestoneStatus.DONE
        if name == "ROACH":
            cost_m, cost_v = 75, 25
        elif name == "ZERGLING":
            cost_m, cost_v = 50, 0
        else:
            cost_m, cost_v = 50, 0
        if world.minerals >= cost_m and world.vespene >= cost_v:
            return MilestoneStatus.AFFORDABLE
        return MilestoneStatus.WAITING
    return MilestoneStatus.WAITING


def active_primary_lookahead(
    world: WorldState, pipeline: StrategyPipeline
) -> Tuple[Optional[Milestone], Optional[Milestone]]:
    """
    Primary = first incomplete milestone in order.

    Lookahead = the *immediate* next milestone only (and only if incomplete).
    Do **not** jump over a DONE ``SATURATE`` to ``WARREN`` — that built the
    Roach Warren on 1-base while expand was still waiting for 300 minerals
    (ling-rush drone counts already satisfied 1-base saturate).
    """
    milestones = list(pipeline.milestones)
    for i, ms in enumerate(milestones):
        if milestone_status(world, ms) == MilestoneStatus.DONE:
            continue
        primary = ms
        lookahead = None
        if i + 1 < len(milestones):
            nxt = milestones[i + 1]
            if milestone_status(world, nxt) != MilestoneStatus.DONE:
                lookahead = nxt
        return primary, lookahead
    return None, None


def combat_army_count(world: WorldState, army_unit: str = "ROACH") -> int:
    """Rough combat body count (roaches + leftover lings)."""
    roaches = int(world.ready("ROACH") or 0)
    lings = int(world.ready("ZERGLING") or 0)
    banes = int(world.ready("BANELING") or 0)
    if str(army_unit).upper() == "ROACH":
        return roaches + max(0, lings // 2) + banes
    return roaches + lings + banes


def plan_economy(
    world: WorldState,
    pipeline: StrategyPipeline,
    *,
    under_threat: bool = False,
    army_tech_ready: bool = True,
    alternate_tick: int = 0,
) -> EconomyIntent:
    """
    Compute gas quota + macro preference for one frame.

    ``alternate_tick`` drives drone/army interleave when below army floor
    (e.g. ``game_loop // 16``).
    """
    bases = max(1, int(world.townhalls_started()))
    ready_ext = int(world.ready("EXTRACTOR") or 0)
    drones = int(world.ready("DRONE") or 0)
    floor = int(pipeline.army_floor_fn(bases))
    army = combat_army_count(world, pipeline.army_unit)
    max_ext = _phase_max_extractors(world, pipeline)
    ext_slots = 3 * min(ready_ext, max_ext)

    primary, lookahead = active_primary_lookahead(world, pipeline)
    primary_id = primary.id if primary else None
    look_id = lookahead.id if lookahead else None
    primary_kind = (primary.kind or "").upper() if primary is not None else ""

    # Mineral saturate after natural; before natural pause at 12 drones.
    # Use game-started bases (not speculative expand latch) for the pre-expand cap.
    from src.teacher.bo_phase import (
        RoachTransitionPhase,
        enforce_roach_transition,
        game_townhalls_started,
        roach_transition_phase,
    )

    from src.teacher.milestones import uses_expand_saturate_warren

    game_bases = max(1, int(game_townhalls_started(world)))
    # Count morphing drones so two larva at 11 do not overshoot the pause cap.
    drones_for_cap = drones + int(world.pending("DRONE") or 0)
    cap = drone_cap(bases, min(ready_ext, max_ext))
    expand_saturate = uses_expand_saturate_warren(pipeline.name)
    if expand_saturate:
        # Cap from *game* bases — not primary kind. An issued expand latch can
        # mark EXPAND DONE while still 1 Hatch → SATURATE would otherwise open
        # a large drone cap and keep pumping instead of banking for the Hatch.
        # Until the 20-Roach ball, hold EXPAND_SATURATE_DRONES so larva go to
        # Roaches instead of full 16/base saturation.
        if game_bases < 2:
            cap = min(cap, int(ROACH_TRANSITION_PRE_EXPAND_DRONES))
        elif primary_kind == "SATURATE" or int(world.ready("ROACH") or 0) < 20:
            # Opening gas is pulled from the 20; dual gas (minerals > 500) adds +3.
            cap = int(EXPAND_SATURATE_DRONES)
            if bank_skew_allows_dual_gas(world) and int(max_ext) >= 2:
                cap = int(EXPAND_SATURATE_DRONES) + 3
        elif primary_kind == "MINERAL_SATURATE":
            # Full 16/base minerals + gas seats after Lair.
            cap = drone_cap(game_bases, min(ready_ext, max_ext))

    # Income mix toward primary remaining cost (0 if done/pending with no cost).
    cost_m = cost_g = 0
    # Hard: no gas until the natural is morphing/ready in game — expand is
    # minerals-only. Speculative expand latches must not unlock gas/warren.
    pre_natural = expand_saturate and game_bases < 2
    if primary is not None and (primary_kind == "EXPAND" or pre_natural):
        # Hatchery is minerals-only — never keep drones on gas while expanding.
        gas = 0
    elif primary is not None and primary_kind == "SATURATE":
        # Mineral saturate only — gas for Roaches starts in WARREN phase.
        gas = 0
    elif primary is not None and primary_kind == "MINERAL_SATURATE":
        # Keep dual gas filled while pumping minerals to 16/base.
        gas = min(ext_slots, drones, 3 * max_ext)
    elif primary is not None:
        st = milestone_status(world, primary)
        if st in (MilestoneStatus.WAITING, MilestoneStatus.AFFORDABLE):
            cost_m = max(0, int(primary.cost_minerals) - int(world.minerals))
            cost_g = max(0, int(primary.cost_vespene) - int(world.vespene))
            # Pass absolute costs into optimizer via minerals=0 trick:
            # use remaining as cost and bank as 0.
            gas = optimal_gas_workers(
                minerals=0,
                vespene=0,
                cost_m=cost_m,
                cost_g=cost_g,
                workers=drones,
                extractor_slots=ext_slots,
            )
        else:
            # Pending/done primary — only need gas for lookahead if any.
            gas = 0
            if lookahead is not None:
                lst = milestone_status(world, lookahead)
                if lst in (MilestoneStatus.WAITING, MilestoneStatus.AFFORDABLE):
                    gas = optimal_gas_workers(
                        minerals=0,
                        vespene=0,
                        cost_m=max(
                            0, int(lookahead.cost_minerals) - int(world.minerals)
                        ),
                        cost_g=max(
                            0, int(lookahead.cost_vespene) - int(world.vespene)
                        ),
                        workers=drones,
                        extractor_slots=ext_slots,
                    )
    else:
        # Pipeline complete — saturate gas up to max extractors for army.
        gas = min(ext_slots, drones, 3 * max_ext)

    # Surplus gas vs primary need → pull off (planner replaces bleed threshold).
    # Never strip gas when primary OR lookahead is COMPOSE army (Roaches need
    # continuous 25-gas spends) — pull-off after warren / during the Roach ball
    # starved production while minerals banked.
    primary_kind_u = (primary.kind or "").upper() if primary is not None else ""
    look_kind = (lookahead.kind or "").upper() if lookahead is not None else ""
    keep_gas_for_compose = primary_kind_u == "COMPOSE" or look_kind == "COMPOSE"
    if primary is not None and not keep_gas_for_compose:
        st = milestone_status(world, primary)
        if st == MilestoneStatus.PENDING or (
            int(primary.cost_vespene) <= int(world.vespene)
            and st != MilestoneStatus.WAITING
        ):
            # Keep a small buffer for lookahead gas costs.
            look_gas = int(lookahead.cost_vespene) if lookahead else 0
            if int(world.vespene) >= max(int(primary.cost_vespene), look_gas) + 50:
                if lookahead is None or milestone_status(
                    world, lookahead
                ) == MilestoneStatus.DONE:
                    gas = 0
                elif int(world.vespene) >= look_gas + 100:
                    # Still need some gas for lookahead unit production.
                    gas = min(gas, 3) if look_gas > 0 else 0

    # General rule: minerals > 500 → take another geyser (under phase max).
    mineral_bank_gas = bank_skew_allows_dual_gas(world)
    want_extractor = (
        ready_ext < max_ext
        and int(world.minerals) >= 75
        and (
            (primary and primary.cost_vespene > 0 and ready_ext < 1)
            or (gas >= 3 * max(1, ready_ext) and ready_ext < max_ext)
            or (mineral_bank_gas and ready_ext < max_ext)
        )
    )

    pref = _pick_macro(
        world,
        primary,
        lookahead,
        drones=drones_for_cap,
        drone_cap=cap,
        army=army,
        army_floor=floor,
        under_threat=bool(under_threat),
        army_tech_ready=bool(army_tech_ready),
        alternate_tick=int(alternate_tick),
    )

    # Final phase clamp: gas=0 / no warren before natural + mineral saturate.
    if expand_saturate:
        from src.teacher.bo_phase import saturate_gas_workers

        gas, _ = enforce_roach_transition(world, gas_workers=int(gas), macro=None)
        phase = roach_transition_phase(world)
        total_ext = int(world.total("EXTRACTOR") or 0)
        if phase in (
            RoachTransitionPhase.PRE_EXPAND,
            RoachTransitionPhase.SATURATE,
        ):
            # Opening extractor only — never dual gas before warren.
            want_extractor = want_extractor and total_ext < 1
        elif phase in (
            RoachTransitionPhase.WARREN,
            RoachTransitionPhase.ROACH_BALL,
            RoachTransitionPhase.LAIR,
            RoachTransitionPhase.ARMY_TECH,
        ):
            # Keep gas filled after warren (continuous 25-gas Roach spends).
            gas = max(int(gas), int(saturate_gas_workers(world)))
            want_extractor = want_extractor and total_ext < int(max_ext)

    return EconomyIntent(
        gas_workers=int(gas),
        want_extractor=bool(want_extractor),
        macro_preference=pref,
        primary_id=primary_id,
        lookahead_id=look_id,
        drone_cap=cap,
        army_floor=floor,
    )


# General mineral-bank gas: stranded minerals → open another geyser.
_DUAL_GAS_MINERALS = 500


def bank_skew_allows_dual_gas(world: WorldState) -> bool:
    """
    True when minerals are high enough to warrant another extractor.

    General rule: minerals **> 500** → unlock the next geyser (and +3 drones
    for expand→saturate rush eco). Sticky once latched on the bot (or once a
    second extractor is already started) so brief mineral dips while spending
    do not cancel the 2nd gas. Phase locks still force gas=0 / single geyser
    during ``PRE_EXPAND`` / ``SATURATE`` — this latch alone does not bypass those.
    """
    if int(world.total("EXTRACTOR") or 0) >= 2:
        return True
    if bool(getattr(world, "mineral_bank_gas_latched", False)):
        return True
    return int(world.minerals or 0) > int(_DUAL_GAS_MINERALS)


def _phase_max_extractors(world: WorldState, pipeline: StrategyPipeline) -> int:
    """Mineral-bank dual gas; expand/saturate stay on one geyser; contain 3rd after Lair."""
    from src.teacher.bo_phase import RoachTransitionPhase, roach_transition_phase
    from src.teacher.milestones import uses_expand_saturate_warren

    max_ext = int(pipeline.max_extractors)
    if not uses_expand_saturate_warren(pipeline.name):
        # Legacy / other pipelines keep their YAML extractor cap.
        return max_ext

    phase = roach_transition_phase(world)
    if phase in (
        RoachTransitionPhase.PRE_EXPAND,
        RoachTransitionPhase.SATURATE,
    ):
        # Never dual gas while expanding / mineral-saturating (G7).
        return min(1, max_ext)

    if bank_skew_allows_dual_gas(world):
        # Mineral bank opens the second geyser. Contain's 3rd waits for Lair.
        if max_ext > 2 and int(world.total("LAIR") or 0) >= 1:
            return max_ext
        return min(2, max_ext)
    return min(1, max_ext)


def _pick_macro(
    world: WorldState,
    primary: Optional[Milestone],
    lookahead: Optional[Milestone],
    *,
    drones: int,
    drone_cap: int,
    army: int,
    army_floor: int,
    under_threat: bool,
    army_tech_ready: bool,
    alternate_tick: int,
) -> MacroPreference:
    # Defense scramble: enemy attack commit / home raid → army only.
    if under_threat and army_tech_ready:
        return MacroPreference.ARMY

    # Saturate milestones: only drones until cap (no army / upgrade steal).
    if primary is not None and (primary.kind or "").upper() in (
        "SATURATE",
        "MINERAL_SATURATE",
    ):
        if drones < drone_cap:
            return MacroPreference.DRONE
        return MacroPreference.NONE

    # Natural expand: make drones only up to pre-expand cap, then bank 300.
    if primary is not None and (primary.kind or "").upper() == "EXPAND":
        st = milestone_status(world, primary)
        if st == MilestoneStatus.AFFORDABLE:
            return MacroPreference.PRIMARY
        if drones < drone_cap:
            return MacroPreference.DRONE
        # At pause cap (e.g. 12) and waiting for minerals — do not spend larva.
        return MacroPreference.NONE

    # Tech primary interrupts when affordable this frame (not COMPOSE).
    if primary is not None:
        st = milestone_status(world, primary)
        if st == MilestoneStatus.AFFORDABLE and primary.kind in (
            "HAVE",
            "RESEARCH",
        ):
            return MacroPreference.PRIMARY

    # Slack: primary pending/waiting — build affordable lookahead tech/expand.
    # Never lookahead-build warren / upgrades while still saturating.
    if primary is not None:
        st = milestone_status(world, primary)
        if st in (MilestoneStatus.PENDING, MilestoneStatus.WAITING):
            pk = (primary.kind or "").upper()
            if pk not in ("SATURATE", "MINERAL_SATURATE") and lookahead is not None:
                lst = milestone_status(world, lookahead)
                if lst == MilestoneStatus.AFFORDABLE and lookahead.kind in (
                    "HAVE",
                    "RESEARCH",
                    "EXPAND",
                ):
                    return MacroPreference.LOOKAHEAD_BUILD

    # Eco vs defense interleave (COMPOSE army is floor/cap driven, not PRIMARY).
    if army < army_floor and army_tech_ready:
        if drones < drone_cap and (alternate_tick % 2 == 0):
            return MacroPreference.DRONE
        return MacroPreference.ARMY

    if drones < drone_cap:
        return MacroPreference.DRONE

    if army_tech_ready:
        return MacroPreference.ARMY

    return MacroPreference.NONE


def plan_economy_for_strategy(
    world: WorldState,
    strategy_name: str,
    *,
    under_threat: bool = False,
    army_tech_ready: bool = True,
    alternate_tick: int = 0,
) -> Optional[EconomyIntent]:
    pipe = pipeline_for(strategy_name)
    if pipe is None:
        return None
    return plan_economy(
        world,
        pipe,
        under_threat=under_threat,
        army_tech_ready=army_tech_ready,
        alternate_tick=alternate_tick,
    )


def command_for_milestone(ms: Milestone, world: WorldState):
    """Build a Command for a tech/expand milestone (imported lazily)."""
    from src.agent.commands import Command, CommandType
    from sc2.ids.unit_typeid import UnitTypeId
    from sc2.ids.upgrade_id import UpgradeId
    from sc2.position import Point2

    own = None
    if world.own_start is not None:
        own = Point2((float(world.own_start[0]), float(world.own_start[1])))

    kind = (ms.kind or "").upper()
    if kind == "HAVE":
        unit = UnitTypeId[str(ms.unit).upper()]
        # Lair is a morph — executor still accepts BUILD LAIR.
        return Command(
            command_type=CommandType.BUILD,
            unit_type_id=unit,
            target_pos=own,
        )
    if kind == "RESEARCH":
        return Command(
            command_type=CommandType.RESEARCH,
            upgrade_id=UpgradeId[str(ms.upgrade).upper()],
        )
    if kind == "EXPAND":
        return Command(
            command_type=CommandType.EXPAND,
            unit_type_id=UnitTypeId.HATCHERY,
            target_pos=own,
        )
    if kind == "COMPOSE":
        unit = UnitTypeId[str(ms.unit or "ROACH").upper()]
        return Command(
            command_type=CommandType.TRAIN,
            unit_type_id=unit,
            count=1,
        )
    return None
