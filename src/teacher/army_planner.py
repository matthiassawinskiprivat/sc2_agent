"""Strategy-agnostic combat mode + target selection (V1)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Sequence, Tuple

from sc2.position import Point2

# Match StubCombatController margins without importing the heavy module at
# import time for simple unit tests that only use can_defeat_enemy_army.
_ENGAGE_MARGIN = 1.25
_REMEMBERED_MARGIN = 1.35

# Strategies that use the army planner for ATTACK/DEFEND target override.
ARMY_PLANNER_STRATEGIES = frozenset(
    {"roach_transition", "roach_contain", "bane_transition", "ling_rush"}
)

# Expo is "away from main" if farther than this from enemy_start.
_EXPO_MIN_DIST_FROM_MAIN = 15.0
# Local defenders weak enough to harass (own tip power vs local).
_HARASS_DEFENDER_RATIO = 0.45


class ArmyMode(str, Enum):
    DEFEND = "defend"
    PUSH_MAIN = "push_main"
    HARASS_EXPO = "harass_expo"
    MOP_UP = "mop_up"
    HOLD = "hold"


@dataclass(frozen=True)
class VisibleExpo:
    """Enemy townhall away from their main with optional local defense power."""

    x: float
    y: float
    defender_power: float = 0.0


@dataclass(frozen=True)
class ArmySituation:
    """Frame snapshot for the army planner (filled by the bot / tests)."""

    under_threat: bool = False
    enemy_main_cleared: bool = False
    own_start: Optional[Tuple[float, float]] = None
    enemy_start: Optional[Tuple[float, float]] = None
    enemy_natural: Optional[Tuple[float, float]] = None
    enemy_third: Optional[Tuple[float, float]] = None
    unprotected_expos: Tuple[VisibleExpo, ...] = ()
    # Visible enemy structure positions (any building) — mop these before search.
    known_enemy_buildings: Tuple[Tuple[float, float], ...] = ()
    own_army_power: float = 0.0
    enemy_army_power: float = 0.0
    remembered_enemy_power: float = 0.0
    mop_waypoint: Optional[Tuple[float, float]] = None
    # ling_rush early scout / run-by staging.
    ling_runby: bool = False
    # True while diving the MAIN (no Zealot/Adept yet). False → tip/run-by peel.
    ling_commit_dive: bool = False
    # Latched after Zealot/Adept/… seen on 1-base (FoW must not re-dive).
    anti_ling_peel_latched: bool = False
    # Enemy took a natural — stay aggressive (ling flood), never tip-peel.
    enemy_expanded: bool = False
    # Visible enemy combat counts (ZEALOT / ADEPT / ZERGLING parity gate peel).
    enemy_army_counts: Dict[str, int] = field(default_factory=dict)
    # Own ready Zerglings — ZvZ "roughly same count" hard-defense (L27).
    own_ling_count: int = 0
    # Own ready Roaches (incl. burrowed) — tip-12 ban once the ball forms (L20).
    own_roach_count: int = 0
    # Own ready Hydras — if ≥4 we can answer air at home (else L34 ignore).
    own_hydra_count: int = 0
    # Own ready Banelings — bane wave size / retreat (L39/L42).
    own_baneling_count: int = 0
    # Ready townhall count (L53 drone militia needs ≥2).
    own_base_count: int = 0
    # Fighting bodies for L53 (lings+roaches+banes+hydras; Queens excluded).
    own_combat_army_count: int = 0
    # Latched / visible Queen with drones nearby (L29 peel under <12 lings).
    enemy_queen_drone_ball: bool = False
    # bane_transition pre-wave: tip-2 enemy vision, rest home defense (L41).
    bane_tip_home: bool = False
    # bane_transition post-Hooks wave mode (attack / rebuild).
    bane_wave_mode: bool = False
    # Latched after a wiped attack wave — L54 stay defensive while rebuilding.
    army_crushed: bool = False


# Contain scout at enemy natural: vision tip only.
CONTAIN_WATCH_DETACHMENT = 2
# Unprotected expo harass: enough lings to pressure workers / unfinished TH.
# Roach-era contain only — see L56 (ling packs full-flood, never tip-12).
HARASS_EXPO_DETACHMENT = 12
# Below this Roach count, tip-12 is banned: leftover / opening lings full-pack
# the expo instead (ZvT ling attack must not park rest on the home ramp).
LING_EXPO_FULL_PACK_ROACH_MAX = 7
# Once this many Roaches exist, tip-12 expo is banned (L18/L20): either wait
# for the attack gate (contain tip / HOLD) or full-push — never peel the ball.
ROACH_BALL_EXPO_HARASS_FLOOR = 20
# Back-compat alias (contain / tests that mean "scout tip").
EXPO_WATCH_DETACHMENT = CONTAIN_WATCH_DETACHMENT


@dataclass(frozen=True)
class ArmyIntent:
    mode: ArmyMode
    target_pos: Optional[Point2]
    engage_army: bool
    reason: str = ""
    # Cap bodies sent to ``target_pos``; remainder hold at ``hold_pos``.
    detachment_size: Optional[int] = None
    hold_pos: Optional[Point2] = None
    # Honor ``hold_pos`` as forward staging (enemy 3rd); run-by on army leave.
    rest_forward: bool = False
    # Keep the whole ling pack forward (no wave-hold home).
    force_forward: bool = False
    # L5 FE flood: fight army at the natural (not worker-only dive micro).
    flood_expanded: bool = False


def can_defeat_enemy_army(
    own_power: float,
    enemy_power: float,
    remembered_power: float = 0.0,
    *,
    margin: float = _ENGAGE_MARGIN,
    remembered_margin: float = _REMEMBERED_MARGIN,
) -> bool:
    """
    True when our army should accept a fight vs combatants.

    Empty visible + empty memory → False (do not push blind into fog as
    "superior"). Visible empty but memory high → need own ≥ memory * margin.
    """
    own = float(own_power)
    vis = float(enemy_power)
    mem = float(remembered_power)
    if vis <= 1e-6 and mem <= 1e-6:
        # No combat read (fog / no snapshot) — trust the strategy attack gate.
        return True
    if own <= 1e-6:
        return False
    if vis > 1e-6 and own <= vis * margin:
        return False
    if mem > 1e-6 and own < mem * remembered_margin:
        return False
    return True


def _nearest_known_building(situation: ArmySituation) -> Optional[Point2]:
    """Closest already-detected enemy building to the mop ref (L24)."""
    known = situation.known_enemy_buildings
    if not known:
        return None
    ref = (
        _point(situation.mop_waypoint)
        or _point(situation.enemy_natural)
        or _point(situation.enemy_start)
        or _point(situation.own_start)
    )
    if ref is None:
        x, y = known[0]
        return Point2((float(x), float(y)))

    def _d(xy: Tuple[float, float]) -> float:
        return float(Point2((float(xy[0]), float(xy[1]))).distance_to(ref))

    best = min(known, key=_d)
    return Point2((float(best[0]), float(best[1])))


def _point(xy: Optional[Tuple[float, float]]) -> Optional[Point2]:
    if xy is None:
        return None
    return Point2((float(xy[0]), float(xy[1])))


def _has_strong_anti_ling_army(situation: ArmySituation) -> bool:
    """Zealot / Adept / Marine / Roaches / ZvZ parity / Queen+drones → peel."""
    from src.teacher.scout import enemy_forces_ling_retreat

    return enemy_forces_ling_retreat(
        situation.enemy_army_counts or {},
        own_lings=int(situation.own_ling_count or 0),
        drones_near_queen=bool(situation.enemy_queen_drone_ball),
    )


# Roach ball large enough that recalling it for Mutas throws the game (L34).
_GROUND_PUSH_HOME_IGNORE_ROACHES = 12
# With this many Hydras we can fight air at home — allow DEFEND recall.
_GROUND_PUSH_HOME_IGNORE_MAX_HYDRA = 3


def ground_only_push_ignores_air_home_raid(
    situation: ArmySituation,
    *,
    attack_gate_open: bool,
) -> bool:
    """
    L34: committed Roach push must not walk home for Mutalisk / Brood Lord
    raids the ground army cannot shoot. Queens/home guards still clear
    what they can via combat; the ball stays on the base objective.
    """
    if not attack_gate_open:
        return False
    if int(situation.own_roach_count or 0) < int(_GROUND_PUSH_HOME_IGNORE_ROACHES):
        return False
    if int(situation.own_hydra_count or 0) > int(_GROUND_PUSH_HOME_IGNORE_MAX_HYDRA):
        return False
    return True


# Natural pad still "live" for FE flood if a building/TH sits this close.
_FE_NATURAL_ACTIVE_RADIUS = 22.0


def _fe_natural_still_active(
    situation: ArmySituation, natural: Point2
) -> bool:
    """
    True while the enemy natural still has a visible structure to clear (L26).

    Once the FE townhall / buildings are gone, keep flooding but retarget the
    **main** — do not camp the empty pad.
    """
    r = float(_FE_NATURAL_ACTIVE_RADIUS)
    for expo in situation.unprotected_expos:
        try:
            if float(Point2((float(expo.x), float(expo.y))).distance_to(natural)) <= r:
                return True
        except (TypeError, ValueError):
            continue
    for xy in situation.known_enemy_buildings:
        try:
            if float(Point2((float(xy[0]), float(xy[1]))).distance_to(natural)) <= r:
                return True
        except (TypeError, ValueError):
            continue
    return False


def _ling_worker_pressure_intent(
    situation: ArmySituation, *, natural: Optional[Point2], enemy: Optional[Point2]
) -> ArmyIntent:
    """
    All available lings dive for workers — enemy **main** (1-base), or the
    **natural** when they already expanded (L5 full flood onto the FE).

    Never tip-split: ``detachment_size`` / ``rest_forward`` stay unset so the
    whole pack attacks together. After the FE is wiped, continue into the
    **main** (L26) instead of camping the empty natural.
    """
    if situation.enemy_expanded and natural is not None:
        # Full flood: accept fights vs defenders (L5 / L25).
        engage = True
        flood = True
        if _fe_natural_still_active(situation, natural):
            target = natural
            reason = "ling_flood_expanded"
        else:
            # FE cleared — roll the pack into the main base.
            target = enemy or natural
            reason = "ling_flood_continue_main"
    else:
        # Missing enemy_start used to send force_forward onto the natural and
        # camp there — keep 1-base dives on the main.
        target = enemy or _point(situation.own_start)
        reason = "ling_worker_pressure"
        # Distract workers; peel / avoid Zealots — do not hard-fight army.
        engage = False
        flood = False
    return ArmyIntent(
        mode=ArmyMode.PUSH_MAIN,
        target_pos=target,
        engage_army=engage,
        reason=reason,
        detachment_size=None,
        hold_pos=None,
        rest_forward=False,
        force_forward=True,
        flood_expanded=flood,
    )


def plan_army(
    situation: ArmySituation,
    *,
    attack_gate_open: bool,
    defend_gate_open: bool = False,
) -> ArmyIntent:
    """
    Deterministic mode + target for one frame.

    See ``ARMY.md`` decision order.
    """
    own = _point(situation.own_start)
    enemy = _point(situation.enemy_start)
    natural = _point(situation.enemy_natural)

    # 1. Home threat — except latched ling run-by peel (L3): keep tip/rest
    # forward so the pack dives their main instead of recalling into the push.
    # Bane tip-home (L41): always defend home (emergency Banelings / lings).
    # L34: Roach ball with attack gate open ignores air home raids (no AA) —
    # fall through to PUSH so burrow-split / brute-force keeps going.
    if situation.under_threat:
        if situation.bane_tip_home:
            home = own
            return ArmyIntent(
                mode=ArmyMode.DEFEND,
                target_pos=home,
                engage_army=True,
                reason="home_under_attack",
            )
        if situation.ling_runby and not situation.enemy_expanded and (
            bool(situation.anti_ling_peel_latched)
            or _has_strong_anti_ling_army(situation)
        ):
            return _ling_runby_split_intent(
                situation, natural=natural, enemy=enemy
            )
        if not ground_only_push_ignores_air_home_raid(
            situation, attack_gate_open=attack_gate_open
        ):
            from src.runtime.stub_combat_controller import (
                drone_militia_should_defend,
                own_combat_army_body_count,
            )

            combat_n = int(situation.own_combat_army_count or 0)
            if combat_n <= 0:
                combat_n = own_combat_army_body_count(
                    own_ling_count=situation.own_ling_count,
                    own_roach_count=situation.own_roach_count,
                    own_baneling_count=situation.own_baneling_count,
                    own_hydra_count=situation.own_hydra_count,
                )
            home = own
            reason = "home_under_attack"
            if drone_militia_should_defend(
                under_threat=True,
                own_base_count=int(situation.own_base_count or 0),
                own_combat_army_count=combat_n,
            ):
                reason = "drone_militia_defend"
            return ArmyIntent(
                mode=ArmyMode.DEFEND,
                target_pos=home,
                engage_army=True,
                reason=reason,
            )

    # 2. Main cleared → mop-up (L24: known buildings before map search)
    if situation.enemy_main_cleared:
        known = _nearest_known_building(situation)
        mop = known or _point(situation.mop_waypoint) or natural or enemy
        return ArmyIntent(
            mode=ArmyMode.MOP_UP,
            target_pos=mop,
            engage_army=True,
            reason=(
                "known_enemy_building"
                if known is not None
                else "enemy_main_cleared"
            ),
        )

    # 2a. bane_transition pre-wave: tip scout + home defense (not ling flood).
    if situation.bane_tip_home and not attack_gate_open:
        return _bane_tip_home_intent(situation, enemy=enemy, own=own)

    # 2b. ling scout / run-by:
    #     - Enemy expanded (L5): full-pack flood onto the natural (no tip-2).
    #     - 1-base + visible OR latched anti-ling (L3): peel to tip/run-by.
    #       Latch survives FoW so we do not re-dive after Adept leaves vision.
    #     - Else (L1): dive MAIN for workers.
    if situation.ling_runby:
        if situation.enemy_expanded:
            return _ling_worker_pressure_intent(
                situation, natural=natural, enemy=enemy
            )
        # Visible counters OR latched hard_defense (survives FoW).
        if _has_strong_anti_ling_army(situation) or bool(
            situation.anti_ling_peel_latched
        ):
            return _ling_runby_split_intent(
                situation, natural=natural, enemy=enemy
            )
        return _ling_worker_pressure_intent(
            situation, natural=natural, enemy=enemy
        )

    superior = can_defeat_enemy_army(
        situation.own_army_power,
        situation.enemy_army_power,
        situation.remembered_enemy_power,
    )

    # 2c. L54: after a crushed wave vs superior enemy, hold home and rebuild
    #     (eco + army before upgrades). Do not tip-12 or poke while inferior.
    if (
        bool(situation.army_crushed)
        and not superior
        and not attack_gate_open
    ):
        home = own
        return ArmyIntent(
            mode=ArmyMode.DEFEND,
            target_pos=home,
            engage_army=True,
            reason="post_crush_rebuild",
            detachment_size=None,
            hold_pos=home,
            rest_forward=False,
        )

    # 3. Attack gate (incl. latched Roach push) → full-army push. Must beat
    #    unprotected-expo tip-12 and contain tip-2: otherwise a visible natural
    #    forever blocks the Roach wave, or ready-count flicker flips
    #    PUSH ↔ tip-12 (L20 sticky latch on scout.roach_push_latched).
    if attack_gate_open:
        # L42: bane waves — if Ling+Baneling bodies < 10 and not superior,
        # rebuild at the pad in front of our natural (never count Lings only).
        if situation.bane_wave_mode:
            from src.teacher.milestones import BANE_RETREAT_ARMY

            bodies = int(situation.own_ling_count or 0) + int(
                situation.own_baneling_count or 0
            )
            if bodies < int(BANE_RETREAT_ARMY) and not superior:
                rally = _bane_rebuild_rally(own, enemy)
                return ArmyIntent(
                    mode=ArmyMode.DEFEND,
                    target_pos=rally,
                    engage_army=False,
                    reason="bane_wave_rebuild",
                    detachment_size=None,
                    hold_pos=rally,
                    rest_forward=False,
                )
        if superior:
            return ArmyIntent(
                mode=ArmyMode.PUSH_MAIN,
                target_pos=enemy or own,
                engage_army=True,
                reason="superior_push_main",
            )
        return ArmyIntent(
            mode=ArmyMode.PUSH_MAIN,
            target_pos=enemy or own,
            engage_army=True,
            reason="timing_push_main",
        )

    # 4. Unprotected expo — pre-attack-gate **and** pre-Roach-ball only.
    # L56: ling-heavy packs (ZvT opening / leftover ling attack) **full-pack**
    # the expo — tip-12 + rest-on-ramp is a Roach-era contain tool, not a
    # ling attack. Tip-12 only while a small Roach ball is home (8–19).
    # ≥20 Roaches: never tip-12 (L18/L20) — contain tip / HOLD until push.
    expos = _rank_expos(situation)
    roaches = int(situation.own_roach_count or 0)
    lings = int(situation.own_ling_count or 0)
    if expos and roaches < ROACH_BALL_EXPO_HARASS_FLOOR:
        expo = expos[0]
        expo_pt = Point2((expo.x, expo.y))
        if roaches <= int(LING_EXPO_FULL_PACK_ROACH_MAX) and lings >= 6:
            return ArmyIntent(
                mode=ArmyMode.HARASS_EXPO,
                target_pos=expo_pt,
                engage_army=True,
                reason="ling_flood_expo",
                detachment_size=None,
                hold_pos=None,
                force_forward=True,
                flood_expanded=True,
            )
        if roaches > int(LING_EXPO_FULL_PACK_ROACH_MAX):
            return ArmyIntent(
                mode=ArmyMode.HARASS_EXPO,
                target_pos=expo_pt,
                engage_army=False,
                reason="unprotected_expo",
                detachment_size=HARASS_EXPO_DETACHMENT,
                hold_pos=None,
            )

    # 5. Contain scout (attack gate still closed): tip at natural; rest ramp.
    if defend_gate_open and natural is not None:
        return _contain_or_runby_intent(situation, natural)
    if defend_gate_open:
        # No natural known — HOLD so combat parks at the ramp, not hatch.
        return ArmyIntent(
            mode=ArmyMode.HOLD,
            target_pos=None,
            engage_army=False,
            reason="defend_gate_hold_ramp",
        )

    return ArmyIntent(
        mode=ArmyMode.HOLD,
        target_pos=None,
        engage_army=False,
        reason="no_combat_gate",
    )


def _bane_rebuild_rally(
    own: Optional[Point2], enemy: Optional[Point2]
) -> Optional[Point2]:
    """Gather pad in front of our natural / toward the enemy (L42)."""
    if isinstance(own, Point2) and isinstance(enemy, Point2):
        try:
            return own.towards(enemy, 28.0)
        except Exception:
            return own
    return own


def _bane_tip_home_intent(
    situation: ArmySituation,
    *,
    enemy: Optional[Point2],
    own: Optional[Point2],
) -> ArmyIntent:
    """
    L41: disposable tip-2 at the enemy front; rest holds home / own ramp.

    Combat replaces tip tags when they die. Rest never trickles forward.
    """
    watch = enemy or _point(situation.enemy_natural) or own
    # Rest gathers in front of our natural (speed makes home-ramp too far).
    rally = _bane_rebuild_rally(own, enemy) or own or _point(situation.own_start)
    return ArmyIntent(
        mode=ArmyMode.DEFEND,
        target_pos=watch,
        engage_army=False,
        reason="bane_tip_scout",
        detachment_size=CONTAIN_WATCH_DETACHMENT,
        hold_pos=rally,
        rest_forward=False,
        force_forward=False,
    )


def _ling_runby_split_intent(
    situation: ArmySituation,
    *,
    natural: Optional[Point2],
    enemy: Optional[Point2],
) -> ArmyIntent:
    """
    After Zealot/Adept scout: **2 tip** at the enemy **natural**; **rest** park
    as close as possible to the enemy main but **off** the leave path.

    Tip stays at the natural to scout move-out and stay alive. Rest waits at
    the near-main park until move-out is confirmed, then dives workers.
    """
    from src.teacher.runby_geometry import (
        runby_rest_staging_point,
        runby_tip_watch_point,
    )

    own = _point(situation.own_start)
    third = _point(situation.enemy_third)
    if own is not None and enemy is not None:
        stage = runby_rest_staging_point(
            own, enemy, natural=natural, third=third
        )
        # Prefer the natural itself for tip (owner contract); flanks are
        # combat micro. Fall back to geometry only when natural unknown.
        watch = (
            natural
            if isinstance(natural, Point2)
            else runby_tip_watch_point(
                own, enemy, natural=natural, rest_stage=stage
            )
        )
    else:
        # Incomplete map knowledge — fall back to third / natural estimates.
        stage = third or natural or enemy or own
        watch = natural or third or enemy or own
    return ArmyIntent(
        mode=ArmyMode.DEFEND,
        target_pos=watch,
        engage_army=False,
        reason="ling_runby_split",
        detachment_size=CONTAIN_WATCH_DETACHMENT,
        hold_pos=stage,
        rest_forward=True,
    )


def _contain_or_runby_intent(
    situation: ArmySituation, natural: Point2
) -> ArmyIntent:
    """
    Default contain: 2 at natural, rest on main ramp.

    ``ling_runby`` (after strong anti-ling army): tip + 3rd run-by staging.
    """
    if situation.ling_runby:
        return _ling_runby_split_intent(
            situation,
            natural=natural,
            enemy=_point(situation.enemy_start),
        )
    return ArmyIntent(
        mode=ArmyMode.DEFEND,
        target_pos=natural,
        engage_army=False,
        reason="defend_gate_watch_tip",
        detachment_size=CONTAIN_WATCH_DETACHMENT,
        hold_pos=None,
        rest_forward=False,
    )


def _rank_expos(situation: ArmySituation) -> List[VisibleExpo]:
    """Expos far from enemy main with weak local defense relative to us."""
    enemy = situation.enemy_start
    own_p = float(situation.own_army_power)
    out: List[VisibleExpo] = []
    for expo in situation.unprotected_expos:
        if enemy is not None:
            dx = float(expo.x) - float(enemy[0])
            dy = float(expo.y) - float(enemy[1])
            if (dx * dx + dy * dy) ** 0.5 < _EXPO_MIN_DIST_FROM_MAIN:
                continue
        local = float(expo.defender_power)
        if own_p > 1e-6 and local > own_p * _HARASS_DEFENDER_RATIO:
            continue
        # Soft: no own army → skip harass
        if own_p <= 1e-6:
            continue
        out.append(expo)
    # Prefer weakest defenders, then closest to us.
    own = situation.own_start or (0.0, 0.0)

    def _key(e: VisibleExpo) -> Tuple[float, float]:
        dx = e.x - float(own[0])
        dy = e.y - float(own[1])
        return (float(e.defender_power), (dx * dx + dy * dy) ** 0.5)

    out.sort(key=_key)
    return out


def command_for_army_intent(intent: ArmyIntent) -> Optional["Command"]:
    """Build ATTACK/DEFEND standing command; HOLD → None."""
    from src.agent.commands import Command, CommandType

    if intent.mode == ArmyMode.HOLD or intent.target_pos is None:
        return None
    detach = intent.detachment_size
    hold = intent.hold_pos
    forward = bool(intent.rest_forward)
    force = bool(intent.force_forward)
    flood = bool(intent.flood_expanded)
    if intent.mode == ArmyMode.DEFEND:
        return Command(
            command_type=CommandType.DEFEND,
            target_pos=intent.target_pos,
            engage_army=bool(intent.engage_army),
            detachment_size=detach,
            hold_pos=hold,
            rest_forward=forward,
            force_forward=force,
            flood_expanded=flood,
        )
    # PUSH_MAIN / HARASS_EXPO / MOP_UP → ATTACK with target
    return Command(
        command_type=CommandType.ATTACK,
        target_pos=intent.target_pos,
        engage_army=bool(intent.engage_army),
        detachment_size=detach,
        hold_pos=hold,
        rest_forward=forward,
        force_forward=force,
        flood_expanded=flood,
    )


def apply_army_intent(
    intent: ArmyIntent,
    standing: List["Command"],
) -> List["Command"]:
    """Replace standing ATTACK/DEFEND with planner command (or clear)."""
    from src.agent.commands import CommandType

    standing = [
        c
        for c in standing
        if c.command_type not in (CommandType.ATTACK, CommandType.DEFEND)
    ]
    cmd = command_for_army_intent(intent)
    if cmd is not None:
        standing.append(cmd)
    return standing


def strategy_uses_army_planner(name: str) -> bool:
    return str(name) in ARMY_PLANNER_STRATEGIES


def build_army_situation_from_bot(
    bot: object,
    *,
    under_threat: bool,
    enemy_main_cleared: bool,
    remembered_enemy_power: float = 0.0,
    mop_waypoint: Optional[Tuple[float, float]] = None,
    enemy_natural: Optional[Tuple[float, float]] = None,
    enemy_third: Optional[Tuple[float, float]] = None,
    ling_runby: bool = False,
    ling_commit_dive: bool = False,
    anti_ling_peel_latched: bool = False,
    enemy_expanded: bool = False,
    enemy_army_counts: Optional[Dict[str, int]] = None,
    own_ling_count: int = 0,
    own_roach_count: int = 0,
    own_hydra_count: int = 0,
    enemy_queen_drone_ball: bool = False,
) -> ArmySituation:
    """
    Collect visible townhalls / combat powers from a live BotAI-like object.
    """
    from src.runtime.stub_combat_controller import (
        _is_army_unit,
        _is_enemy_combatant,
        side_combat_power,
    )
    from src.teacher.scout import _is_enemy_townhall_unit

    own_start = None
    sl = getattr(bot, "start_location", None)
    if sl is not None:
        own_start = (float(sl.x), float(sl.y))

    enemy_start = None
    starts = getattr(bot, "enemy_start_locations", None) or []
    if starts:
        enemy_start = (float(starts[0].x), float(starts[0].y))

    enemies = list(getattr(bot, "enemy_units", []) or []) + list(
        getattr(bot, "enemy_structures", []) or []
    )
    own_army = [
        u
        for u in (getattr(bot, "units", None) or [])
        if _is_army_unit(u)
    ]
    enemy_combat = [e for e in enemies if _is_enemy_combatant(e)]
    own_power = float(side_combat_power(own_army, opposing=enemy_combat))
    enemy_power = float(side_combat_power(enemy_combat, opposing=own_army))

    expos: List[VisibleExpo] = []
    known_buildings: List[Tuple[float, float]] = []
    for e in enemies:
        pos = getattr(e, "position", None)
        if pos is None:
            continue
        is_structure = bool(getattr(e, "is_structure", False))
        if is_structure:
            known_buildings.append((float(pos.x), float(pos.y)))
        if not _is_enemy_townhall_unit(e):
            continue
        # Local defenders near this TH.
        local = []
        for c in enemy_combat:
            cp = getattr(c, "position", None)
            if cp is None:
                continue
            try:
                if float(cp.distance_to(pos)) <= 18.0:
                    local.append(c)
            except (TypeError, ValueError):
                continue
        expos.append(
            VisibleExpo(
                x=float(pos.x),
                y=float(pos.y),
                defender_power=float(side_combat_power(local, opposing=own_army)),
            )
        )

    from src.teacher.scout import _count_own_lings

    own_lings = int(own_ling_count or 0)
    if own_lings <= 0:
        own_lings = int(_count_own_lings(bot) or 0)

    own_roaches = int(own_roach_count or 0)
    own_hydras = int(own_hydra_count or 0)
    own_banes = 0
    if own_roaches <= 0 or own_hydras <= 0:
        try:
            from sc2.ids.unit_typeid import UnitTypeId

            n_r = 0
            n_h = 0
            n_b = 0
            for u in list(getattr(bot, "units", None) or []):
                tid = getattr(u, "type_id", None)
                if tid in (UnitTypeId.ROACH, UnitTypeId.ROACHBURROWED):
                    n_r += 1
                elif tid == UnitTypeId.HYDRALISK:
                    n_h += 1
                elif tid == UnitTypeId.BANELING:
                    n_b += 1
            if own_roaches <= 0:
                own_roaches = n_r
            if own_hydras <= 0:
                own_hydras = n_h
            own_banes = n_b
        except Exception:
            pass

    from src.runtime.stub_combat_controller import (
        own_base_positions,
        own_combat_army_body_count,
    )

    base_n = len(own_base_positions(bot))
    combat_n = own_combat_army_body_count(
        own_ling_count=own_lings,
        own_roach_count=own_roaches,
        own_baneling_count=own_banes,
        own_hydra_count=own_hydras,
    )

    return ArmySituation(
        under_threat=bool(under_threat),
        enemy_main_cleared=bool(enemy_main_cleared),
        own_start=own_start,
        enemy_start=enemy_start,
        enemy_natural=enemy_natural,
        enemy_third=enemy_third,
        unprotected_expos=tuple(expos),
        known_enemy_buildings=tuple(known_buildings),
        own_army_power=own_power,
        enemy_army_power=enemy_power,
        remembered_enemy_power=float(remembered_enemy_power),
        mop_waypoint=mop_waypoint,
        ling_runby=bool(ling_runby),
        ling_commit_dive=bool(ling_commit_dive),
        anti_ling_peel_latched=bool(anti_ling_peel_latched),
        enemy_expanded=bool(enemy_expanded),
        enemy_army_counts=dict(enemy_army_counts or {}),
        own_ling_count=own_lings,
        own_roach_count=own_roaches,
        own_hydra_count=own_hydras,
        own_base_count=base_n,
        own_combat_army_count=combat_n,
        enemy_queen_drone_ball=bool(enemy_queen_drone_ball),
    )
