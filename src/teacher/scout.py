"""Opponent scout blackboard + Terran ramp-wall heuristic + Overlord perch."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

# Buildings must sit near the enemy main ramp — not merely in the main.
_RAMP_WALL_RADIUS = 12.0
# Depot and barracks/bunker must sit this close — a larger gap is not a seal.
_WALL_PIECE_MAX_GAP = 5.5
# Pathing probe: sample offsets across the ramp corridor; ≥ this many open
# cells in a row ⇒ walkable gap ⇒ not a wall.
_WALL_GAP_OPEN_CELLS = 2

_WALL_DEPOT_NAMES = frozenset({"SUPPLYDEPOT", "SUPPLYDEPOTLOWERED"})
_WALL_BLOCKER_NAMES = frozenset({"BARRACKS", "BUNKER"})
_TERRAN_HINT_NAMES = frozenset(
    {
        "SUPPLYDEPOT",
        "SUPPLYDEPOTLOWERED",
        "BARRACKS",
        "BUNKER",
        "COMMANDCENTER",
        "ORBITALCOMMAND",
        "PLANETARYFORTRESS",
        "REFINERY",
        "FACTORY",
        "STARPORT",
        "ENGINEERINGBAY",
    }
)


# Air units that can shoot Overlords → pull scouts home.
_OL_AIR_THREAT_NAMES = frozenset(
    {
        "VIKINGFIGHTER",
        "VIKINGASSAULT",
        "LIBERATOR",
        "LIBERATORAG",
        "BATTLECRUISER",
        "PHOENIX",
        "VOIDRAY",
        "CARRIER",
        "TEMPEST",
        "MOTHERSHIP",
        "MUTALISK",
        "CORRUPTOR",
    }
)

# Combat / harass air that beats pure Zerglings → latch anti-air tech (Hydras).
_ENEMY_AIR_UNIT_NAMES = frozenset(
    {
        *_OL_AIR_THREAT_NAMES,
        "ORACLE",
        "BANSHEE",
        "BROODLORD",
        "BROODLORDMP",
        "INTERCEPTOR",
        "RAVEN",
        "MEDIVAC",
        "WARPPRISM",
        "WARPPRISMPHASING",
        "OVERLORDTRANSPORT",
        "OVERSEER",
    }
)

# Air production — latch early so Lair / Hydra Den start before the flock lands.
_ENEMY_AIR_TECH_STRUCTURES = frozenset(
    {
        "STARPORT",
        "STARPORTFLYING",
        "STARGATE",
        "SPIRE",
        "GREATERSPIRE",
        "FLEETBEACON",
        "FUSIONCORE",
    }
)

# ~1 minute of game time (python-sc2: time ≈ game_loop / 22.4).
NATURAL_CHECK_INTERVAL_LOOPS = 1344

# Enemy main "cleared" / expansion search (army + Overlords).
_ENEMY_MAIN_CLEAR_RADIUS = 20.0
_OWN_BASE_EXCLUDE_RADIUS = 15.0
_EXPANSION_CHECK_RADIUS = 12.0
# Must be inside unit vision of the start (~9–11) so FoW cannot "clear" a
# living Nexus while the tip sits 20+ tiles out and then mop (L22 latch).
_PACK_NEAR_ENEMY_MAIN = 12.0
# Skip degenerate midpoints between near-neighbor expansions (L23).
_MIN_INTER_EXPANSION_SPAN = 18.0

# Keep this far outside ground AA weapon range when fleeing.
OL_GROUND_AA_MARGIN = 2.5
# React once a ground AA unit is this close (even if not yet in range).
OL_GROUND_AA_DETECT = 12.0
# L43: Overseers follow the army but stay outside AA (+ margin).
_OVERSEER_ARMY_FOLLOW_RADIUS = 8.0
_OVERSEER_ARMY_BEHIND = 3.0
_OVERSEER_AA_MARGIN = 2.5
_OVERSEER_AA_DETECT = 14.0

# Fallback air ranges when Unit.air_range is missing (unit tests / fog).
_GROUND_AA_RANGE_FALLBACK: dict = {
    "MARINE": 5.0,
    "GHOST": 7.5,
    "THOR": 10.0,
    "THORAP": 10.0,
    "CYCLONE": 5.0,
    "MISSILETURRET": 7.0,
    "AUTOTURRET": 6.0,
    "STALKER": 6.0,
    "ARCHON": 3.0,
    "SENTRY": 5.0,
    "PHOTONCANNON": 7.0,
    "QUEEN": 7.0,
    "HYDRALISK": 5.0,
    "SPORECRAWLER": 7.0,
    "SPORECRAWLERUPROOTED": 7.0,
}


@dataclass
class ScoutBlackboard:
    """Facts about the opponent — separate from own WorldState."""

    enemy_race: Optional[str] = None  # "Terran" | "Zerg" | "Protoss" | None
    enemy_walled: bool = False
    enemy_expanded: bool = False
    enemy_ol_air_threat: bool = False
    # Latched when enemy air units or air tech (Starport / Stargate / Spire)
    # are seen — ling_rush opens Lair → Hydra Den on a mineral bank.
    enemy_air: bool = False
    # Latched when Dark Templar or Dark Shrine is seen (subset of cloak).
    enemy_dark_templar: bool = False
    # Latched when any cloaked / burrowed threat is seen — Overseers + OL speed
    # (L43). Peak visible cloaked count drives Overseer target (1 per 5).
    enemy_cloak: bool = False
    enemy_cloaked_count: int = 0
    # Latched when Siege Tank (mobile or sieged) is seen — OL speed + hold ring
    # / dive-on-unsiege micro (L49–L52).
    enemy_siege_tanks: bool = False
    # Latched when combat reports a collapsed ling wave (tech switch).
    army_crushed: bool = False
    # Latched once the Roach attack gate opens (contain ≥40 / supply-block /
    # L19). Stays on until the Roach ball is wiped so we never flip
    # PUSH_MAIN ↔ tip-12 expo every time the ready count dips (L20).
    roach_push_latched: bool = False
    # Latched when visible enemy army hard-counters pure Zerglings
    # (Adepts/Stalkers, Roaches, …) — switch off the ling timing early.
    enemy_hard_defense: bool = False
    # Latched once we spy an enemy Roach Warren (L30) — immediate eco switch.
    enemy_roach_warren: bool = False
    # Latched once Queen + nearby drones forced a peel with too few lings (L29).
    enemy_queen_drone_ball: bool = False
    # Latched once the timing wave has left home (combat peak ≥ 6). Tech
    # switches must wait for this so we do not dual-gas / Roach before the
    # first attack (user: transition only after the wave was sent).
    timing_wave_sent: bool = False
    # Latched when the enemy main townhall is gone — army/OLs search expansions.
    enemy_main_cleared: bool = False
    # Latched when we scouted the enemy natural and found no townhall there
    # (Protoss 1-base contain → roach_contain). Not cleared by fog.
    enemy_natural_empty: bool = False
    # Visible enemy combat unit counts (type name → n) for matchup compose.
    enemy_army_counts: Dict[str, int] = field(default_factory=dict)
    visible_structure_types: Set[str] = field(default_factory=set)
    # Debug / tests: force wall flag regardless of heuristic.
    force_enemy_walled: Optional[bool] = None

    @property
    def effective_enemy_walled(self) -> bool:
        if self.force_enemy_walled is not None:
            return bool(self.force_enemy_walled)
        return self.enemy_walled


@dataclass(frozen=True)
class NaturalScoutPlan:
    """First-Overlord perch at / near the enemy natural."""

    perch: Any  # Point2
    natural: Any  # Point2
    # True when perch has no high-ground vision → peek natural every minute.
    needs_periodic_check: bool


@dataclass(frozen=True)
class OverlordScoutPlan:
    """Role destinations for opening Overlords."""

    home_retreat: Any  # Point2
    natural: Optional[NaturalScoutPlan]
    proxy_patrol_waypoints: List[Any]
    # TvP: unpathable perches at the map expansions furthest from our main.
    flank_perches: List[Any]
    # ZvZ: choke / high-ground posts, enemy-proximal first.
    zerg_posts: List[Any]
    enemy_race: Optional[str]
    retreat: bool
    # After enemy main falls: expansion sites to peek for hidden bases.
    expansion_search: List[Any] = field(default_factory=list)


def update_scout_from_bot(scout: ScoutBlackboard, bot: Any) -> ScoutBlackboard:
    """Refresh scout facts from visible enemy units/structures."""
    from sc2.data import Race

    race = getattr(bot, "enemy_race", None)
    if race is not None:
        if race == Race.Terran:
            scout.enemy_race = "Terran"
        elif race == Race.Zerg:
            scout.enemy_race = "Zerg"
        elif race == Race.Protoss:
            scout.enemy_race = "Protoss"

    visible: Set[str] = set()
    enemy_structures = getattr(bot, "enemy_structures", None)
    if enemy_structures is not None:
        for s in list(enemy_structures):
            tid = getattr(s, "type_id", None)
            if tid is not None:
                visible.add(tid.name if hasattr(tid, "name") else str(tid))
    scout.visible_structure_types = visible

    # Infer Terran from visible buildings when race is still Random/unknown.
    if scout.enemy_race is None and visible & _TERRAN_HINT_NAMES:
        scout.enemy_race = "Terran"

    # Wall: Terran only. Latch once True so FoW drop does not undo the switch.
    if scout.enemy_race == "Terran":
        if not scout.enemy_walled and _terrane_wall_heuristic(bot, visible):
            scout.enemy_walled = True
    elif scout.enemy_race in ("Zerg", "Protoss"):
        scout.enemy_walled = False

    # Expansion: latch once True (FoW must not clear FE → false roach switch).
    # Count *instances*, not unique type names — two NEXUS used to look like one
    # because ``visible`` is a set of type strings (L5 / Protoss FE bug).
    if not scout.enemy_expanded:
        enemy_th = 0
        if enemy_structures is not None:
            for s in list(enemy_structures):
                tid = getattr(s, "type_id", None)
                name = tid.name if tid is not None and hasattr(tid, "name") else str(tid)
                if str(name).upper() in _ENEMY_TOWNHALL_NAMES:
                    enemy_th += 1
        if enemy_th >= 2:
            scout.enemy_expanded = True
        else:
            # Main fogged but Nexus/CC visible on the natural → still FE.
            natural = enemy_natural_location(bot)
            if natural is not None and _enemy_townhall_near(
                bot, natural, radius=_NATURAL_TOWNHALL_RADIUS
            ):
                scout.enemy_expanded = True

    scout.enemy_ol_air_threat = _enemy_has_ol_air_threat(bot)
    scout.enemy_army_counts = _count_enemy_army(bot)
    if not scout.enemy_air and _enemy_has_air_presence(
        bot, visible, scout.enemy_army_counts
    ):
        scout.enemy_air = True
    if not scout.enemy_dark_templar and _enemy_has_dark_templar_presence(
        visible, scout.enemy_army_counts
    ):
        scout.enemy_dark_templar = True
    cloaked_n = _count_enemy_cloaked_units(bot, scout.enemy_army_counts)
    if cloaked_n > int(scout.enemy_cloaked_count or 0):
        scout.enemy_cloaked_count = int(cloaked_n)
    if not scout.enemy_cloak and (
        scout.enemy_dark_templar
        or cloaked_n > 0
        or _enemy_has_cloak_presence(visible, scout.enemy_army_counts, bot)
    ):
        scout.enemy_cloak = True
        # Peak at least 1 once latched (shrine / den with FoW units).
        if int(scout.enemy_cloaked_count or 0) < 1:
            scout.enemy_cloaked_count = 1
    if not scout.enemy_siege_tanks and _enemy_has_siege_tank_presence(
        scout.enemy_army_counts
    ):
        scout.enemy_siege_tanks = True
    # Spy Roach Warren → latch for immediate roach_transition (L30).
    if not scout.enemy_roach_warren and _visible_has_roach_warren(visible):
        scout.enemy_roach_warren = True
    own_lings = _count_own_lings(bot)
    drones_near_queen = _enemy_drones_near_queen(bot)
    if drones_near_queen and not scout.enemy_queen_drone_ball:
        if enemy_queen_drone_ball_forces_retreat(
            scout.enemy_army_counts,
            own_lings=own_lings,
            drones_near_queen=True,
        ):
            scout.enemy_queen_drone_ball = True
    # Latch once — FoW must not undo a tech switch mid-transition.
    # ZvZ: also latch when enemy Lings are roughly as many as ours (L27),
    # or Queen + nearby drones with too few Lings to trade (L29).
    if not scout.enemy_hard_defense and enemy_forces_ling_retreat(
        scout.enemy_army_counts,
        own_lings=own_lings,
        drones_near_queen=drones_near_queen or scout.enemy_queen_drone_ball,
    ):
        scout.enemy_hard_defense = True
    # Protoss 1-base: OL / army sees empty natural → contain switch.
    if not scout.enemy_natural_empty and _enemy_natural_scouted_empty(bot):
        scout.enemy_natural_empty = True
    return scout


_NATURAL_SCOUT_RADIUS = 12.0
_NATURAL_TOWNHALL_RADIUS = 10.0
_ENEMY_TOWNHALL_NAMES = frozenset(
    {
        "COMMANDCENTER",
        "ORBITALCOMMAND",
        "PLANETARYFORTRESS",
        "NEXUS",
        "HATCHERY",
        "LAIR",
        "HIVE",
    }
)


def _unit_near_point(unit: Any, point: Any, radius: float) -> bool:
    pos = getattr(unit, "position", None)
    if pos is None or point is None:
        return False
    try:
        return float(pos.distance_to(point)) <= float(radius)
    except Exception:
        return False


def _own_unit_scouts_natural(bot: Any, natural: Any, *, radius: float) -> bool:
    """True when any own Overlord / combat unit is near the natural."""
    for group_name in ("units", "workers"):
        group = getattr(bot, group_name, None)
        if group is None:
            continue
        try:
            iterable = list(group)
        except TypeError:
            continue
        for u in iterable:
            if _unit_near_point(u, natural, radius):
                return True
    return False


def _natural_is_visible(bot: Any, natural: Any) -> bool:
    is_visible = getattr(bot, "is_visible", None)
    if not callable(is_visible) or natural is None:
        return False
    try:
        return bool(is_visible(natural))
    except Exception:
        return False


def _enemy_townhall_near(bot: Any, point: Any, *, radius: float) -> bool:
    """True when a visible enemy townhall sits near ``point``."""
    structures = getattr(bot, "enemy_structures", None)
    if structures is None or point is None:
        return False
    try:
        iterable = list(structures)
    except TypeError:
        return False
    for s in iterable:
        tid = getattr(s, "type_id", None)
        name = tid.name if hasattr(tid, "name") else str(tid or "")
        if name.upper() not in _ENEMY_TOWNHALL_NAMES:
            if not bool(getattr(s, "is_townhall", False)):
                continue
        if _unit_near_point(s, point, radius):
            return True
    return False


def _enemy_natural_scouted_empty(bot: Any) -> bool:
    """
    True once we have vision / a scout at the enemy natural and no townhall
    is there. Used to latch ``enemy_natural_empty`` for the Protoss contain.
    """
    natural = enemy_natural_location(bot)
    if natural is None:
        return False
    scouted = _own_unit_scouts_natural(
        bot, natural, radius=_NATURAL_SCOUT_RADIUS
    ) or _natural_is_visible(bot, natural)
    if not scouted:
        return False
    if _enemy_townhall_near(bot, natural, radius=_NATURAL_TOWNHALL_RADIUS):
        return False
    return True


# ZvZ ling "roughly same count" peel / hard-defense (L27).
# Need a real wave on both sides; slack of 2 so 10-vs-8 still peels.
_LING_PARITY_MIN_OWN = 4
_LING_PARITY_MIN_ENEMY = 4
_LING_PARITY_SLACK = 2

# Queen + pulled drones needs ~10–12 Lings; below that → run-by (L29).
_QUEEN_DRONE_MIN_OWN_LINGS = 12
_QUEEN_DRONE_NEAR_RADIUS = 12.0


def _enemy_zergling_count(counts: Mapping[str, int]) -> int:
    return int(counts.get("ZERGLING", 0)) + int(counts.get("ZERGLINGBURROWED", 0))


def _visible_has_roach_warren(visible: Set[str]) -> bool:
    """True when ``ROACHWARREN`` appears in the visible structure type set."""
    for name in visible:
        if str(name).upper() == "ROACHWARREN":
            return True
    return False


def _enemy_drones_near_queen(bot: Any) -> bool:
    """
    True when a visible Queen has at least one Drone within pull-fight range.

    Used for L29: Queen + drones is a different fight than an idle Queen.
    """
    queens: List[Any] = []
    drones: List[Any] = []
    for group_name in ("enemy_units",):
        group = getattr(bot, group_name, None)
        if group is None:
            continue
        try:
            units = list(group)
        except TypeError:
            continue
        for u in units:
            name = (_unit_type_name(u) or "").upper()
            if name == "QUEEN":
                queens.append(u)
            elif name == "DRONE":
                drones.append(u)
    if not queens or not drones:
        return False
    for q in queens:
        qp = getattr(q, "position", None)
        if qp is None:
            continue
        for d in drones:
            dp = getattr(d, "position", None)
            if dp is None:
                continue
            try:
                if float(dp.distance_to(qp)) <= _QUEEN_DRONE_NEAR_RADIUS:
                    return True
            except (TypeError, ValueError):
                continue
    return False


def enemy_ling_parity_forces_retreat(
    counts: Mapping[str, int],
    *,
    own_lings: int,
) -> bool:
    """
    True when enemy Zerglings are roughly as many as ours (L27).

    Not exact equality — fires when ``enemy >= max(4, own - 2)`` and we
    already have a small wave (≥4). Equal-or-more enemy lings always peel;
    slightly fewer (within slack) still count as "about the same".
    """
    own = int(own_lings or 0)
    if own < _LING_PARITY_MIN_OWN:
        return False
    enemy = _enemy_zergling_count(counts)
    if enemy < _LING_PARITY_MIN_ENEMY:
        return False
    return enemy >= max(_LING_PARITY_MIN_ENEMY, own - _LING_PARITY_SLACK)


def enemy_queen_drone_ball_forces_retreat(
    counts: Mapping[str, int],
    *,
    own_lings: int,
    drones_near_queen: bool = False,
) -> bool:
    """
    True when a Queen has drones nearby and we have too few Lings (L29).

    Killing a Queen that pulled drones needs ~10–12 Lings; with a smaller
    wave, peel to run-by instead of feeding the mineral-line fight.
    """
    if not drones_near_queen:
        return False
    if int(counts.get("QUEEN", 0)) < 1:
        return False
    return int(own_lings or 0) < _QUEEN_DRONE_MIN_OWN_LINGS


def enemy_forces_ling_retreat(
    counts: Mapping[str, int],
    *,
    own_lings: int = 0,
    drones_near_queen: bool = False,
) -> bool:
    """
    True when visible enemy units force the ling wave off workers.

    Matches the combat peel + tech-switch contract: any Zealot / Adept, a
    small Marine ball, the **first Roach** (L30 — Roach Warren alone is
    eco-switch only), other hard counters, **ZvZ ling parity** (enemy Lings
    roughly as many as ours — L27), or a **Queen + nearby drones** with
    fewer than ~12 own Lings (L29). Used by the army planner (tip / run-by
    split) and as ``enemy_hard_defense``.
    """
    if not counts:
        return False
    if int(counts.get("ZEALOT", 0)) >= 1:
        return True
    if int(counts.get("ADEPT", 0)) >= 1:
        return True
    if int(counts.get("MARINE", 0)) >= 3:
        return True
    # First Roach peels (L30): warren alone is eco-switch only — do not
    # require 2 Roaches or the pack keeps diving into the first pair.
    if int(counts.get("ROACH", 0)) >= 1:
        return True
    if int(counts.get("STALKER", 0)) >= 2:
        return True
    if int(counts.get("RAVAGER", 0)) >= 1:
        return True
    if int(counts.get("MARAUDER", 0)) >= 2:
        return True
    tank = int(counts.get("SIEGETANK", 0)) + int(counts.get("SIEGETANKSIEGED", 0))
    if tank >= 1:
        return True
    if enemy_ling_parity_forces_retreat(counts, own_lings=own_lings):
        return True
    if enemy_queen_drone_ball_forces_retreat(
        counts,
        own_lings=own_lings,
        drones_near_queen=drones_near_queen,
    ):
        return True
    return False


def _enemy_hard_defense_visible(
    counts: Mapping[str, int],
    *,
    own_lings: int = 0,
    drones_near_queen: bool = False,
) -> bool:
    """Latch alias — see :func:`enemy_forces_ling_retreat`."""
    return enemy_forces_ling_retreat(
        counts,
        own_lings=own_lings,
        drones_near_queen=drones_near_queen,
    )


def _count_own_lings(bot: Any) -> int:
    """Ready Zerglings on our side (for ZvZ parity hard-defense)."""
    units = getattr(bot, "units", None)
    if units is None:
        return 0
    try:
        items = list(units)
    except TypeError:
        return 0
    n = 0
    for u in items:
        name = getattr(getattr(u, "type_id", None), "name", None) or str(
            getattr(u, "type_id", "")
        )
        key = str(name).upper()
        if key in ("ZERGLING", "ZERGLINGBURROWED"):
            n += 1
    return n


_SCOUT_IGNORE_ENEMY = frozenset(
    {
        "SCV",
        "PROBE",
        "DRONE",
        "MULE",
        "LARVA",
        "EGG",
        "OVERLORD",
        "OVERSEER",
        "BROODLING",
        "LOCUSTMP",
        "LOCUSTMPFLYING",
        "INTERCEPTOR",
        "AUTOTURRET",
        "KD8CHARGE",
    }
)


def _count_enemy_army(bot: Any) -> Dict[str, int]:
    """Headcount visible enemy combat units (and bunkers) for compose."""
    counts: Dict[str, int] = {}
    for group_name in ("enemy_units", "enemy_structures"):
        group = getattr(bot, group_name, None)
        if group is None:
            continue
        try:
            units = list(group)
        except TypeError:
            continue
        for u in units:
            name = _unit_type_name(u)
            if not name or name in _SCOUT_IGNORE_ENEMY:
                continue
            if group_name == "enemy_structures":
                # Only unit-like defenses matter for army matchup.
                if name not in {
                    "BUNKER",
                    "SPINECRAWLER",
                    "SPORECRAWLER",
                    "PHOTONCANNON",
                    "SHIELDBATTERY",
                }:
                    continue
            counts[name] = int(counts.get(name, 0)) + 1
    return counts


def _unit_type_name(unit: Any) -> Optional[str]:
    tid = getattr(unit, "type_id", None)
    if tid is None:
        return None
    return tid.name if hasattr(tid, "name") else str(tid)


def _enemy_has_ol_air_threat(bot: Any) -> bool:
    """True when a visible enemy air unit can shoot Overlords."""
    for group_name in ("enemy_units", "enemy_structures"):
        group = getattr(bot, group_name, None)
        if group is None:
            continue
        try:
            units = list(group)
        except TypeError:
            continue
        for u in units:
            name = _unit_type_name(u)
            if name is not None and name in _OL_AIR_THREAT_NAMES:
                return True
    return False


def _enemy_has_air_presence(
    bot: Any,
    visible_structures: Set[str],
    enemy_army_counts: Mapping[str, int],
) -> bool:
    """
    True when the opponent has air combat/harass or air production tech.

    Sticky latch on the scout blackboard — any race (T/Z/P).
    """
    if visible_structures & _ENEMY_AIR_TECH_STRUCTURES:
        return True
    for name, n in (enemy_army_counts or {}).items():
        if int(n or 0) > 0 and str(name).upper() in _ENEMY_AIR_UNIT_NAMES:
            return True
    for group_name in ("enemy_units", "enemy_structures"):
        group = getattr(bot, group_name, None)
        if group is None:
            continue
        try:
            units = list(group)
        except TypeError:
            continue
        for u in units:
            name = _unit_type_name(u)
            if name is None:
                continue
            if name in _ENEMY_AIR_UNIT_NAMES or name in _ENEMY_AIR_TECH_STRUCTURES:
                return True
            if group_name == "enemy_units" and bool(
                getattr(u, "is_flying", False)
            ) and not bool(getattr(u, "is_structure", False)):
                # Generic flying combatant (covers renamed / campaign units).
                if name not in {"OVERLORD", "OBSERVER", "CHANGELING"}:
                    return True
    return False


_DARK_TEMPLAR_UNIT_NAMES = frozenset(
    {
        "DARKTEMPLAR",
        "DARKTEMPLARBURROWED",
    }
)
_DARK_TEMPLAR_TECH_STRUCTURES = frozenset({"DARKSHRINE"})

# Always-cloaked / detection-needed combat types (visible type id).
_ALWAYS_CLOAKED_UNIT_NAMES = frozenset(
    {
        "DARKTEMPLAR",
        "DARKTEMPLARBURROWED",
        "LURKER",
        "LURKERMP",
        "LURKERBURROWED",
        "LURKERMPBURROWED",
        "LURKEREGG",
        "LURKERMPEGG",
    }
)
# Tech that implies cloak / burrow detection is required (L43).
_CLOAK_TECH_STRUCTURES = frozenset(
    {
        "DARKSHRINE",
        "LURKERDEN",
        "LURKERDENMP",
        "GHOSTACADEMY",
    }
)

_SIEGE_TANK_UNIT_NAMES = frozenset({"SIEGETANK", "SIEGETANKSIEGED"})


def _enemy_has_dark_templar_presence(
    visible_structures: Set[str],
    enemy_army_counts: Mapping[str, int],
) -> bool:
    """True when Dark Templar or Dark Shrine is visible (L43 DT subset)."""
    if visible_structures & _DARK_TEMPLAR_TECH_STRUCTURES:
        return True
    for name, n in (enemy_army_counts or {}).items():
        if int(n or 0) > 0 and str(name).upper() in _DARK_TEMPLAR_UNIT_NAMES:
            return True
    return False


def _name_needs_detection(name: str) -> bool:
    key = str(name or "").upper()
    if key in _ALWAYS_CLOAKED_UNIT_NAMES:
        return True
    # Burrowed combat forms (RoachBurrowed, InfestorBurrowed, …).
    if key.endswith("BURROWED") and key not in _SCOUT_IGNORE_ENEMY:
        return True
    return False


def _unit_needs_detection(unit: Any) -> bool:
    """Live unit cloaked or burrowed (python-sc2 flags) or cloaked type id."""
    name = _unit_type_name(unit) or ""
    if _name_needs_detection(name):
        return True
    # Use ``is True`` so MagicMock auto-attrs do not fake cloak.
    if getattr(unit, "is_burrowed", False) is True:
        return True
    if getattr(unit, "is_cloaked", False) is True:
        return True
    if getattr(unit, "cloak", False) is True:
        return True
    return False


def _count_enemy_cloaked_units(
    bot: Any,
    enemy_army_counts: Mapping[str, int],
) -> int:
    """
    Visible cloaked / burrowed combatants for Overseer scaling (L43).

    Prefers live unit flags; falls back to army-count type names.
    """
    n = 0
    seen_tags: Set[int] = set()
    group = getattr(bot, "enemy_units", None)
    if group is not None:
        try:
            units = list(group)
        except TypeError:
            units = []
        for u in units:
            if not _unit_needs_detection(u):
                continue
            tag = getattr(u, "tag", None)
            if tag is not None:
                try:
                    tid = int(tag)
                except (TypeError, ValueError):
                    tid = None
                if tid is not None:
                    if tid in seen_tags:
                        continue
                    seen_tags.add(tid)
            n += 1
    if n > 0:
        return n
    # FoW / no live flags — count cloaked type names from the army snapshot.
    for name, count in (enemy_army_counts or {}).items():
        if int(count or 0) > 0 and _name_needs_detection(str(name)):
            n += int(count)
    return n


def _enemy_has_cloak_presence(
    visible_structures: Set[str],
    enemy_army_counts: Mapping[str, int],
    bot: Any,
) -> bool:
    """True when cloaked/burrowed units or cloak/burrow tech is visible (L43)."""
    if visible_structures & _CLOAK_TECH_STRUCTURES:
        return True
    if _count_enemy_cloaked_units(bot, enemy_army_counts) > 0:
        return True
    for name, count in (enemy_army_counts or {}).items():
        if int(count or 0) > 0 and _name_needs_detection(str(name)):
            return True
    return False


def _enemy_has_siege_tank_presence(
    enemy_army_counts: Mapping[str, int],
) -> bool:
    """True when a Siege Tank (mobile or sieged) is counted (L49 latch)."""
    for name, n in (enemy_army_counts or {}).items():
        if int(n or 0) > 0 and str(name).upper() in _SIEGE_TANK_UNIT_NAMES:
            return True
    return False


def _own_start_point(bot: Any):
    return _as_point2(getattr(bot, "start_location", None))


def _is_pathable(bot: Any, pos: Any) -> Optional[bool]:
    """
    Ground-pathable check. Returns None when no pathing grid is available
    (caller should skip unpathable-specific logic).
    """
    fn = getattr(bot, "is_pathable", None)
    if callable(fn):
        try:
            return bool(fn(pos))
        except Exception:
            pass
    grid = getattr(getattr(bot, "game_info", None), "pathing_grid", None)
    if grid is None:
        return None
    try:
        # Cell (i, j) spans [i, i+1); round() on x.5 cell centers is banker's
        # rounding and samples the neighbouring cell half the time.
        x = int(math.floor(float(pos.x)))
        y = int(math.floor(float(pos.y)))
        return bool(grid[(x, y)])
    except Exception:
        return None


def _grid_cell_center(x: float, y: float):
    from sc2.position import Point2

    return Point2((math.floor(float(x)) + 0.5, math.floor(float(y)) + 0.5))


def nearest_unpathable(
    bot: Any,
    center: Any,
    *,
    radii: Tuple[float, ...] = (4.0, 6.0, 8.0, 10.0, 12.0),
    samples: int = 16,
    min_dist: float = 0.0,
    max_dist: Optional[float] = None,
):
    """
    Closest non-pathable cell near ``center`` (cliff / rock perch for OLs).

    Prefers a **grid annulus** search (pathing is cell-based). ``min_dist``
    skips the expansion footprint so the Overlord does not park on the
    Hatch/CC tile itself.
    """
    from sc2.position import Point2

    center_p = _as_point2(center)
    if center_p is None:
        return None

    # Probe pathing availability on the center cell.
    center_cell = _grid_cell_center(center_p.x, center_p.y)
    pathable = _is_pathable(bot, center_cell)
    if pathable is None:
        return None  # no grid → cannot search
    if pathable is False and min_dist <= 0.0:
        return center_cell

    outer = float(max_dist) if max_dist is not None else float(max(radii))
    r_max = int(math.ceil(outer))
    best: Optional[Tuple[float, Point2]] = None
    cx = int(math.floor(float(center_p.x)))
    cy = int(math.floor(float(center_p.y)))
    for dx in range(-r_max, r_max + 1):
        for dy in range(-r_max, r_max + 1):
            d = math.hypot(float(dx), float(dy))
            if d + 1e-6 < min_dist or d - 1e-6 > outer:
                continue
            cand = Point2((cx + dx + 0.5, cy + dy + 0.5))
            if _is_pathable(bot, cand) is not False:
                continue
            # Distance from true center (not just integer offset).
            real_d = float(cand.distance_to(center_p))
            if real_d + 1e-6 < min_dist:
                continue
            if best is None or real_d < best[0]:
                best = (real_d, cand)
    if best is not None:
        return best[1]

    # Fallback: sparse polar ring (older callers / odd grids).
    for radius in radii:
        if radius + 1e-6 < min_dist:
            continue
        for i in range(samples):
            ang = (2.0 * math.pi * i) / samples
            raw = Point2(
                (
                    center_p.x + radius * math.cos(ang),
                    center_p.y + radius * math.sin(ang),
                )
            )
            cand = _grid_cell_center(raw.x, raw.y)
            if _is_pathable(bot, cand) is not False:
                continue
            d = float(cand.distance_to(center_p))
            if d + 1e-6 < min_dist:
                continue
            if best is None or d < best[0]:
                best = (d, cand)
        if best is not None:
            return best[1]
    return None


def _air_attack_range(unit: Any) -> float:
    """Weapon range vs air, or 0 if the unit cannot shoot air."""
    raw = getattr(unit, "air_range", None)
    try:
        if raw is not None and float(raw) > 0.0:
            return float(raw)
    except (TypeError, ValueError):
        pass
    name = _unit_type_name(unit)
    if name is None:
        return 0.0
    return float(_GROUND_AA_RANGE_FALLBACK.get(name, 0.0))


def _iter_enemy_combatants(bot: Any) -> List[Any]:
    out: List[Any] = []
    for group_name in ("enemy_units", "enemy_structures"):
        group = getattr(bot, group_name, None)
        if group is None:
            continue
        try:
            out.extend(list(group))
        except TypeError:
            continue
    return out


def ground_aa_threats_near(
    bot: Any,
    pos: Any,
    *,
    detect_radius: float = OL_GROUND_AA_DETECT,
) -> List[Tuple[Any, float, float]]:
    """
    Visible ground / static AA near ``pos``.

    Returns list of ``(unit, air_range, distance)``. Flying AA is ignored here
    (global Overlord air-retreat handles Vikings / Phoenix / Mutas).
    """
    center = _as_point2(pos)
    if center is None:
        return []
    threats: List[Tuple[Any, float, float]] = []
    for u in _iter_enemy_combatants(bot):
        # Air units → separate retreat policy.
        if bool(getattr(u, "is_flying", False)) and not bool(
            getattr(u, "is_structure", False)
        ):
            continue
        air_r = _air_attack_range(u)
        if air_r <= 0.0:
            continue
        up = _as_point2(getattr(u, "position", None)) or _as_point2(u)
        if up is None:
            continue
        dist = float(center.distance_to(up))
        if dist <= detect_radius + air_r:
            threats.append((u, air_r, dist))
    return threats


def aa_threats_near(
    bot: Any,
    pos: Any,
    *,
    detect_radius: float = _OVERSEER_AA_DETECT,
    hostiles: Optional[Sequence[Any]] = None,
) -> List[Tuple[Any, float, float]]:
    """
    Any enemy (ground or air) that can shoot air near ``pos`` (L43 Overseers).

    Returns ``(unit, air_range, distance)``.
    """
    center = _as_point2(pos)
    if center is None:
        return []
    pool = list(hostiles) if hostiles is not None else _iter_enemy_combatants(bot)
    threats: List[Tuple[Any, float, float]] = []
    for u in pool:
        air_r = _air_attack_range(u)
        if air_r <= 0.0:
            continue
        up = _as_point2(getattr(u, "position", None)) or _as_point2(u)
        if up is None:
            continue
        dist = float(center.distance_to(up))
        if dist <= float(detect_radius) + air_r:
            threats.append((u, air_r, dist))
    return threats


def overseer_army_follow_point(
    army_center: Point2,
    *,
    home: Optional[Point2] = None,
    hostiles: Sequence[Any] = (),
    follow_radius: float = _OVERSEER_ARMY_FOLLOW_RADIUS,
    behind: float = _OVERSEER_ARMY_BEHIND,
    margin: float = _OVERSEER_AA_MARGIN,
) -> Point2:
    """
    L43: park with the army, slightly behind toward home, outside AA range.

    Samples a small ring around the follow anchor; prefers the point closest
    to the army that clears every AA weapon + ``margin``. Falls back to the
    behind-army anchor when no AA is nearby or no safe sample exists.
    """
    from sc2.position import Point2 as _P2

    if not isinstance(army_center, _P2):
        army_center = _P2((float(army_center[0]), float(army_center[1])))
    anchor = army_center
    if isinstance(home, _P2):
        dx = float(home.x) - float(army_center.x)
        dy = float(home.y) - float(army_center.y)
        length = (dx * dx + dy * dy) ** 0.5
        if length > 1e-3:
            anchor = _P2(
                (
                    float(army_center.x) + dx / length * float(behind),
                    float(army_center.y) + dy / length * float(behind),
                )
            )

    threats: List[Tuple[Any, float, float]] = []
    for u in hostiles:
        air_r = _air_attack_range(u)
        if air_r <= 0.0:
            continue
        up = _as_point2(getattr(u, "position", None)) or _as_point2(u)
        if up is None:
            continue
        dist = float(anchor.distance_to(up))
        if dist <= float(_OVERSEER_AA_DETECT) + air_r:
            threats.append((u, air_r, dist))
    if not threats:
        return anchor

    best: Optional[Point2] = None
    best_key: Optional[Tuple[float, float]] = None
    # Prefer near army; among safe points, farthest from nearest AA.
    for radius in (2.0, 4.0, 6.0, 8.0, float(follow_radius)):
        for i in range(16):
            ang = (2.0 * math.pi * i) / 16.0
            cand = _P2(
                (
                    float(anchor.x) + radius * math.cos(ang),
                    float(anchor.y) + radius * math.sin(ang),
                )
            )
            if float(cand.distance_to(army_center)) > float(follow_radius) + 1e-6:
                continue
            if not _is_safe_from_threats(cand, threats, margin=float(margin)):
                continue
            threat_ds = []
            for u, _, _ in threats:
                up = _as_point2(getattr(u, "position", None)) or _as_point2(u)
                if up is not None:
                    threat_ds.append(float(cand.distance_to(up)))
            min_threat = min(threat_ds) if threat_ds else 0.0
            key = (float(cand.distance_to(army_center)), -min_threat)
            if best_key is None or key < best_key:
                best_key = key
                best = cand
        if best is not None:
            break
    if best is not None:
        return best

    # No safe ring sample — kite away from nearest AA past its range, then
    # clamp back toward the army so we do not abandon the pack.
    nearest = min(threats, key=lambda t: t[2])
    threat_u, air_r, _ = nearest
    threat_pos = _as_point2(getattr(threat_u, "position", None)) or _as_point2(
        threat_u
    )
    if threat_pos is None:
        return anchor
    dx = float(anchor.x) - float(threat_pos.x)
    dy = float(anchor.y) - float(threat_pos.y)
    length = (dx * dx + dy * dy) ** 0.5
    need = float(air_r) + float(margin) + 0.5
    if length < 1e-3:
        if isinstance(home, _P2):
            dx = float(home.x) - float(anchor.x)
            dy = float(home.y) - float(anchor.y)
            length = (dx * dx + dy * dy) ** 0.5
        if length < 1e-3:
            return anchor
    flee = _P2(
        (
            float(threat_pos.x) + dx / length * need,
            float(threat_pos.y) + dy / length * need,
        )
    )
    if float(flee.distance_to(army_center)) <= float(follow_radius):
        return flee
    fdx = float(flee.x) - float(army_center.x)
    fdy = float(flee.y) - float(army_center.y)
    fl = (fdx * fdx + fdy * fdy) ** 0.5
    if fl < 1e-3:
        return army_center
    return _P2(
        (
            float(army_center.x) + fdx / fl * float(follow_radius),
            float(army_center.y) + fdy / fl * float(follow_radius),
        )
    )


def _is_safe_from_threats(
    pos: Any,
    threats: Sequence[Tuple[Any, float, float]],
    *,
    margin: float,
) -> bool:
    p = _as_point2(pos)
    if p is None:
        return False
    for u, air_r, _ in threats:
        up = _as_point2(getattr(u, "position", None)) or _as_point2(u)
        if up is None:
            continue
        if float(p.distance_to(up)) < float(air_r) + float(margin):
            return False
    return True


def _is_high_ground_vs(bot: Any, cand: Any, origin: Any) -> bool:
    h = _terrain_height(bot, cand)
    base = _terrain_height(bot, origin)
    if h is None or base is None:
        return False
    return h > base + 0.5


def _is_safe_perch(bot: Any, cand: Any, origin: Any) -> bool:
    """Unpathable cliff/rock or clearly higher ground than ``origin``."""
    pathable = _is_pathable(bot, cand)
    if pathable is False:
        return True
    return _is_high_ground_vs(bot, cand, origin)


def overlord_under_ground_aa_fire(
    bot: Any,
    ol: Any,
    *,
    margin: float = OL_GROUND_AA_MARGIN,
) -> bool:
    """True when a ground AA unit can currently shoot this Overlord (+ margin)."""
    pos = _as_point2(getattr(ol, "position", None)) or _as_point2(ol)
    if pos is None:
        return False
    for _, air_r, dist in ground_aa_threats_near(bot, pos):
        if dist <= air_r + margin:
            return True
    return False


def overlord_evade_ground_aa(
    bot: Any,
    ol: Any,
    *,
    margin: float = OL_GROUND_AA_MARGIN,
):
    """
    Nearest unpathable / high-ground spot outside ground-AA range.

    Returns ``None`` when the Overlord is not under pressure. Prefer a safe
    cliff/HG perch close to the OL; fall back to fleeing directly away from
    the nearest threat by ``range + margin``.
    """
    from sc2.position import Point2

    pos = _as_point2(getattr(ol, "position", None)) or _as_point2(ol)
    if pos is None:
        return None

    threats = ground_aa_threats_near(bot, pos)
    if not threats:
        return None
    under_fire = any(dist <= air_r + margin for _, air_r, dist in threats)
    if not under_fire:
        return None

    # Building / mineral footprints are unpathable but sit on a base, not a cliff.
    blockers = _unit_blockers_near(bot, pos, 26.0)

    # Already safe on a perch → hold (caller will not re-issue scout moves).
    if (
        _is_safe_perch(bot, pos, pos)
        and not _blocker_hit(pos, blockers)
        and _is_safe_from_threats(pos, threats, margin=margin)
    ):
        return pos

    best: Optional[Tuple[Tuple[float, float], Point2]] = None
    # Prefer closer safe perches; among equals prefer further from threats.
    for radius in (4.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0, 24.0):
        for i in range(24):
            ang = (2.0 * math.pi * i) / 24.0
            cand = Point2(
                (pos.x + radius * math.cos(ang), pos.y + radius * math.sin(ang))
            )
            if not _is_safe_perch(bot, cand, pos):
                continue
            if _blocker_hit(cand, blockers):
                continue
            if not _is_safe_from_threats(cand, threats, margin=margin):
                continue
            threat_ds = []
            for u, _, _ in threats:
                up = _as_point2(getattr(u, "position", None)) or _as_point2(u)
                if up is not None:
                    threat_ds.append(float(cand.distance_to(up)))
            min_threat_d = min(threat_ds) if threat_ds else 0.0
            key = (float(cand.distance_to(pos)), -min_threat_d)
            if best is None or key < best[0]:
                best = (key, cand)
        if best is not None and radius >= 12.0:
            # Good enough local perch found.
            break

    if best is not None:
        return best[1]

    # No perch in sample — kite away from the closest threat past its range.
    nearest = min(threats, key=lambda t: t[2])
    threat_u, air_r, _ = nearest
    threat_pos = _as_point2(getattr(threat_u, "position", None)) or _as_point2(
        threat_u
    )
    if threat_pos is None or float(pos.distance_to(threat_pos)) < 1e-3:
        home = _own_start_point(bot)
        return home
    flee_dist = float(air_r) + float(margin) + 2.0
    # Move from threat through OL and beyond.
    return threat_pos.towards(pos, float(pos.distance_to(threat_pos)) + flee_dist)


def _enemy_race_name(bot: Any) -> Optional[str]:
    from sc2.data import Race

    race = getattr(bot, "enemy_race", None)
    if race == Race.Terran:
        return "Terran"
    if race == Race.Zerg:
        return "Zerg"
    if race == Race.Protoss:
        return "Protoss"
    if isinstance(race, str) and race in ("Terran", "Zerg", "Protoss"):
        return race
    return None


def _as_point2(obj: Any):
    from sc2.position import Point2

    if obj is None:
        return None
    if isinstance(obj, Point2):
        return obj
    if hasattr(obj, "x") and hasattr(obj, "y"):
        return Point2((float(obj.x), float(obj.y)))
    if hasattr(obj, "__getitem__"):
        try:
            return Point2((float(obj[0]), float(obj[1])))
        except (TypeError, ValueError, IndexError):
            return None
    return None


def _enemy_start_point(bot: Any):
    enemy_locs = getattr(bot, "enemy_start_locations", None) or []
    if not enemy_locs:
        return None
    return _as_point2(enemy_locs[0])


def _expansion_points(bot: Any) -> List[Any]:
    from sc2.position import Point2

    out: List[Point2] = []
    raw = getattr(bot, "expansion_locations_list", None)
    if raw:
        try:
            for loc in list(raw):
                p = _as_point2(loc)
                if p is not None:
                    out.append(p)
        except TypeError:
            pass
    if out:
        return out
    raw_dict = getattr(bot, "expansion_locations", None)
    if isinstance(raw_dict, dict):
        for loc in raw_dict.keys():
            p = _as_point2(loc)
            if p is not None:
                out.append(p)
    return out


def _enemy_main_ramp(bot: Any) -> Any:
    """Map ramp closest to the enemy main (or None)."""
    enemy_start = _enemy_start_point(bot)
    if enemy_start is None:
        return None
    game_info = getattr(bot, "game_info", None)
    ramps = getattr(game_info, "map_ramps", None) if game_info is not None else None
    if not ramps:
        return None

    def _ramp_key(ramp: Any) -> float:
        for attr in ("top_center", "bottom_center"):
            pt = getattr(ramp, attr, None)
            if pt is not None:
                return float(pt.distance_to(enemy_start))
        return float("inf")

    return min(ramps, key=_ramp_key)


def _enemy_main_ramp_anchor(bot: Any):
    """
    Top of the ramp closest to the enemy main.

    Prefer ``top_center``; fall back to ``barracks_in_middle`` / ``bottom_center``.
    Returns None when map ramp data or enemy start is missing.
    """
    ramp = _enemy_main_ramp(bot)
    if ramp is not None:
        for attr in ("top_center", "barracks_in_middle", "bottom_center"):
            pt = _as_point2(getattr(ramp, attr, None))
            if pt is not None:
                return pt
    return _enemy_start_point(bot)


def enemy_natural_location(bot: Any):
    """
    Likely enemy natural expansion (past their main ramp), or None.

    Mirrors own-natural selection: free expansions outside the enemy main,
    closest to the enemy main-ramp bottom.
    """
    enemy_main = _enemy_start_point(bot)
    if enemy_main is None:
        return None

    free = []
    for cand in _expansion_points(bot):
        if float(cand.distance_to(enemy_main)) < 15.0:
            continue  # skip the main itself
        free.append(cand)
    if not free:
        return None

    ramp = _enemy_main_ramp(bot)
    ramp_bottom = _as_point2(getattr(ramp, "bottom_center", None)) if ramp else None
    if ramp_bottom is not None:
        return min(
            free,
            key=lambda p: (
                0
                if float(p.distance_to(enemy_main))
                >= float(ramp_bottom.distance_to(enemy_main)) - 1.0
                else 1,
                float(p.distance_to(ramp_bottom)),
                float(p.distance_to(enemy_main)),
            ),
        )
    return min(free, key=lambda p: float(p.distance_to(enemy_main)))


def enemy_third_location(bot: Any):
    """
    Likely enemy third (next expansion after their natural), or None.

    Used as ling run-by staging: tip watches the natural, rest sits on the
    third so they can dive workers when the enemy army moves out.
    """
    enemy_main = _enemy_start_point(bot)
    if enemy_main is None:
        return None
    natural = enemy_natural_location(bot)
    free = []
    for cand in _expansion_points(bot):
        if float(cand.distance_to(enemy_main)) < 15.0:
            continue
        if natural is not None and float(cand.distance_to(natural)) < 10.0:
            continue
        free.append(cand)
    if not free:
        return natural
    if natural is not None:
        return min(
            free,
            key=lambda p: (
                float(p.distance_to(natural)),
                float(p.distance_to(enemy_main)),
            ),
        )
    # No natural estimate — second-closest site to the main.
    ranked = sorted(free, key=lambda p: float(p.distance_to(enemy_main)))
    return ranked[0] if ranked else None


def _waypoint_key(pos: Any) -> Optional[Tuple[int, int]]:
    p = _as_point2(pos)
    if p is None:
        return None
    return (int(round(float(p.x))), int(round(float(p.y))))


def _own_base_points(bot: Any) -> List[Any]:
    """Own start + ready townhall positions (exclude from enemy search)."""
    from sc2.position import Point2

    out: List[Point2] = []
    own = _own_start_point(bot)
    if own is not None:
        out.append(own)
    ths = getattr(bot, "townhalls", None)
    if ths is not None:
        try:
            for th in list(ths):
                p = _as_point2(getattr(th, "position", None))
                if p is not None:
                    out.append(p)
        except TypeError:
            pass
    return out


def _is_enemy_townhall_unit(unit: Any) -> bool:
    from sc2.ids.unit_typeid import UnitTypeId

    tid = getattr(unit, "type_id", None)
    return tid in {
        UnitTypeId.COMMANDCENTER,
        UnitTypeId.COMMANDCENTERFLYING,
        UnitTypeId.ORBITALCOMMAND,
        UnitTypeId.ORBITALCOMMANDFLYING,
        UnitTypeId.PLANETARYFORTRESS,
        UnitTypeId.NEXUS,
        UnitTypeId.HATCHERY,
        UnitTypeId.LAIR,
        UnitTypeId.HIVE,
    }


def enemy_townhalls_near(
    enemies: Sequence[Any],
    center: Any,
    *,
    radius: float = _ENEMY_MAIN_CLEAR_RADIUS,
) -> List[Any]:
    """Visible enemy townhalls within ``radius`` of ``center``."""
    c = _as_point2(center)
    if c is None:
        return []
    out: List[Any] = []
    for e in enemies:
        if not _is_enemy_townhall_unit(e):
            continue
        pos = _as_point2(getattr(e, "position", None))
        if pos is None:
            continue
        if float(pos.distance_to(c)) <= radius:
            out.append(e)
    return out


def any_enemy_townhall_visible(enemies: Sequence[Any]) -> bool:
    return any(_is_enemy_townhall_unit(e) for e in enemies)


def should_latch_enemy_main_cleared(
    bot: Any,
    enemies: Sequence[Any],
    *,
    pack: Sequence[Any] = (),
    attack_peak_ready: int = 0,
    already: bool = False,
) -> bool:
    """
    True once the enemy main townhall is gone **and** the pack confirmed it.

    Latched for the rest of the game so the army searches hidden expansions.

    Requires: no townhall near enemy start, **and** a pack unit is close
    enough to *see* that start (``_PACK_NEAR_ENEMY_MAIN``). Fog + a tip sitting
    20+ tiles out must **not** latch — that mopped expos while the main Nexus
    still stood. ``attack_peak_ready`` is API-compat only (unused).
    """
    if already:
        return True
    enemy_main = _enemy_start_point(bot)
    if enemy_main is None:
        return False
    if enemy_townhalls_near(enemies, enemy_main):
        return False
    # Any *other* visible enemy townhall means the main may still stand in
    # fog — do not latch mop-up until we have eyes on the empty main itself.
    if any_enemy_townhall_visible(enemies):
        return False
    # Confirmed: army reached the empty main site (vision range).
    for u in pack:
        pos = _as_point2(getattr(u, "position", None))
        if pos is not None and float(pos.distance_to(enemy_main)) <= _PACK_NEAR_ENEMY_MAIN:
            return True
    _ = attack_peak_ready  # API compat; do not fog-latch on peak alone.
    return False


def _enemy_expansion_candidates(bot: Any) -> List[Any]:
    """
    Enemy pads to mop (skips own bases; **includes** enemy main — L23).

    The main stays in the cycle so a rebuild / floating building there is
    found on later passes; natural is still sorted first by the search queue.
    """
    from sc2.position import Point2

    enemy_main = _enemy_start_point(bot)
    if enemy_main is None:
        return []
    own_bases = _own_base_points(bot)
    candidates: List[Point2] = []
    for cand in _expansion_points(bot):
        if any(
            float(cand.distance_to(ob)) < _OWN_BASE_EXCLUDE_RADIUS for ob in own_bases
        ):
            continue
        candidates.append(cand)
    # expansion_locations_list sometimes omits a start — keep main searchable.
    if not any(float(c.distance_to(enemy_main)) < 15.0 for c in candidates):
        if not any(
            float(enemy_main.distance_to(ob)) < _OWN_BASE_EXCLUDE_RADIUS
            for ob in own_bases
        ):
            candidates.append(enemy_main)
    return candidates


# Parallel mop search (L23): split the army across pads for faster cleanup.
_MOP_MAX_GROUPS = 3
_MOP_MIN_UNITS_PER_GROUP = 4


def mop_search_group_count(n_units: int, n_waypoints: int = 99) -> int:
    """How many mop search groups to run (1–3) given army size and pads left."""
    n = int(n_units or 0)
    w = max(1, int(n_waypoints or 1))
    if n < _MOP_MIN_UNITS_PER_GROUP * 2:
        return 1
    by_size = min(_MOP_MAX_GROUPS, n // _MOP_MIN_UNITS_PER_GROUP)
    return max(1, min(by_size, w))


def assign_mop_search_groups(
    pack: Sequence[Any],
    waypoints: Sequence[Any],
    *,
    sticky_tags: Optional[Sequence[Set[int]]] = None,
) -> List[Tuple[List[Any], Any]]:
    """
    Split ``pack`` across up to 3 distinct mop waypoints (L23).

    Sticky tag sets keep units on the same search wing across frames.
    Returns ``[(units, waypoint), ...]`` (empty waypoints dropped).
    """
    pts = [p for p in waypoints if p is not None]
    if not pack or not pts:
        return []
    n_groups = mop_search_group_count(len(pack), len(pts))
    pts = list(pts[:n_groups])
    n_groups = len(pts)

    sticky: List[Set[int]] = []
    if sticky_tags is not None:
        sticky = [set(s or ()) for s in sticky_tags[:n_groups]]
    while len(sticky) < n_groups:
        sticky.append(set())

    groups: List[List[Any]] = [[] for _ in range(n_groups)]
    assigned: Set[int] = set()
    # Honor sticky membership first.
    for i, tags in enumerate(sticky):
        for u in pack:
            tag = getattr(u, "tag", None)
            if tag is None:
                continue
            tid = int(tag)
            if tid in tags and tid not in assigned:
                groups[i].append(u)
                assigned.add(tid)

    # Fill remaining units round-robin onto the smallest groups.
    leftovers = [
        u
        for u in pack
        if getattr(u, "tag", None) is None
        or int(u.tag) not in assigned
    ]
    for u in leftovers:
        sizes = [len(g) for g in groups]
        groups[sizes.index(min(sizes))].append(u)

    out: List[Tuple[List[Any], Any]] = []
    for i, wp in enumerate(pts):
        if groups[i]:
            out.append((groups[i], wp))
    return out


def inter_expansion_search_waypoints(
    expansions: Sequence[Any],
    *,
    toward: Any = None,
) -> List[Any]:
    """
    Midpoints between expansion pads (L23).

    Used after every enemy expansion has been checked empty — catches hidden
    proxies / floating buildings parked between bases.
    """
    from sc2.position import Point2

    pts: List[Point2] = []
    for p in expansions:
        pt = _as_point2(p)
        if pt is not None:
            pts.append(pt)
    if len(pts) < 2:
        return []

    mids: List[Point2] = []
    seen: Set[Tuple[int, int]] = set()
    for i, a in enumerate(pts):
        for b in pts[i + 1 :]:
            if float(a.distance_to(b)) < _MIN_INTER_EXPANSION_SPAN:
                continue
            mid = Point2(
                ((float(a.x) + float(b.x)) * 0.5, (float(a.y) + float(b.y)) * 0.5)
            )
            key = _waypoint_key(mid)
            if key is None or key in seen:
                continue
            # Drop midpoints that land on an expansion pad itself.
            if any(float(mid.distance_to(p)) < 8.0 for p in pts):
                continue
            seen.add(key)
            mids.append(mid)

    ref = _as_point2(toward)
    if ref is not None:
        mids.sort(key=lambda p: float(p.distance_to(ref)))
    return mids


def hidden_base_search_waypoints(
    bot: Any,
    *,
    toward: Any = None,
    checked: Optional[Set[Tuple[int, int]]] = None,
    reserved: Optional[Set[Tuple[int, int]]] = None,
) -> List[Any]:
    """
    Sweep queue after townhalls fall / mop latch (L22 latch / L23).

    Order:
    1. Unchecked enemy expansions **including the enemy main** (natural first,
       then nearest to ``toward``) — main stays in the loop for rebuilds.
    2. Once every expansion was checked empty — unchecked **midpoints between
       expansions** (proxies / floaters parked off-pad).
    3. Everything checked — clear the checked set conceptually by re-sweeping
       expansions (keep hunting until the game ends).

    ``reserved`` keys are skipped for *assignment* (other mop wings already
    heading there) but are not marked checked.
    """
    from sc2.position import Point2

    enemy_main = _enemy_start_point(bot)
    if enemy_main is None:
        return []

    candidates = _enemy_expansion_candidates(bot)
    if not candidates:
        return []

    ref = _as_point2(toward) or enemy_main
    natural = enemy_natural_location(bot)
    natural_key = _waypoint_key(natural) if natural is not None else None
    main_key = _waypoint_key(enemy_main)

    def _sort_key(p: Point2) -> Tuple[int, float]:
        key = _waypoint_key(p)
        # Natural first, then other expos, enemy main last among pads so a
        # just-cleared main is not the immediate next hop (still in cycle).
        if natural_key is not None and key == natural_key:
            band = 0
        elif main_key is not None and key == main_key:
            band = 2
        else:
            band = 1
        return (band, float(p.distance_to(ref)))

    candidates.sort(key=_sort_key)

    checked = checked or set()
    reserved = reserved or set()
    skip = checked | reserved

    def _free(seq: Sequence[Any]) -> List[Any]:
        return [p for p in seq if (_waypoint_key(p) or (-1, -1)) not in skip]

    unchecked = _free(candidates)
    if unchecked:
        return unchecked

    # All expansions sighted empty — walk the gaps between them (L23).
    mids = inter_expansion_search_waypoints(candidates, toward=toward)
    unchecked_mids = _free(mids)
    if unchecked_mids:
        return unchecked_mids

    # Full cycle done — clear and restart so we never sit on the last pad
    # forever (re-picking the same farthest site after every arrival).
    checked.clear()
    return list(candidates)


def mark_waypoint_checked(
    checked: Set[Tuple[int, int]],
    pos: Any,
) -> None:
    key = _waypoint_key(pos)
    if key is not None:
        checked.add(key)


def pack_reached_waypoint(
    pack: Sequence[Any],
    waypoint: Any,
    *,
    radius: float = _EXPANSION_CHECK_RADIUS,
) -> bool:
    """
    True once *any* pack unit is within ``radius`` of ``waypoint``.

    Tip vision is enough to clear an empty pad — requiring the whole-pack
    centroid used to strand mop forever when the ball was stretched (L23).
    """
    wp = _as_point2(waypoint)
    if wp is None or not pack:
        return False
    for u in pack:
        pos = _as_point2(getattr(u, "position", None))
        if pos is not None and float(pos.distance_to(wp)) <= radius:
            return True
    return False


def _terrain_height(bot: Any, pos: Any) -> Optional[float]:
    fn = getattr(bot, "get_terrain_height", None)
    if callable(fn):
        try:
            return float(fn(pos))
        except Exception:
            pass
    grid = getattr(getattr(bot, "game_info", None), "terrain_height", None)
    if grid is None:
        return None
    try:
        return float(grid[pos])
    except Exception:
        return None


# The live pathing grid marks the townhall footprint (~2.5), mineral fields
# (~6–8 from the townhall) and geysers as unpathable. Those cells are ON the
# expansion, where the Overlord gets sniped — the perch must clear all of them.
NATURAL_PERCH_MIN_DIST = 9.0
_NATURAL_PERCH_MAX_DIST = 18.0
_NATURAL_PERCH_WIDE_DIST = 32.0
# Never perch inside Adept / Stalker / Queen reach of the enemy *main*.
# Nearest-ring cliffs on the main-facing side of the natural used to win and
# die instantly (Torches Protoss Rush first-OL).
NATURAL_PERCH_MAIN_MIN_DIST = 22.0
# Ramp side walls are unpathable too — never park on the main↔natural ramp.
_NATURAL_PERCH_RAMP_CLEARANCE = 6.0
# Re-search interval when only the soft (pathable) fallback was found.
_NATURAL_PERCH_FALLBACK_RETRY_LOOPS = 224

_STRUCTURE_BLOCKER_PAD = 0.75
# Unpathable cells around resource patches extend past the footprint; a perch
# hugging the mineral line is still over the expansion.
_RESOURCE_BLOCKER_PAD = 2.0
_MINERAL_BLOCKER_RADIUS = 1.0
_GEYSER_BLOCKER_RADIUS = 1.5
_STRUCTURE_BLOCKER_RADIUS = 2.5
# (bot attribute, default footprint radius, pad)
_BLOCKER_GROUPS: Tuple[Tuple[str, float, float], ...] = (
    ("mineral_field", _MINERAL_BLOCKER_RADIUS, _RESOURCE_BLOCKER_PAD),
    ("vespene_geyser", _GEYSER_BLOCKER_RADIUS, _RESOURCE_BLOCKER_PAD),
    ("destructables", _STRUCTURE_BLOCKER_RADIUS, _STRUCTURE_BLOCKER_PAD),
    ("enemy_structures", _STRUCTURE_BLOCKER_RADIUS, _STRUCTURE_BLOCKER_PAD),
    ("structures", _STRUCTURE_BLOCKER_RADIUS, _STRUCTURE_BLOCKER_PAD),
)


def _unit_blockers_near(bot: Any, center: Any, reach: float) -> List[Tuple[Any, float]]:
    """
    ``(position, radius)`` of minerals / geysers / rocks / buildings near ``center``.

    Their footprints are unpathable in the live grid but are not terrain:
    hovering above them means hovering above the expansion itself.
    """
    c = _as_point2(center)
    if c is None:
        return []
    out: List[Tuple[Any, float]] = []
    for group_name, default_r, pad in _BLOCKER_GROUPS:
        group = getattr(bot, group_name, None)
        if group is None:
            continue
        try:
            units = list(group)
        except TypeError:
            continue
        for u in units:
            up = _as_point2(getattr(u, "position", None))
            if up is None:
                continue
            r = default_r
            fp = getattr(u, "footprint_radius", None)
            if isinstance(fp, (int, float)) and float(fp) > r:
                r = float(fp)
            r += pad
            try:
                if float(up.distance_to(c)) > float(reach) + r:
                    continue
            except Exception:
                continue
            out.append((up, r))
    return out


def _blocker_hit(cell: Any, blockers: Sequence[Tuple[Any, float]]) -> bool:
    for pos, r in blockers:
        if float(cell.distance_to(pos)) <= r:
            return True
    return False


def _in_playable_area(bot: Any, pos: Any) -> bool:
    """False only when the map's playable rect is known and ``pos`` is outside it."""
    area = getattr(getattr(bot, "game_info", None), "playable_area", None)
    if area is None:
        return True
    try:
        x0, y0 = float(area.x), float(area.y)
        return (
            x0 <= float(pos.x) <= x0 + float(area.width)
            and y0 <= float(pos.y) <= y0 + float(area.height)
        )
    except Exception:
        return True


def _enemy_ramp_points(bot: Any) -> List[Any]:
    ramp = _enemy_main_ramp(bot)
    if ramp is None:
        return []
    pts: List[Any] = []
    for attr in ("top_center", "bottom_center"):
        p = _as_point2(getattr(ramp, attr, None))
        if p is not None:
            pts.append(p)
    return pts


def is_safe_natural_perch(bot: Any, perch: Any, natural: Any) -> bool:
    """
    True when ``perch`` is terrain-unpathable, clear of the expansion
    (townhall / minerals / geysers / buildings), off the enemy main ramp,
    and far enough from the enemy main that ground AA cannot snipe it.
    """
    p = _as_point2(perch)
    n = _as_point2(natural)
    if p is None or n is None:
        return False
    if float(p.distance_to(n)) + 1e-6 < NATURAL_PERCH_MIN_DIST:
        return False
    enemy_main = _enemy_start_point(bot)
    if (
        enemy_main is not None
        and float(p.distance_to(enemy_main)) + 1e-6 < NATURAL_PERCH_MAIN_MIN_DIST
    ):
        return False
    if _is_pathable(bot, p) is not False:
        return False
    if not _in_playable_area(bot, p):
        return False
    if _blocker_hit(p, _unit_blockers_near(bot, p, 0.0)):
        return False
    for rp in _enemy_ramp_points(bot):
        if float(p.distance_to(rp)) < _NATURAL_PERCH_RAMP_CLEARANCE:
            return False
    return True


def _search_natural_perch(
    bot: Any,
    natural: Any,
    *,
    max_dist: float,
    enemy_main: Any,
    blockers: Sequence[Tuple[Any, float]],
    ramp_points: Sequence[Any],
):
    """
    Closest terrain-unpathable cell in ``[NATURAL_PERCH_MIN_DIST, max_dist]``
    that also clears ``NATURAL_PERCH_MAIN_MIN_DIST`` from the enemy main.
    """
    from sc2.position import Point2

    r_max = int(math.ceil(max_dist))
    cx = int(math.floor(float(natural.x)))
    cy = int(math.floor(float(natural.y)))
    best: Optional[Tuple[Tuple[float, float, float], Any]] = None
    for dx in range(-r_max, r_max + 1):
        for dy in range(-r_max, r_max + 1):
            cand = Point2((cx + dx + 0.5, cy + dy + 0.5))
            d = float(cand.distance_to(natural))
            if d + 1e-6 < NATURAL_PERCH_MIN_DIST or d - 1e-6 > max_dist:
                continue
            if enemy_main is not None:
                d_main = float(cand.distance_to(enemy_main))
                if d_main + 1e-6 < NATURAL_PERCH_MAIN_MIN_DIST:
                    continue
            else:
                d_main = 0.0
            if _is_pathable(bot, cand) is not False:
                continue
            if not _in_playable_area(bot, cand):
                continue
            if _blocker_hit(cand, blockers):
                continue
            if any(
                float(cand.distance_to(rp)) < _NATURAL_PERCH_RAMP_CLEARANCE
                for rp in ramp_points
            ):
                continue
            # Nearest ring first among main-safe cells; within a ring, the
            # side away from the enemy main (army walks main → natural).
            away = -d_main
            key = (math.floor(d), away, d)
            if best is None or key < best[0]:
                best = (key, cand)
    return best[1] if best is not None else None


def _pick_unpathable_natural_perch(
    bot: Any,
    natural: Any,
    *,
    enemy_main: Any = None,
) -> Optional[Any]:
    """
    Terrain-unpathable cell (cliff / map edge) beside ``natural``.

    Rejects the expansion center, the townhall footprint, the mineral line,
    geysers, buildings, and the enemy main ramp — all of which leave the
    Overlord hovering over the expansion.
    """
    blockers = _unit_blockers_near(bot, natural, _NATURAL_PERCH_WIDE_DIST)
    ramp_points = _enemy_ramp_points(bot)
    for max_dist in (_NATURAL_PERCH_MAX_DIST, _NATURAL_PERCH_WIDE_DIST):
        found = _search_natural_perch(
            bot,
            natural,
            max_dist=max_dist,
            enemy_main=enemy_main,
            blockers=blockers,
            ramp_points=ramp_points,
        )
        if found is not None:
            return found
    return None


def _soft_natural_perch(natural: Any, *, enemy_main: Any = None, own: Any = None):
    """Pathing-free fallback: off the expansion, toward home, clear of the main."""
    from sc2.position import Point2

    off = NATURAL_PERCH_MIN_DIST + 3.0
    if own is not None and float(natural.distance_to(own)) > 1e-3:
        cand = natural.towards(own, off)
    elif enemy_main is not None and float(natural.distance_to(enemy_main)) > 1e-3:
        cand = natural.towards(enemy_main, -off)
    else:
        cand = Point2((float(natural.x) + off, float(natural.y)))

    if enemy_main is not None:
        d_main = float(cand.distance_to(enemy_main))
        if d_main + 1e-6 < NATURAL_PERCH_MAIN_MIN_DIST:
            # Push further away from the main until clearance holds.
            extra = NATURAL_PERCH_MAIN_MIN_DIST - d_main + 0.5
            if float(cand.distance_to(enemy_main)) > 1e-3:
                cand = cand.towards(enemy_main, -extra)
    return cand


def natural_perch_or_fallback(
    bot: Any, natural: Any, perch: Any, *, enemy_main: Any = None, own: Any = None
):
    """Return ``perch`` unless it sits on the expand / too close to the main."""
    p = _as_point2(perch)
    n = _as_point2(natural)
    if n is None:
        return p
    if own is None:
        own = _own_start_point(bot)
    if enemy_main is None:
        enemy_main = _enemy_start_point(bot)
    if p is not None and float(p.distance_to(n)) + 1e-6 >= NATURAL_PERCH_MIN_DIST:
        if (
            enemy_main is None
            or float(p.distance_to(enemy_main)) + 1e-6 >= NATURAL_PERCH_MAIN_MIN_DIST
        ):
            return p
    return _soft_natural_perch(n, enemy_main=enemy_main, own=own)


def _cell_key(p: Any) -> Tuple[int, int]:
    return (int(math.floor(float(p.x))), int(math.floor(float(p.y))))


def _cached_natural_perch(bot: Any, center: Any, *, enemy_main: Any, own: Any):
    """
    Perch for ``center`` with a per-bot cache.

    Terrain cliffs never change and buildings cannot be placed on unpathable
    cells, so a validated perch stays valid; the grid scan is skipped unless the
    cached perch stops qualifying (or only the soft fallback was found).
    """
    loop = int(getattr(getattr(bot, "state", None), "game_loop", 0) or 0)
    key = _cell_key(center)
    cache = getattr(bot, "_teacher_natural_perch_cache", None)
    if isinstance(cache, tuple) and len(cache) == 4 and cache[0] == key:
        _, perch, is_terrain, computed_at = cache
        if is_terrain and is_safe_natural_perch(bot, perch, center):
            return perch
        if (
            not is_terrain
            and 0 <= loop - int(computed_at) < _NATURAL_PERCH_FALLBACK_RETRY_LOOPS
        ):
            return perch

    perch = _pick_unpathable_natural_perch(bot, center, enemy_main=enemy_main)
    is_terrain = perch is not None
    if perch is None:
        perch = _soft_natural_perch(center, enemy_main=enemy_main, own=own)
    try:
        setattr(bot, "_teacher_natural_perch_cache", (key, perch, is_terrain, loop))
    except Exception:
        pass
    return perch


def plan_natural_overlord_scout(bot: Any) -> Optional[NaturalScoutPlan]:
    """
    First-Overlord plan: scout the enemy **expansion**, then perch safely.

    Flow (executor): fly to the natural to look for a Hatch/Nexus/CC, then
    park on nearby terrain-**unpathable** cliff at least
    ``NATURAL_PERCH_MIN_DIST`` from the expansion center and
    ``NATURAL_PERCH_MAIN_MIN_DIST`` from the enemy main, and peek about once a
    minute. Never sits on the townhall / mineral line / main ramp, and never
    parks on the main-facing side of the natural where ground AA snipes it.
    """
    natural = enemy_natural_location(bot)
    enemy_main = _enemy_start_point(bot)
    own = _own_start_point(bot)
    center = natural if natural is not None else enemy_main
    if center is None:
        return None
    perch = _cached_natural_perch(bot, center, enemy_main=enemy_main, own=own)
    return NaturalScoutPlan(perch=perch, natural=center, needs_periodic_check=True)


def enemy_natural_overlord_scout_point(bot: Any):
    """
    High-ground / unpathable perch overlooking the enemy natural.

    Compatibility wrapper around :func:`plan_natural_overlord_scout`.
    """
    plan = plan_natural_overlord_scout(bot)
    return plan.perch if plan is not None else None


def proxy_patrol_waypoints(
    bot: Any,
    *,
    radius: float = 22.0,
    count: int = 5,
    half_angle_deg: float = 70.0,
) -> List[Any]:
    """
    Forward arc toward the enemy — second Overlord looks for proxies.

    Covers the ground between our main and the opponent (proxy rax / pylon /
    hatch zone). Skips the map edge behind our base and skips unpathable
    cells (cliffs the enemy cannot build on).
    """
    from sc2.position import Point2

    start = _own_start_point(bot)
    if start is None:
        return []
    enemy = _enemy_start_point(bot)
    if enemy is not None and float(start.distance_to(enemy)) > 1e-3:
        facing = math.atan2(enemy.y - start.y, enemy.x - start.x)
    else:
        facing = 0.0

    half = math.radians(half_angle_deg)
    raw: List[Any] = []
    n = max(1, int(count))
    for i in range(n):
        if n == 1:
            ang = facing
        else:
            t = i / (n - 1)
            ang = facing - half + t * (2.0 * half)
        cand = Point2(
            (start.x + radius * math.cos(ang), start.y + radius * math.sin(ang))
        )
        # Enemy cannot proxy on cliffs — no need to park the OL there.
        if _is_pathable(bot, cand) is False:
            continue
        raw.append(cand)

    # If the whole arc was unpathable, fall back to the facing point itself
    # (still forward — never behind the main).
    if not raw:
        fallback = Point2(
            (start.x + radius * math.cos(facing), start.y + radius * math.sin(facing))
        )
        return [fallback]
    return raw


# Choke / flank OLs must not pile onto the natural scout's zone or the
# enemy main ramp (Hauptbasis-Rampe).
_CHOKE_MIN_DIST_ENEMY_MAIN = 22.0
_CHOKE_MIN_DIST_ENEMY_NATURAL = 16.0
_FLANK_MIN_DIST_ENEMY_NATURAL = 18.0


def far_expansion_flank_perches(bot: Any, *, count: int = 2) -> List[Any]:
    """
    Unpathable perches at expansions furthest from our main (drop / Oracle watch).

    Skips our main, the enemy main, and the enemy natural (first OL owns that).
    Used vs Terran / Protoss.
    """
    own = _own_start_point(bot)
    enemy = _enemy_start_point(bot)
    natural = enemy_natural_location(bot)
    if own is None:
        return []

    cands = []
    for loc in _expansion_points(bot):
        if float(loc.distance_to(own)) < 15.0:
            continue
        if enemy is not None and float(loc.distance_to(enemy)) < 15.0:
            continue
        if natural is not None and float(loc.distance_to(natural)) < _FLANK_MIN_DIST_ENEMY_NATURAL:
            continue
        cands.append(loc)
    cands.sort(key=lambda p: float(p.distance_to(own)), reverse=True)

    perches: List[Any] = []
    for loc in cands:
        if len(perches) >= count:
            break
        # Same rules as the natural perch: terrain cliff clear of the
        # townhall / mineral line / geysers — never the expansion center.
        perches.append(_cached_expansion_perch(bot, loc, enemy_main=enemy, own=own))
    return perches


def _cached_expansion_perch(bot: Any, center: Any, *, enemy_main: Any, own: Any):
    """
    Safe terrain perch for any expansion ``center`` (per-bot, per-cell cache).

    Mirrors :func:`_cached_natural_perch` but keeps one entry per expansion so
    flank Overlords do not evict the natural scout's cache. Falls back to a
    pathing-free offset toward home — never to ``center`` itself.
    """
    c = _as_point2(center)
    if c is None:
        return center
    loop = int(getattr(getattr(bot, "state", None), "game_loop", 0) or 0)
    key = _cell_key(c)
    cache = getattr(bot, "_teacher_expansion_perch_cache", None)
    if not isinstance(cache, dict):
        cache = {}
        try:
            setattr(bot, "_teacher_expansion_perch_cache", cache)
        except Exception:
            pass
    hit = cache.get(key)
    if hit is not None:
        perch, is_terrain, computed_at = hit
        if is_terrain and is_safe_natural_perch(bot, perch, c):
            return perch
        if (
            not is_terrain
            and 0 <= loop - int(computed_at) < _NATURAL_PERCH_FALLBACK_RETRY_LOOPS
        ):
            return perch

    perch = _pick_unpathable_natural_perch(bot, c, enemy_main=enemy_main)
    is_terrain = perch is not None
    if perch is None:
        perch = _soft_natural_perch(c, enemy_main=enemy_main, own=own)
    cache[key] = (perch, is_terrain, loop)
    return perch


def zerg_choke_highground_posts(bot: Any, *, count: int = 4) -> List[Any]:
    """
    Mid-map / third-path choke posts for ZvZ — **not** the enemy main ramp.

    The first Overlord already covers the enemy natural. Extra OLs watch
    ramps further out (third base / cross-map paths), never the Hauptramp.
    """
    from sc2.position import Point2

    enemy = _enemy_start_point(bot)
    if enemy is None:
        return []
    natural = enemy_natural_location(bot)
    own = _own_start_point(bot)
    if own is not None:
        mid = Point2(
            (
                (float(own.x) + float(enemy.x)) * 0.5,
                (float(own.y) + float(enemy.y)) * 0.5,
            )
        )
    else:
        mid = enemy

    game_info = getattr(bot, "game_info", None)
    ramps = getattr(game_info, "map_ramps", None) if game_info is not None else None
    scored: List[Tuple[float, Any]] = []
    if ramps:
        for ramp in ramps:
            top = _as_point2(getattr(ramp, "top_center", None))
            if top is None:
                top = _as_point2(getattr(ramp, "bottom_center", None))
            if top is None:
                continue
            # Skip enemy main ramp / in-base vision (natural OL + peek covers door).
            if float(top.distance_to(enemy)) < _CHOKE_MIN_DIST_ENEMY_MAIN:
                continue
            if (
                natural is not None
                and float(top.distance_to(natural)) < _CHOKE_MIN_DIST_ENEMY_NATURAL
            ):
                continue
            # Prefer chokes along the attack path (near mid), not our own ramp.
            if own is not None and float(top.distance_to(own)) < 18.0:
                continue
            scored.append((float(top.distance_to(mid)), top))

    # Do **not** seed the natural perch — that role is exclusive to OL #1.

    scored.sort(key=lambda t: t[0])
    posts: List[Any] = []
    seen: Set[Tuple[int, int]] = set()
    for _, pt in scored:
        key = (int(round(float(pt.x))), int(round(float(pt.y))))
        if key in seen:
            continue
        seen.add(key)
        posts.append(pt)
        if len(posts) >= count:
            break
    return posts


def plan_overlord_scouting(
    bot: Any,
    *,
    enemy_main_cleared: bool = False,
    checked_expansions: Optional[Set[Tuple[int, int]]] = None,
) -> OverlordScoutPlan:
    """
    Full Overlord role plan for the current matchup.

    Roles (by spawn order / lowest tags first):
      1. Enemy-natural perch (+ periodic peek when no high ground)
      2. Proxy patrol around our main
      3–4. TvP: far-expansion flanks on unpathable; ZvZ: forward choke/HG
    All retreat home when enemy OL-threatening air is visible.

    When ``enemy_main_cleared``, ``expansion_search`` lists enemy expansion
    sites to peek for hidden bases (army also sweeps these).
    """
    home = _own_start_point(bot) or _enemy_start_point(bot)
    race = _enemy_race_name(bot)
    retreat = _enemy_has_ol_air_threat(bot)
    natural = plan_natural_overlord_scout(bot)
    proxy = proxy_patrol_waypoints(bot)

    flank: List[Any] = []
    zerg_posts: List[Any] = []
    if race == "Zerg":
        zerg_posts = zerg_choke_highground_posts(bot, count=4)
    elif race in ("Terran", "Protoss", None):
        # Unknown / Random: treat like TvP for drop/Oracle watch.
        flank = far_expansion_flank_perches(bot, count=2)

    expansion_search: List[Any] = []
    if enemy_main_cleared:
        expansion_search = hidden_base_search_waypoints(
            bot, checked=checked_expansions
        )

    if home is None:
        # Degenerate map — still return a plan so callers do not crash.
        from sc2.position import Point2

        home = Point2((0.0, 0.0))

    return OverlordScoutPlan(
        home_retreat=home,
        natural=natural,
        proxy_patrol_waypoints=proxy,
        flank_perches=flank,
        zerg_posts=zerg_posts,
        enemy_race=race,
        retreat=retreat,
        expansion_search=expansion_search,
    )


def _structure_blocks_point(structures: Sequence[Any], point: Any, *, radius: float = 1.6) -> bool:
    """True when any structure center sits within ``radius`` of ``point``."""
    from sc2.position import Point2

    if not isinstance(point, Point2):
        return False
    for s in structures:
        pos = getattr(s, "position", None)
        if isinstance(pos, Point2) and float(pos.distance_to(point)) <= radius:
            return True
    return False


def _ramp_has_pathing_gap(
    bot: Any,
    ramp: Any,
    wall_structures: Sequence[Any],
) -> bool:
    """
    True when a walkable corridor remains across the ramp (incomplete wall).

    Samples a perpendicular band between ramp bottom and top. An open run of
    pathable, unblocked cells means lings can still squeeze through.
    """
    from sc2.position import Point2

    bottom = _as_point2(getattr(ramp, "bottom_center", None))
    top = _as_point2(getattr(ramp, "top_center", None)) or _as_point2(
        getattr(ramp, "barracks_in_middle", None)
    )
    if bottom is None or top is None:
        return False

    dx = float(top.x - bottom.x)
    dy = float(top.y - bottom.y)
    length = (dx * dx + dy * dy) ** 0.5
    if length < 1e-3:
        return False
    # Perpendicular unit vector across the corridor.
    px, py = -dy / length, dx / length

    in_pathing = getattr(bot, "in_pathing_grid", None)
    # Without pathing, fall back to geometry: large piece gap ⇒ open.
    if not callable(in_pathing):
        return False

    # Check mid-ramp slice and a slightly deeper slice into the main.
    for along in (0.45, 0.65):
        mid = Point2((bottom.x + dx * along, bottom.y + dy * along))
        open_run = 0
        for step in range(-4, 5):
            sample = Point2((mid.x + px * step, mid.y + py * step))
            try:
                pathable = bool(in_pathing(sample))
            except Exception:
                pathable = False
            blocked = _structure_blocks_point(wall_structures, sample)
            if pathable and not blocked:
                open_run += 1
                if open_run >= _WALL_GAP_OPEN_CELLS:
                    return True
            else:
                open_run = 0
    return False


def _terrane_wall_heuristic(bot: Any, visible: Set[str]) -> bool:
    """
    True only when a SupplyDepot (or lowered) and a Barracks/Bunker sit on the
    enemy main ramp as a sealed wall — not tech parked in the main, and not
    pieces with a walkable gap between them.
    """
    from sc2.ids.unit_typeid import UnitTypeId
    from sc2.position import Point2

    has_depot = bool(visible & _WALL_DEPOT_NAMES)
    has_blocker = bool(visible & _WALL_BLOCKER_NAMES)
    if not has_depot or not has_blocker:
        return False

    anchor = _enemy_main_ramp_anchor(bot)
    if anchor is None:
        # Without a ramp/start anchor, refuse to claim a wall.
        return False

    wall_pieces = {
        UnitTypeId.SUPPLYDEPOT,
        UnitTypeId.SUPPLYDEPOTLOWERED,
        UnitTypeId.BARRACKS,
        UnitTypeId.BUNKER,
    }
    enemy_structures = getattr(bot, "enemy_structures", None)
    if enemy_structures is None:
        return False

    depots: List[Any] = []
    blockers: List[Any] = []
    for s in list(enemy_structures):
        tid = getattr(s, "type_id", None)
        if tid not in wall_pieces:
            continue
        pos = getattr(s, "position", None)
        if not isinstance(pos, Point2):
            continue
        if float(pos.distance_to(anchor)) > _RAMP_WALL_RADIUS:
            continue
        name = tid.name if hasattr(tid, "name") else str(tid)
        if name in _WALL_DEPOT_NAMES:
            depots.append(s)
        if name in _WALL_BLOCKER_NAMES:
            blockers.append(s)

    if not depots or not blockers:
        return False

    # Closest depot–blocker pair must be adjacent (sealed), not across a gap.
    best_gap = min(
        float(d.position.distance_to(b.position))
        for d in depots
        for b in blockers
    )
    if best_gap > _WALL_PIECE_MAX_GAP:
        return False

    ramp = _enemy_main_ramp(bot)
    on_ramp = list(depots) + list(blockers)
    if ramp is not None and _ramp_has_pathing_gap(bot, ramp, on_ramp):
        return False
    return True
