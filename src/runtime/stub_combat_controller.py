"""Heuristic combat for manager ATTACK/DEFEND (no unit-control PPO)."""

from __future__ import annotations

import math
from numbers import Real
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple
from unittest.mock import Mock

from sc2.ids.ability_id import AbilityId
from sc2.ids.unit_typeid import UnitTypeId
from sc2.ids.upgrade_id import UpgradeId
from sc2.position import Point2

from src.agent.commands import Command, CommandType
from src.teacher.scout import (
    _waypoint_key,
    assign_mop_search_groups,
    hidden_base_search_waypoints,
    mark_waypoint_checked,
    mop_search_group_count,
    pack_reached_waypoint,
    should_latch_enemy_main_cleared,
)

# Soft-retreat distance behind own lines when Tunneling Claws is researched.
_BURROW_FALLBACK_DIST = 5.0
_ROACH_SURFACE = UnitTypeId.ROACH
_ROACH_BURROWED = UnitTypeId.ROACHBURROWED
_BURROW_DOWN_ROACH = AbilityId.BURROWDOWN_ROACH
_BURROW_UP_ROACH = AbilityId.BURROWUP_ROACH

# Workers / larva / eggs are never part of stub army orders.
_NON_ARMY = {
    UnitTypeId.DRONE,
    UnitTypeId.PROBE,
    UnitTypeId.SCV,
    UnitTypeId.LARVA,
    UnitTypeId.EGG,
    UnitTypeId.OVERLORD,
    UnitTypeId.OVERSEER,
    UnitTypeId.QUEEN,
}

# Structures that should be focused like army units (before other buildings).
_UNIT_LIKE_STRUCTURES = {
    UnitTypeId.BUNKER,
}

# Enemy larva morphs / cocoons — never worth focusing while army or workers exist.
_IGNORE_ENEMY_MORPHS = {
    UnitTypeId.EGG,
    UnitTypeId.LARVA,
    UnitTypeId.BANELINGCOCOON,
    UnitTypeId.RAVAGERCOCOON,
    UnitTypeId.LURKEREGG,
    UnitTypeId.LURKERMPEGG,
    UnitTypeId.OVERLORDCOCOON,
    UnitTypeId.TRANSPORTOVERLORDCOCOON,
}

# Soft melee bodies that should sit out bad kite matchups (Hellion vs Ling)
# while Roaches / other anchors keep fighting.
_FRAGILE_MELEE_TYPES = {
    UnitTypeId.ZERGLING,
    UnitTypeId.ZERGLINGBURROWED,
}
_BANELING_TYPES = {
    UnitTypeId.BANELING,
    UnitTypeId.BANELINGBURROWED,
}
# Speed-ling run-by: do not stop to trade into these — go kill workers.
_LING_RUNBY_IGNORE = {
    UnitTypeId.ZEALOT,
    UnitTypeId.ADEPT,
}
# Fragile units only join an anchor fight when they can keep up.
_FRAGILE_JOIN_MIN_SPEED = 0.95

_WORKER_TYPES = {
    UnitTypeId.DRONE,
    UnitTypeId.PROBE,
    UnitTypeId.SCV,
    UnitTypeId.MULE,
}
_TOWNHALL_TYPES = {
    UnitTypeId.NEXUS,
    UnitTypeId.COMMANDCENTER,
    UnitTypeId.ORBITALCOMMAND,
    UnitTypeId.PLANETARYFORTRESS,
    UnitTypeId.HATCHERY,
    UnitTypeId.LAIR,
    UnitTypeId.HIVE,
}
# Soft caps when peeling a detachment off a base siege.
_DETACH_WORKER = 4
# Lings per drone when splitting the pack across a mineral line.
_WORKER_SQUAD_SIZE = 3
_DETACH_TYPE_MIN = {
    UnitTypeId.ZEALOT: 8,
    UnitTypeId.STALKER: 8,
    UnitTypeId.ADEPT: 6,
    UnitTypeId.SENTRY: 6,
    UnitTypeId.MARINE: 5,
    UnitTypeId.MARAUDER: 6,
    UnitTypeId.HELLION: 8,
    UnitTypeId.HELLIONTANK: 8,
    UnitTypeId.REAPER: 4,
    UnitTypeId.ZERGLING: 4,
}
_DETACH_DEFAULT_COMBAT = 8
_DETACH_KEEP_ON_OBJECTIVE_FRAC = 0.5  # at least half stay on the building
# Never leave a tip of 2–3 lings chewing a building while the rest fight SCVs.
_MIN_SIEGE_CORE = 8

# Soft retreat: leave the fight early, rejoin only when nearly full.
# With Tunneling Claws, Roaches burrow and fall back ``_BURROW_FALLBACK_DIST``
# behind own lines instead of walking home onto creep.
RETREAT_HP_FRAC = 0.20
REJOIN_HP_FRAC = 0.90
# Enemy within this of any own townhall → full home defense (all army fights,
# damaged units do not soft-retreat away from the raid).
_BASE_DEFEND_RADIUS = 10.0
# Home-guard Roaches park on the ramp (L18). A raid on the ramp / mineral line
# often sits outside the hatchery's 10-tile bubble — still fight, do not
# soft-lock ``move`` while Adepts chew them.
_HOME_GUARD_CONTACT_RADIUS = 14.0

# Stutter-step kite for ranged anchors (Roach, Hydra, …): fire → step back
# toward home / open ground until ~90% of the weapon cooldown has elapsed.
_KITE_RETREAT_DIST = 3.0
_KITE_READY_REMAINING_FRAC = 0.10  # remaining CD ≤ 10% of peak → shoot again
_KITE_ENGAGE_SLACK = 2.0  # only kite when an enemy is near weapon range
_KITE_LATERAL_OFFSET = 1.5  # sample open-field offsets off the home axis

# Local fight bubble + standoff past enemy weapon range.
_ENGAGE_RADIUS = 18.0
# Idle units auto-acquire in SC2 — stay well outside weapon range and keep
# an active Move order so they never sit idle next to enemies.
_RANGE_BUFFER = 3.5
_DEFAULT_ENEMY_RANGE = 5.0
# Frames of continuous fight-power advantage required before leaving disengage.
_ADVANTAGE_COMMIT_FRAMES = 4
_MIN_MOVE_NUDGE = 1.25

# Fight-power Überzahl (DPS × EHP), not headcount.
_ADVANTAGE_MARGIN = 1.25
# Attacking into a ramp/choke while only slightly ahead is suicide for melee.
_CHOKE_ADVANTAGE_MARGIN = 2.0
_ARMOR_EHP_FACTOR = 0.08
# Softer than /4 — pure /4 made 10 lings refuse a single Stalker forever.
_APPROACH_RANGE_SCALE = 8.0
# Melee packs surround: each surplus body over the enemy count adds power.
_SURROUND_BONUS_PER = 0.22
_SURROUND_BONUS_CAP = 8
# Move-speed matchup (ling speed vs Hellion kite, etc.).
_DEFAULT_MOVE_SPEED = 3.15
_SPEED_FASTER_GAIN = 0.7  # how strongly outrunning helps (capped)
_SPEED_FASTER_CAP = 0.40
_SPEED_SLOWER_FLOOR = 0.42  # no-speed lings vs Hellions stay heavily penalized
# Below this own/enemy power ratio while disengaging → fall back home, not sit
# on the weapon-range ring (looks like "standing next to them without attacking").
_HEAVY_UNDERDOG_RATIO = 0.85
# Only abandon a committed fight / under-fire trade when truly doomed.
_HOPELESS_RATIO = 0.50
# Frames of continuous disadvantage before peeling off a committed fight.
_COMMIT_PEEL_FRAMES = 6
# Frames of refuse-fight + heavy underdog before latching army_crushed.
# One-frame crush broke the advantage disengage latch (immediate tech switch).
_DOOMED_KITE_FRAMES = 4
# Enemy bunker cargo is not readable — assume ~2–3 Marine DPS.
_BUNKER_DPS_FLOOR = 20.0
_DEFAULT_GROUND_DPS = 5.0

# Squad focus fire + cohesion (keep the pack together for local Überzahl).
_MELEE_RANGE_THRESHOLD = 2.0  # max own range ≤ this → melee focus heuristics
_ISOLATION_RADIUS = 4.0  # enemy neighbors within this count as a clump
_COHESION_RADIUS = 7.0  # rear stragglers beyond this from the front anchor regroup
# Wider while marching so newborn lings catch up before trickling into fights.
_MARCH_COHESION_RADIUS = 14.0
_FOCUS_PICK_RADIUS = 22.0  # prefer focus targets near the army centroid
# Do not open a local fight with a tip-of-the-spear (2 lings vs bio).
# Rebound / mid-game waves need a real ball; the opening timing leaves at 6.
_MIN_ENGAGE_COUNT = 12
_MIN_TIMING_ENGAGE_COUNT = 6  # matches ling_rush attack / force_forward pool gate
# Force-commit through a screen only for the classic opening pack — larger
# balls still use the advantage / disengage latch (8–10 ling holds).
_MAX_TIMING_FORCE_COMMIT = 7
_MIN_ENGAGE_FRAC = 0.55  # of ready army that must be near the fight tip
# After a wiped wave, rebuild at home — floor, then scale with enemy army.
_MIN_WAVE_REBUILD = 12
_MAX_WAVE_REBUILD = 40
_WAVE_ENEMY_COUNT_MULT = 2.0  # melee lings want ~2:1 vs a bio ball
_WAVE_POWER_MARGIN = 1.35  # own raw power must beat remembered enemy power
# Collapse detector: peak ready → survivors ≤ this fraction ⇒ hold + regroup.
# Peak floor matches the ling timing attack (leave at 6) so the first failed
# push latches a hold — otherwise 2 leftover lings keep feeding.
_MIN_WAVE_COLLAPSE_PEAK = 6
_WAVE_COLLAPSE_FRAC = 0.40
# Absolute leftover tip size: after a real wave, never keep diving with this few.
# Also: never send ≤ this many into enemy *army* (worker runbys still OK).
_MAX_TIP_CONTINUE = 3
# While holding, ready units must sit near the rally before we re-commit.
_WAVE_RALLY_RADIUS = 12.0
_WAVE_RALLY_READY_FRAC = 0.70
# After a crushed wave (roach rebound): only leave with a clustered Überzahl.
_WAVE_CLUSTER_RADIUS = 10.0
_WAVE_CLUSTER_FRAC = 0.70
# Floor bodies for the rebound push (matches roach_transition attack gate).
_REBOUND_MIN_ARMY = 8
# All-in (rebound wave after ``army_crushed``): once the joint wave has left
# home it razes enemy buildings with every body until dead or truly hopeless.
# Units still return fire on defenders that have them in weapon range (+slack)
# so a siege never eats free shots — but nobody chases beyond that reach.
_ALL_IN_RETURN_FIRE_SLACK = 1.0
# During an all-in a raid on our base is answered by bodies still this close
# to an own townhall (fresh spawns) — the forward pack keeps sieging.
_ALL_IN_HOME_GUARD_RADIUS = 30.0
# Siege order inside the all-in: townhalls, then production / tech, then rest.
_PRODUCTION_TYPES = {
    UnitTypeId.BARRACKS,
    UnitTypeId.FACTORY,
    UnitTypeId.STARPORT,
    UnitTypeId.GATEWAY,
    UnitTypeId.WARPGATE,
    UnitTypeId.ROBOTICSFACILITY,
    UnitTypeId.STARGATE,
    UnitTypeId.SPAWNINGPOOL,
    UnitTypeId.ROACHWARREN,
    UnitTypeId.BANELINGNEST,
    UnitTypeId.HYDRALISKDEN,
    UnitTypeId.SPIRE,
    UnitTypeId.GREATERSPIRE,
    UnitTypeId.ULTRALISKCAVERN,
    UnitTypeId.LURKERDENMP,
}
# Banelings hard-prefer these (splash into bio clumps).
_BANELING_PREFER = {
    UnitTypeId.MARINE,
    UnitTypeId.MARAUDER,
    UnitTypeId.GHOST,
    UnitTypeId.HELLION,
    UnitTypeId.HELLIONTANK,
    UnitTypeId.REAPER,
    UnitTypeId.WIDOWMINE,
    UnitTypeId.WIDOWMINEBURROWED,
}
# Melee packs hard-targeting a building walk through hostiles — force a
# retarget when an enemy is this close to the unit (≈ bump / surround range).
_LOCAL_ACQUIRE_RADIUS = 4.0
# Prefer harass peels that are still near the siege objective (mineral line).
_HARASS_NEAR_OBJECTIVE = 12.0
# Timed summons after a building dies — do not fight; step back until gone.
_BROODLING_TYPES = {
    UnitTypeId.BROODLING,
}
_BROODLING_PULLBACK_RADIUS = 10.0

# Flying bodies that ground weapons can still hit (SC2 special case).
_GROUND_HITABLE_FLYERS = {
    UnitTypeId.COLOSSUS,
}
# Known air-to-ground threats when DPS flags are missing on mocks / fog.
_AIR_TO_GROUND_TYPES = {
    UnitTypeId.BROODLORD,
    UnitTypeId.MUTALISK,
    UnitTypeId.VIPER,
    UnitTypeId.ORACLE,
    UnitTypeId.VOIDRAY,
    UnitTypeId.CARRIER,
    UnitTypeId.TEMPEST,
    UnitTypeId.BATTLECRUISER,
    UnitTypeId.LIBERATORAG,
    UnitTypeId.BANSHEE,
}

# Choke / ramp geometry (pathing width + map ramp proximity).
_CHOKE_WIDTH_CHECK = 4  # cells left/right (and up/down) to measure corridor width
_CHOKE_MAX_WIDTH = 3  # min(horiz, vert) pathable run ≤ this ⇒ choke
_CHOKE_RAMP_PROXIMITY = 6.0

# bonus_damage attr name → Unit flag used for majority matchup.
_BONUS_ATTR_FLAGS = {
    "Light": "is_light",
    "Armored": "is_armored",
    "Biological": "is_biological",
    "Mechanical": "is_mechanical",
    "Psionic": "is_psionic",
    "Massive": "is_massive",
    "Structure": "is_structure",
}


def _safe_float(value: Any, default: float = 0.0) -> float:
    """Parse a real number; reject Mock (some Pythons float(Mock()) → 1.0)."""
    if value is None or isinstance(value, Mock):
        return default
    if not isinstance(value, Real) or isinstance(value, bool):
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _safe_bool(value: Any, default: bool = False) -> bool:
    """Parse a flag; reject Mock (MagicMock is truthy and would fake is_flying)."""
    if value is None or isinstance(value, Mock):
        return default
    if isinstance(value, bool):
        return value
    try:
        return bool(value)
    except (TypeError, ValueError):
        return default


def _is_army_unit(unit: Any) -> bool:
    type_id = getattr(unit, "type_id", None)
    if type_id in _NON_ARMY:
        return False
    if bool(getattr(unit, "is_structure", False)):
        return False
    if bool(getattr(unit, "is_worker", False)):
        return False
    return True


_BANELING_MORPH_ABILITY_VALUES = frozenset(
    {
        int(AbilityId.MORPHTOBANELING_BANELING.value),
        int(AbilityId.MORPHZERGLINGTOBANELING_BANELING.value),
        # Live ladder / AI Arena patch id observed with a ready nest
        # (burnysc2 enum still lists MORPHTOBANELING=4121; query returns 4119).
        4119,
    }
)


def _is_morphing_baneling(
    unit: Any, *, extra_ability_ids: Optional[Set[int]] = None
) -> bool:
    """Cocoons / in-flight morph orders must not get attack/rally overrides."""
    type_id = getattr(unit, "type_id", None)
    if type_id in (
        UnitTypeId.BANELINGCOCOON,
        UnitTypeId.BANELINGBURROWED,
    ) or (
        type_id is not None
        and "BANELINGCOCOON" in str(getattr(type_id, "name", type_id) or "").upper()
    ):
        return True
    morph_ids = _BANELING_MORPH_ABILITY_VALUES
    if extra_ability_ids:
        morph_ids = morph_ids | frozenset(int(x) for x in extra_ability_ids)
    orders = getattr(unit, "orders", None) or []
    for order in orders:
        ability = getattr(order, "ability", None) or getattr(order, "ability_id", None)
        name = str(getattr(ability, "name", ability) or "").upper()
        if "BANELING" in name and "MORPH" in name:
            return True
        # Exact ids — order.ability.name can be a remap button without both tokens.
        for attr in ("exact_id", "id", "value"):
            raw = getattr(ability, attr, None)
            if raw is None:
                continue
            try:
                if int(getattr(raw, "value", raw)) in morph_ids:
                    return True
            except (TypeError, ValueError):
                continue
        try:
            if int(ability) in morph_ids:
                return True
        except (TypeError, ValueError):
            pass
    return False


def _is_fragile_melee(unit: Any) -> bool:
    """Zerglings (and similar) — peel off when anchors can fight alone."""
    return getattr(unit, "type_id", None) in _FRAGILE_MELEE_TYPES


def _is_ling_runby_ignore(unit: Any) -> bool:
    """Zealots etc. — speed lings should run past these to the mineral line."""
    return getattr(unit, "type_id", None) in _LING_RUNBY_IGNORE


# Lings never stay inside this distance of an enemy Zealot (they ignore it as a
# target but must not stand next to it while hitting drones).
_LING_ZEALOT_AVOID_RADIUS = 5.0
_LING_ZEALOT_FLEE_STEP = 7.0
_LING_ZEALOT_SAFE_MARGIN = 0.5
_LING_ZEALOT_WORKER_SEARCH = 14.0


def zealots_near_point(
    pos: Point2,
    enemies: Sequence[Any],
    *,
    radius: float = _LING_ZEALOT_AVOID_RADIUS,
) -> List[Any]:
    """Visible Zealots (run-by ignore types) within ``radius`` of ``pos``."""
    near: List[Any] = []
    if not isinstance(pos, Point2):
        return near
    for e in enemies:
        if not _is_ling_runby_ignore(e):
            continue
        ep = getattr(e, "position", None)
        if not isinstance(ep, Point2):
            continue
        if float(pos.distance_to(ep)) <= radius:
            near.append(e)
    return near


def select_zealot_avoid_point(
    bot: Any,
    unit_pos: Point2,
    zealots: Sequence[Any],
    *,
    toward: Optional[Point2] = None,
    radius: float = _LING_ZEALOT_AVOID_RADIUS,
    step: float = _LING_ZEALOT_FLEE_STEP,
) -> Optional[Point2]:
    """
    Position at least ``radius`` away from every Zealot in ``zealots``.

    Among safe, pathable candidates (ring around the ling, plus staying put)
    the one closest to ``toward`` wins so the pack keeps circling the fight
    instead of running home. If nothing is safe, maximize clearance.
    """
    if not isinstance(unit_pos, Point2) or not zealots:
        return None
    zpos = [
        z.position
        for z in zealots
        if isinstance(getattr(z, "position", None), Point2)
    ]
    if not zpos:
        return None

    def _clear(p: Point2) -> float:
        return min(float(p.distance_to(z)) for z in zpos)

    need = float(radius) + _LING_ZEALOT_SAFE_MARGIN
    cands: List[Point2] = [unit_pos]
    for i in range(16):
        ang = (2.0 * math.pi * i) / 16.0
        cands.append(
            Point2(
                (
                    float(unit_pos.x) + float(step) * math.cos(ang),
                    float(unit_pos.y) + float(step) * math.sin(ang),
                )
            )
        )
    scored_safe: List[Tuple[float, Point2]] = []
    scored_fallback: List[Tuple[float, Point2]] = []
    for c in cands:
        if _point_in_pathing(bot, c) is False:
            continue
        clr = _clear(c)
        if clr >= need:
            dist_to = (
                float(c.distance_to(toward)) if isinstance(toward, Point2) else 0.0
            )
            scored_safe.append((dist_to, c))
        else:
            scored_fallback.append((-clr, c))
    if scored_safe:
        return min(scored_safe, key=lambda t: t[0])[1]
    if scored_fallback:
        return min(scored_fallback, key=lambda t: t[0])[1]
    return None


def split_ready_by_role(ready: Sequence[Any]) -> Tuple[List[Any], List[Any]]:
    """Split ready army into ``(anchors, fragile)`` — Roaches vs Zerglings."""
    anchors: List[Any] = []
    fragile: List[Any] = []
    for u in ready:
        if _is_fragile_melee(u):
            fragile.append(u)
        else:
            anchors.append(u)
    return anchors, fragile


def fragile_units_should_join(
    fragile: Sequence[Any],
    anchors: Sequence[Any],
    enemies: Sequence[Any],
    *,
    margin: float = _ADVANTAGE_MARGIN,
) -> bool:
    """
    Whether fragile melee should dive with the anchors.

    - If fragile alone already has fight-power advantage → join.
    - If they are outsped (Hellion kite) → sit out even when Roaches engage.
    - Otherwise leftover Lings ride the Roach rebound wave (same attack), not
      a separate tip dive — join whenever anchors are committing.
    """
    if not fragile:
        return False
    if not enemies:
        return True
    if has_local_advantage(fragile, enemies, margin=margin):
        return True
    if speed_matchup_factor(fragile, enemies) < _FRAGILE_JOIN_MIN_SPEED:
        return False
    if not anchors:
        return False
    return True


def _is_broodling(unit: Any) -> bool:
    """Short-lived Broodlings — never worth trading into."""
    return getattr(unit, "type_id", None) in _BROODLING_TYPES


def _is_ignored_enemy_morph(unit: Any) -> bool:
    """Larva eggs / cocoons — do not hard-target while real units exist."""
    return getattr(unit, "type_id", None) in _IGNORE_ENEMY_MORPHS


def unit_can_attack_air(unit: Any) -> bool:
    """True when this body has an anti-air weapon."""
    if _safe_bool(getattr(unit, "can_attack_air", None), False):
        return True
    return _safe_float(getattr(unit, "air_dps", None), 0.0) > 0.0


def unit_can_attack_ground(unit: Any) -> bool:
    """True when this body has a ground weapon."""
    if _safe_bool(getattr(unit, "can_attack_ground", None), False):
        return True
    return _safe_float(getattr(unit, "ground_dps", None), 0.0) > 0.0


def pack_can_attack_air(units: Sequence[Any]) -> bool:
    return any(unit_can_attack_air(u) for u in units)


def enemy_requires_anti_air(unit: Any) -> bool:
    """
    Flying bodies that ground-only weapons cannot hit.

    Colossus is excluded (ground weapons connect despite ``is_flying``).
    Lifted Terran buildings (Barracks / Command Center in flight) count too —
    they are structures, but a Roach can no more shoot them than a Banshee.
    """
    type_id = getattr(unit, "type_id", None)
    if type_id in _GROUND_HITABLE_FLYERS:
        return False
    return _safe_bool(getattr(unit, "is_flying", None), False)


def enemy_is_air_to_ground(unit: Any) -> bool:
    """Flying unit that can hurt ground armies (Broodlord, Mutalisk, …)."""
    if not enemy_requires_anti_air(unit):
        return False
    type_id = getattr(unit, "type_id", None)
    if type_id in _AIR_TO_GROUND_TYPES:
        return True
    if unit_can_attack_ground(unit):
        return True
    return False


def pack_can_hit_enemy(ready: Sequence[Any], enemy: Any) -> bool:
    """Whether the pack has a weapon that can damage ``enemy``."""
    if enemy_requires_anti_air(enemy):
        return pack_can_attack_air(ready)
    return True


def unit_can_hit_enemy(unit: Any, enemy: Any) -> bool:
    """
    Whether THIS body has a weapon that can damage ``enemy``.

    Pack-level :func:`pack_can_hit_enemy` is not enough for mixed armies: one
    Hydralisk makes a Void Ray "attackable" for the pack, but the Roaches next
    to it still must never be ordered onto it.
    """
    if enemy_requires_anti_air(enemy):
        return unit_can_attack_air(unit)
    return True


def filter_attackable_enemies(
    enemies: Sequence[Any],
    ready: Sequence[Any],
) -> List[Any]:
    """Drop flyers the pack cannot shoot (e.g. Broodlord vs Roach/Ling)."""
    return [e for e in enemies if pack_can_hit_enemy(ready, e)]


def _unit_distance(a: Any, b: Any) -> Optional[float]:
    """Distance between two units / points, or None when unknown."""
    pa = a if isinstance(a, Point2) else getattr(a, "position", None)
    pb = b if isinstance(b, Point2) else getattr(b, "position", None)
    if isinstance(pa, Point2) and isinstance(pb, Point2):
        return float(pa.distance_to(pb))
    try:
        return float(a.distance_to(b))
    except Exception:
        return None


def nearby_air_to_ground(
    enemies: Sequence[Any],
    ready: Sequence[Any],
    *,
    radius: float = _FOCUS_PICK_RADIUS,
) -> List[Any]:
    """Air-to-ground flyers near the pack (threat even when unattackable)."""
    anchor = _centroid(ready)
    if anchor is None and ready:
        anchor = getattr(ready[0], "position", None)
    if not isinstance(anchor, Point2):
        return []
    near: List[Any] = []
    for e in enemies:
        if not enemy_is_air_to_ground(e):
            continue
        pos = getattr(e, "position", None)
        if not isinstance(pos, Point2):
            continue
        if float(pos.distance_to(anchor)) <= radius:
            near.append(e)
            continue
        for u in ready:
            try:
                if float(u.distance_to(e)) <= radius:
                    near.append(e)
                    break
            except (TypeError, ValueError):
                continue
    return near


def _is_unit_priority_target(unit: Any) -> bool:
    """Enemy mobiles + bunkers (bunkers count as units for focus fire)."""
    if _is_broodling(unit) or _is_ignored_enemy_morph(unit):
        return False
    type_id = getattr(unit, "type_id", None)
    if type_id in _UNIT_LIKE_STRUCTURES:
        return True
    if bool(getattr(unit, "is_structure", False)):
        return False
    return True


def _is_building_target(unit: Any) -> bool:
    """Static buildings except bunkers (those are unit-priority)."""
    type_id = getattr(unit, "type_id", None)
    if type_id in _UNIT_LIKE_STRUCTURES:
        return False
    return bool(getattr(unit, "is_structure", False))


def _is_enemy_combatant(unit: Any) -> bool:
    """
    Count for Überzahl / local fights: army mobiles + bunkers.

    Workers are harass peels, not a fight that should disengage the wave or
    leave two lings chewing a building.
    """
    if _is_worker(unit):
        return False
    return _is_unit_priority_target(unit)


def unit_health_frac(unit: Any) -> Optional[float]:
    """Current HP fraction in ``[0, 1]``, or None if HP is unknown."""
    health = getattr(unit, "health", None)
    health_max = getattr(unit, "health_max", None)
    if health is None or health_max is None:
        return None
    try:
        h = float(health)
        hm = float(health_max)
    except (TypeError, ValueError):
        return None
    if hm <= 0:
        return None
    return max(0.0, min(1.0, h / hm))


def unit_weapon_range(unit: Any) -> float:
    """Ground (else air) weapon range; default when unknown / non-positive."""
    for attr in ("ground_range", "air_range"):
        raw = _safe_float(getattr(unit, attr, None), 0.0)
        if raw > 0:
            return raw
    return _DEFAULT_ENEMY_RANGE


def enemy_weapon_range(unit: Any) -> float:
    """Alias for :func:`unit_weapon_range` (disengage standoff)."""
    return unit_weapon_range(unit)


def is_ranged_stutter_unit(unit: Any) -> bool:
    """
    Ranged combat body that should stutter-step (Roach / Hydra / …).

    Melee (lings), Banelings, and workers are excluded.
    """
    if _is_fragile_melee(unit) or _is_baneling(unit) or _is_worker(unit):
        return False
    if bool(getattr(unit, "is_structure", False)):
        return False
    return unit_weapon_range(unit) > _MELEE_RANGE_THRESHOLD


def unit_weapon_cooldown(unit: Any) -> float:
    """Remaining weapon cooldown frames (0 = ready to fire)."""
    return max(0.0, _safe_float(getattr(unit, "weapon_cooldown", None), 0.0))


def ranged_weapon_ready(
    unit: Any,
    peak_cooldown: float,
    *,
    ready_remaining_frac: float = _KITE_READY_REMAINING_FRAC,
) -> bool:
    """
    True when the unit should fire again.

    ``weapon_cooldown`` is remaining frames. After a shot it jumps to a peak
    and counts down; we re-attack once ~90% of that peak has elapsed
    (remaining ≤ ``ready_remaining_frac`` × peak).
    """
    cd = unit_weapon_cooldown(unit)
    if cd <= 0.0:
        return True
    peak = max(float(peak_cooldown), cd)
    if peak <= 0.0:
        return True
    return cd <= peak * float(ready_remaining_frac)


def unit_near_kite_range(
    unit: Any,
    enemies: Sequence[Any],
    *,
    slack: float = _KITE_ENGAGE_SLACK,
) -> bool:
    """True when a hostile sits near this unit's weapon range (kite zone)."""
    if not enemies:
        return False
    reach = unit_weapon_range(unit) + float(slack)
    try:
        nearest = min(enemies, key=lambda e: e.distance_to(unit))
    except Exception:
        return False
    try:
        return float(nearest.distance_to(unit)) <= reach
    except (TypeError, ValueError):
        return False


def select_kite_retreat_point(
    unit_pos: Point2,
    *,
    home: Optional[Point2],
    threats: Sequence[Any],
    step: float = _KITE_RETREAT_DIST,
    lateral: float = _KITE_LATERAL_OFFSET,
) -> Optional[Point2]:
    """
    ~``step`` tiles back toward home, preferring open ground.

    Samples the home-axis retreat plus left/right offsets and picks the
    candidate with the most clearance from nearby threats (harder to surround).
    """
    if not isinstance(unit_pos, Point2):
        return None

    primary: Optional[Point2] = None
    perp: Optional[Tuple[float, float]] = None

    if home is not None and isinstance(home, Point2):
        home_dist = float(unit_pos.distance_to(home))
        if home_dist > 1e-3:
            pull = min(float(step), home_dist)
            primary = unit_pos.towards(home, pull)
            dx = float(home.x) - float(unit_pos.x)
            dy = float(home.y) - float(unit_pos.y)
            length = math.hypot(dx, dy) or 1.0
            perp = (-dy / length, dx / length)

    if primary is None and threats:
        try:
            threat = min(threats, key=lambda e: e.distance_to(unit_pos))
        except Exception:
            threat = None
        threat_pos = getattr(threat, "position", None) if threat is not None else None
        if isinstance(threat_pos, Point2) and float(unit_pos.distance_to(threat_pos)) > 1e-3:
            primary = unit_pos.towards(threat_pos, -float(step))
            dx = float(unit_pos.x) - float(threat_pos.x)
            dy = float(unit_pos.y) - float(threat_pos.y)
            length = math.hypot(dx, dy) or 1.0
            perp = (-dy / length, dx / length)

    if primary is None:
        return home if isinstance(home, Point2) else None

    candidates: List[Point2] = [primary]
    if perp is not None and float(lateral) > 0:
        px, py = perp
        candidates.append(
            Point2((primary.x + px * float(lateral), primary.y + py * float(lateral)))
        )
        candidates.append(
            Point2((primary.x - px * float(lateral), primary.y - py * float(lateral)))
        )

    def _clearance(p: Point2) -> float:
        if not threats:
            return 0.0
        best = float("inf")
        for e in threats:
            try:
                best = min(best, float(e.distance_to(p)))
            except (TypeError, ValueError):
                continue
        return best if best < float("inf") else 0.0

    return max(candidates, key=_clearance)


def unit_vitality(unit: Any) -> float:
    """Current health + shields (0 if unknown)."""
    health = _safe_float(getattr(unit, "health", None), 0.0)
    shield = _safe_float(getattr(unit, "shield", None), 0.0)
    return max(0.0, health + shield)


def unit_effective_hp(unit: Any) -> float:
    """Vitality scaled by armor as a soft EHP proxy."""
    vit = unit_vitality(unit)
    armor = _safe_float(getattr(unit, "armor", None), 0.0)
    armor_up = _safe_float(getattr(unit, "armor_upgrade_level", None), 0.0)
    return vit * (1.0 + _ARMOR_EHP_FACTOR * (armor + armor_up))


def _majority_has_attr(units: Sequence[Any], flag_name: str) -> bool:
    if not units:
        return False
    hits = 0
    for u in units:
        if bool(getattr(u, flag_name, False)):
            hits += 1
    return hits * 2 >= len(units)


def unit_effective_dps(
    unit: Any,
    *,
    opposing: Sequence[Any] = (),
) -> float:
    """
    Ground DPS with bunker floor and soft bonus vs opposing majority attr.

    Enemy bunker cargo is not readable — bunkers get ``_BUNKER_DPS_FLOOR``.
    """
    dps = _safe_float(getattr(unit, "ground_dps", None), 0.0)
    if dps <= 0:
        dps = _safe_float(getattr(unit, "air_dps", None), 0.0)
    if getattr(unit, "type_id", None) == UnitTypeId.BUNKER:
        dps = max(dps, _BUNKER_DPS_FLOOR)
    if dps <= 0:
        dps = _DEFAULT_GROUND_DPS

    bonus = getattr(unit, "bonus_damage", None)
    if (
        opposing
        and isinstance(bonus, tuple)
        and len(bonus) >= 2
        and bonus[1] is not None
    ):
        attr_name = str(bonus[1])
        flag = _BONUS_ATTR_FLAGS.get(attr_name)
        if flag and _majority_has_attr(opposing, flag):
            dps += max(0.0, _safe_float(bonus[0], 0.0))
    return dps


def unit_combat_power(
    unit: Any,
    *,
    opposing: Sequence[Any] = (),
) -> float:
    """Single-unit fight power: effective DPS × soft EHP."""
    return unit_effective_dps(unit, opposing=opposing) * unit_effective_hp(unit)


def side_combat_power(
    units: Sequence[Any],
    *,
    opposing: Sequence[Any] = (),
) -> float:
    """Sum of :func:`unit_combat_power` over ``units``."""
    return sum(unit_combat_power(u, opposing=opposing) for u in units)


def max_weapon_range(units: Sequence[Any]) -> float:
    """Max weapon range on the side (0 if empty)."""
    if not units:
        return 0.0
    return max(unit_weapon_range(u) for u in units)


def approach_range_factor(own_units: Sequence[Any], enemies: Sequence[Any]) -> float:
    """
    Scale own power down when enemies out-range us (approach under fire).

    ``factor = 1 / (1 + gap / 8)`` with ``gap = max(0, enemy_range - own_range)``.
    Covers Marine, Colossus, and sieged tanks via live ``ground_range``.
    """
    gap = max(0.0, max_weapon_range(enemies) - max_weapon_range(own_units))
    return 1.0 / (1.0 + gap / _APPROACH_RANGE_SCALE)


def melee_surround_factor(own_count: int, enemy_count: int) -> float:
    """
    Extra power for melee surround (many bodies on few targets).

    Only applied when our pack is melee-ranged; surplus capped so a blob is
    not treated as infinitely strong.
    """
    if enemy_count <= 0 or own_count <= 0:
        return 1.0
    surplus = max(0, int(own_count) - int(enemy_count))
    return 1.0 + _SURROUND_BONUS_PER * min(_SURROUND_BONUS_CAP, surplus)


def unit_move_speed(unit: Any) -> float:
    """
    Effective movement speed.

    Prefers ``real_speed`` (includes Metabolic Boost / stim / charge). Falls
    back to base ``movement_speed``, then a sane default.
    """
    for attr in ("real_speed", "movement_speed"):
        raw = _safe_float(getattr(unit, attr, None), 0.0)
        if raw > 0:
            return raw
    return _DEFAULT_MOVE_SPEED


def side_avg_move_speed(units: Sequence[Any]) -> float:
    if not units:
        return _DEFAULT_MOVE_SPEED
    return sum(unit_move_speed(u) for u in units) / float(len(units))


def speed_matchup_factor(own_units: Sequence[Any], enemies: Sequence[Any]) -> float:
    """
    Scale own power by relative move speed.

    Faster packs (speed-lings vs Zealot) surround and chase → bonus.
    Slower packs (no-speed lings vs Hellion) get kited → heavy penalty.
    """
    if not own_units or not enemies:
        return 1.0
    own = side_avg_move_speed(own_units)
    enemy = side_avg_move_speed(enemies)
    ratio = own / max(enemy, 0.05)
    if ratio >= 1.0:
        return 1.0 + min(_SPEED_FASTER_CAP, (ratio - 1.0) * _SPEED_FASTER_GAIN)
    # ratio<1: concave penalty so slight deficits hurt and Hellion kite is harsh
    return max(_SPEED_SLOWER_FLOOR, ratio**1.6)


def adjusted_own_fight_power(
    ready: Sequence[Any],
    enemies: Sequence[Any],
) -> float:
    """Own side power after approach, surround, and move-speed adjustments."""
    raw = side_combat_power(ready, opposing=enemies)
    factor = approach_range_factor(ready, enemies)
    speed = speed_matchup_factor(ready, enemies)
    if _is_melee_pack(ready):
        surround = melee_surround_factor(len(ready), len(enemies))
        # Can't surround what you cannot catch — dampen surplus when slower.
        if speed < 1.0:
            surround = 1.0 + (surround - 1.0) * speed
        factor *= surround
    factor *= speed
    return raw * factor


def select_attack_target(
    enemies: Sequence[Any],
    *,
    from_pos: Any,
    ready: Sequence[Any] = (),
) -> Optional[Any]:
    """
    Prefer unit-like targets (incl. bunkers), then other buildings.

    Among a tier, pick the closest to ``from_pos``.
    Prefer :func:`select_squad_focus_target` for pack-wide focus fire.
    Skips flyers the pack cannot shoot when ``ready`` is provided.
    """
    if not enemies or from_pos is None:
        return None
    usable = [e for e in enemies if not _is_ignored_enemy_morph(e)]
    if ready:
        usable = filter_attackable_enemies(usable, ready)
    if not usable:
        return None
    unit_like = [e for e in usable if _is_unit_priority_target(e)]
    if unit_like:
        return min(unit_like, key=lambda e: e.distance_to(from_pos))
    buildings = [e for e in usable if _is_building_target(e)]
    if buildings:
        return min(buildings, key=lambda e: e.distance_to(from_pos))
    # Fallback: anything else (e.g. unclassified) except eggs/cocoons.
    return min(usable, key=lambda e: e.distance_to(from_pos))


def resolve_unit_attack_target(
    unit: Any,
    wanted: Optional[Any],
    enemies: Sequence[Any],
    *,
    radius: float = _FOCUS_PICK_RADIUS,
) -> Optional[Any]:
    """
    Last gate before ``unit.attack(target)`` — never return an unhittable flyer.

    ``wanted`` (focus / harass / local pick) is kept when this unit can damage
    it. Otherwise the unit takes the closest attackable ground mobile, else
    the closest attackable building, within ``radius`` of itself. ``None``
    means "nothing here for you" — the caller attack-moves to a point so the
    unit stays with the pack instead of chasing air.
    """
    if wanted is not None and unit_can_hit_enemy(unit, wanted):
        return wanted
    pos = getattr(unit, "position", None)
    if not isinstance(pos, Point2):
        return None
    near: List[Any] = []
    for e in enemies:
        if e is wanted or _is_broodling(e):
            continue
        if not unit_can_hit_enemy(unit, e):
            continue
        dist = _unit_distance(e, pos)
        if dist is None or dist > radius:
            continue
        near.append(e)
    if not near:
        return None
    return select_attack_target(near, from_pos=pos, ready=[unit])


def _unit_by_tag(units: Sequence[Any], tag: Optional[int]) -> Optional[Any]:
    if tag is None:
        return None
    for u in units:
        if getattr(u, "tag", None) is not None and int(u.tag) == int(tag):
            health = getattr(u, "health", None)
            if health is not None and _safe_float(health, 0.0) <= 0:
                continue
            return u
    return None


def enemy_neighbor_count(
    enemy: Any,
    enemies: Sequence[Any],
    *,
    radius: float = _ISOLATION_RADIUS,
) -> int:
    """How many other combatants sit near ``enemy`` (clump size − 1)."""
    pos = getattr(enemy, "position", None)
    if not isinstance(pos, Point2):
        return 0
    own_tag = getattr(enemy, "tag", None)
    count = 0
    for other in enemies:
        if other is enemy:
            continue
        if own_tag is not None and getattr(other, "tag", None) == own_tag:
            continue
        if not _is_enemy_combatant(other):
            continue
        other_pos = getattr(other, "position", None)
        if not isinstance(other_pos, Point2):
            continue
        if float(pos.distance_to(other_pos)) <= radius:
            count += 1
    return count


def _is_melee_pack(ready: Sequence[Any]) -> bool:
    return max_weapon_range(ready) <= _MELEE_RANGE_THRESHOLD


def _point_near_segment(
    point: Point2,
    a: Point2,
    b: Point2,
    *,
    radius: float,
) -> bool:
    """True when ``point`` lies near the line segment ``a``→``b``."""
    abx = b.x - a.x
    aby = b.y - a.y
    len2 = abx * abx + aby * aby
    if len2 < 1e-6:
        return float(point.distance_to(a)) <= radius
    t = ((point.x - a.x) * abx + (point.y - a.y) * aby) / len2
    t = max(0.0, min(1.0, t))
    closest = Point2((a.x + t * abx, a.y + t * aby))
    return float(point.distance_to(closest)) <= radius


def is_screened_by_peers(
    enemy: Any,
    peers: Sequence[Any],
    anchor: Point2,
    *,
    corridor: float = 3.5,
) -> bool:
    """
    True when another combatant sits between our pack and ``enemy``.

    Stops melee from pathing around a Marine/Marauder ball to stab a Hellion
    that is standing behind them.
    """
    epos = getattr(enemy, "position", None)
    if not isinstance(epos, Point2):
        return False
    e_dist = float(epos.distance_to(anchor))
    own_tag = getattr(enemy, "tag", None)
    for other in peers:
        if other is enemy:
            continue
        if own_tag is not None and getattr(other, "tag", None) == own_tag:
            continue
        if not _is_enemy_combatant(other):
            continue
        opos = getattr(other, "position", None)
        if not isinstance(opos, Point2):
            continue
        if float(opos.distance_to(anchor)) + 0.75 >= e_dist:
            continue
        if _point_near_segment(opos, anchor, epos, radius=corridor):
            return True
    return False


def _focus_score(
    enemy: Any,
    *,
    anchor: Point2,
    peers: Sequence[Any],
    melee: bool,
) -> Tuple[float, float, float, float]:
    """
    Lower is better.

    Melee: hit the near face of the enemy group first (never dive past a
    screen for a Hellion behind). Then fewer neighbors, then low HP.
    Ranged: prefer low HP (focus fire to delete) then close.
    """
    pos = getattr(enemy, "position", None)
    dist = float(pos.distance_to(anchor)) if isinstance(pos, Point2) else 1e9
    vit = unit_vitality(enemy)
    if melee:
        screened = 1.0 if is_screened_by_peers(enemy, peers, anchor) else 0.0
        neighbors = float(enemy_neighbor_count(enemy, peers))
        return (screened, dist, neighbors, vit)
    return (vit, dist, 0.0, 0.0)


def select_squad_focus_target(
    enemies: Sequence[Any],
    ready: Sequence[Any],
    *,
    sticky_tag: Optional[int] = None,
) -> Optional[Any]:
    """
    One shared focus for the whole ready pack (army-vs-army).

    Keeps ``sticky_tag`` while that enemy still exists. Otherwise:
    unit-like before buildings; melee prefers isolated/low-HP; ranged
    prefers lowest vitality so the pack deletes one target together.

    Never focuses flyers the pack cannot shoot (Broodlord vs Roach/Ling).

    Prefer :func:`select_objective_focus` + :func:`assign_attack_targets` when
    sieging bases so workers do not pull the whole army off a Nexus.
    """
    if not enemies:
        return None

    hit_able = filter_attackable_enemies(enemies, ready)
    if not hit_able:
        return None

    sticky = _unit_by_tag(hit_able, sticky_tag)
    if sticky is not None and not any(
        _is_unit_priority_target(e) for e in hit_able
    ):
        # Only buildings left — stick to the building focus if still alive.
        return sticky

    anchor = _centroid(ready)
    if anchor is None:
        # No pack geometry — fall back to closest-to-first unit.
        from_pos = getattr(ready[0], "position", None) if ready else None
        return select_attack_target(hit_able, from_pos=from_pos, ready=ready)

    unit_like = [e for e in hit_able if _is_unit_priority_target(e)]
    pool = unit_like
    if not pool:
        pool = [e for e in hit_able if _is_building_target(e)] or list(hit_able)

    near = []
    for e in pool:
        pos = getattr(e, "position", None)
        if isinstance(pos, Point2) and float(pos.distance_to(anchor)) <= _FOCUS_PICK_RADIUS:
            near.append(e)
    candidates = near if near else pool
    melee = _is_melee_pack(ready)
    peers = unit_like if unit_like else candidates

    # Keep sticky only while it is still a near-face target (not screened).
    if sticky is not None and _is_unit_priority_target(sticky):
        if sticky in candidates and not (
            melee and is_screened_by_peers(sticky, peers, anchor)
        ):
            return sticky

    return min(
        candidates,
        key=lambda e: _focus_score(e, anchor=anchor, peers=peers, melee=melee),
    )


def _is_worker(unit: Any) -> bool:
    return getattr(unit, "type_id", None) in _WORKER_TYPES


def _is_townhall(unit: Any) -> bool:
    return getattr(unit, "type_id", None) in _TOWNHALL_TYPES


def unit_vitality_frac(unit: Any) -> float:
    """Current (HP+shield) / max, or 1.0 when unknown."""
    vit = unit_vitality(unit)
    hmax = _safe_float(getattr(unit, "health_max", None), 0.0)
    smax = _safe_float(getattr(unit, "shield_max", None), 0.0)
    mx = hmax + smax
    if mx <= 1e-6:
        return 1.0 if vit <= 0 else 1.0
    return max(0.0, min(1.0, vit / mx))


def _is_damaged(unit: Any, *, thresh: float = 0.999) -> bool:
    return unit_vitality_frac(unit) < thresh


def _is_siege_objective(unit: Any) -> bool:
    """Townhalls / static buildings we want to finish before chasing mobiles."""
    if _is_townhall(unit):
        return True
    return _is_building_target(unit)


def detachment_size_for_target(
    enemy: Any,
    attackers: Sequence[Any],
) -> int:
    """
    How many attackers to peel for ``enemy`` (rest keep the base objective).

    Workers → 3–4. Combat units → type minimum or enough fight power, capped
    so at least half the pack can stay on a building objective.
    """
    n_atk = len(attackers)
    if n_atk <= 0 or enemy is None:
        return 0
    if _is_worker(enemy):
        return min(_DETACH_WORKER, n_atk)
    if _is_siege_objective(enemy) and not (
        getattr(enemy, "type_id", None) in _UNIT_LIKE_STRUCTURES
    ):
        return n_atk

    type_min = _DETACH_TYPE_MIN.get(
        getattr(enemy, "type_id", None), _DETACH_DEFAULT_COMBAT
    )
    # Grow until fight-power says we win, then respect type floor.
    need = type_min
    for n in range(1, n_atk + 1):
        squad = list(attackers)[:n]
        if has_local_advantage(squad, [enemy]):
            need = max(type_min, n)
            break
    else:
        need = n_atk
    # Leave room on the objective when the pack is large.
    max_peel = max(1, int(n_atk * (1.0 - _DETACH_KEEP_ON_OBJECTIVE_FRAC)))
    return max(1, min(need, max_peel, n_atk))


def nearby_enemy_combat_threats(
    enemies: Sequence[Any],
    ready: Sequence[Any],
    *,
    radius: float = _FOCUS_PICK_RADIUS,
) -> List[Any]:
    """
    Non-worker combatants near the pack (Roaches, Queens, Stalkers, …).

    Workers alone do not count — those stay harass peels while sieging.
    Speed-ling packs also ignore Zealots (run by to the mineral line).
    """
    skip_zealot = _is_melee_pack(ready)
    anchor = _centroid(ready)
    if anchor is None and ready:
        anchor = getattr(ready[0], "position", None)
    if not isinstance(anchor, Point2):
        return []
    threats: List[Any] = []
    for e in enemies:
        if _is_worker(e):
            continue
        if skip_zealot and _is_ling_runby_ignore(e):
            continue
        if not _is_unit_priority_target(e):
            continue
        pos = getattr(e, "position", None)
        if not isinstance(pos, Point2):
            continue
        if float(pos.distance_to(anchor)) <= radius:
            threats.append(e)
            continue
        for u in ready:
            try:
                if float(u.distance_to(e)) <= radius:
                    threats.append(e)
                    break
            except (TypeError, ValueError):
                continue
    return threats


def nearby_broodlings(
    enemies: Sequence[Any],
    ready: Sequence[Any],
    *,
    radius: float = _BROODLING_PULLBACK_RADIUS,
) -> List[Any]:
    """Broodlings near the pack (timed summons after a building dies)."""
    anchor = _centroid(ready)
    if anchor is None and ready:
        anchor = getattr(ready[0], "position", None)
    if not isinstance(anchor, Point2):
        return []
    near: List[Any] = []
    for e in enemies:
        if not _is_broodling(e):
            continue
        pos = getattr(e, "position", None)
        if not isinstance(pos, Point2):
            continue
        if float(pos.distance_to(anchor)) <= radius:
            near.append(e)
            continue
        for u in ready:
            try:
                if float(u.distance_to(e)) <= radius:
                    near.append(e)
                    break
            except (TypeError, ValueError):
                continue
    return near


# Commit-dive (force_forward): only hard-target units inside the enemy MAIN.
# Outer natural buildings/workers used to steal the march and park the pack.
_FORCE_FORWARD_OBJECTIVE_RADIUS = 22.0
# Once a ling is this close to a main-base worker, always hard-attack it
# (do not Zealot-kite off a free kill at its feet).
_FORCE_FORWARD_WORKER_STRIKE_RADIUS = 3.5


def _near_objective(
    unit: Any,
    objective: Optional[Point2],
    *,
    radius: float = _FORCE_FORWARD_OBJECTIVE_RADIUS,
) -> bool:
    if not isinstance(objective, Point2):
        return True
    pos = getattr(unit, "position", None)
    if not isinstance(pos, Point2):
        return False
    return float(pos.distance_to(objective)) <= float(radius)


def select_worker_harass_focus(
    enemies: Sequence[Any],
    ready: Sequence[Any],
    *,
    home: Optional[Point2] = None,
    objective: Optional[Point2] = None,
) -> Optional[Any]:
    """Pick a mineral-line worker for a speed-ling dive / run-by.

    With ``objective`` (enemy main): prefer workers in that base — never the
    outer natural line that sits between us and the dive target.
    Without: classic outer-from-home ordering.
    """
    workers = [e for e in enemies if _is_worker(e)]
    if not workers:
        return None
    if isinstance(objective, Point2):
        near = [w for w in workers if _near_objective(w, objective)]
        pool = near if near else []
        if not pool:
            return None
        return min(
            pool,
            key=lambda e: float(e.position.distance_to(objective)),
        )
    pack = _centroid(ready)
    ref = home if isinstance(home, Point2) else pack
    ordered = order_outer_targets(workers, ref=ref)
    return ordered[0] if ordered else workers[0]


def select_objective_focus(
    enemies: Sequence[Any],
    ready: Sequence[Any],
    *,
    sticky_tag: Optional[int] = None,
    home: Optional[Point2] = None,
    objective: Optional[Point2] = None,
) -> Optional[Any]:
    """
    Main siege / army objective.

    Speed-ling packs: prefer enemy workers (run by Zealots) for economic damage.
    Otherwise when combat units are nearby, ignore buildings and focus the army
    fight. With no nearby combat threats: finish damaged buildings, then outer
    buildings closest to our base.

    When ``objective`` is set (ling ``force_forward`` dive on the enemy main),
    only hard-target workers/buildings near that point — a visible natural
    must not become the focus or the pack camps the expo forever.

    Flyers the pack cannot shoot are dropped up front — that includes lifted
    Terran buildings, which would otherwise win the "closest building" pick.
    """
    if not enemies:
        return None
    enemies = filter_attackable_enemies(enemies, ready)
    if not enemies:
        return None

    dive_main = isinstance(objective, Point2)

    # Timing ling rush: always prefer workers over buildings. Sitting on a
    # Nexus/Hatch while probes mine was wrong — economic damage is the goal.
    # Zealots (etc.) are still ignored as sticky fight targets below.
    if _is_melee_pack(ready):
        worker = select_worker_harass_focus(
            enemies, ready, home=home, objective=objective
        )
        if worker is not None:
            return worker
        if dive_main:
            # No main-base workers in vision yet — keep marching; do not latch
            # onto a natural nexus / Zealot screen along the path.
            near_bld = [
                e
                for e in enemies
                if _is_building_target(e) and _near_objective(e, objective)
            ]
            if near_bld:
                return min(
                    near_bld,
                    key=lambda e: float(e.position.distance_to(objective)),
                )
            return None

    # Only count combatants we can actually shoot — a Broodlord alone must not
    # become the focus for a ground-only Roach/Ling pack.
    combat_threats = [
        e
        for e in nearby_enemy_combat_threats(enemies, ready)
        if pack_can_hit_enemy(ready, e)
        and (not dive_main or _near_objective(e, objective))
    ]
    if combat_threats:
        sticky = _unit_by_tag(enemies, sticky_tag)
        # Drop building stickiness while an army fight is on.
        combat_sticky = sticky_tag
        if sticky is not None and _is_siege_objective(sticky):
            combat_sticky = None
        # Melee packs: never sticky-focus a Zealot during a run-by.
        if sticky is not None and _is_melee_pack(ready) and _is_ling_runby_ignore(
            sticky
        ):
            combat_sticky = None
        # Drop sticky onto an unattackable flyer (Broodlord vs no AA).
        if sticky is not None and not pack_can_hit_enemy(ready, sticky):
            combat_sticky = None
        if sticky is not None and dive_main and not _near_objective(
            sticky, objective
        ):
            combat_sticky = None
        pool = combat_threats if dive_main else enemies
        return select_squad_focus_target(
            pool, ready, sticky_tag=combat_sticky
        )

    sticky = _unit_by_tag(enemies, sticky_tag)
    if sticky is not None and pack_can_hit_enemy(ready, sticky):
        if not dive_main or _near_objective(sticky, objective):
            if _is_siege_objective(sticky):
                return sticky
            if not _is_worker(sticky) and not _is_broodling(sticky):
                # Keep finishing a damaged combatant; otherwise re-evaluate.
                if _is_damaged(sticky) or not any(
                    _is_siege_objective(e) for e in enemies
                ):
                    return sticky

    pack_anchor = _centroid(ready)
    if pack_anchor is None and ready:
        pack_anchor = getattr(ready[0], "position", None)
    # Prefer buildings on the approach from our base (outer rim first) —
    # unless diving the main, then only buildings at the objective.
    if dive_main:
        ref = objective
        bld_pool = [
            e
            for e in enemies
            if _is_building_target(e) and _near_objective(e, objective)
        ]
    else:
        ref = home if isinstance(home, Point2) else pack_anchor
        bld_pool = [e for e in enemies if _is_building_target(e)]

    def _closest(pool: Sequence[Any]) -> Optional[Any]:
        if not pool:
            return None
        if not isinstance(ref, Point2):
            return pool[0]
        return min(pool, key=lambda e: float(e.distance_to(ref)))

    damaged_bld = [e for e in bld_pool if _is_damaged(e)]
    if damaged_bld:
        return _closest(damaged_bld)
    if bld_pool:
        return _closest(bld_pool)

    if dive_main:
        return None
    return select_squad_focus_target(enemies, ready, sticky_tag=sticky_tag)


def _siege_tier(unit: Any) -> int:
    """All-in siege order: 0 townhall, 1 production / tech, 2 everything else."""
    if _is_townhall(unit):
        return 0
    if getattr(unit, "type_id", None) in _PRODUCTION_TYPES:
        return 1
    return 2


# Buildings within this of the attack objective (enemy main) count as "main".
_MAIN_SIEGE_RADIUS = 22.0


def select_all_in_objective(
    enemies: Sequence[Any],
    ready: Sequence[Any],
    *,
    sticky_tag: Optional[int] = None,
    objective: Optional[Point2] = None,
) -> Optional[Any]:
    """
    Building the whole all-in pack razes next, or ``None`` if none is known.

    Unlike :func:`select_objective_focus`, mobile army nearby does NOT pull
    the pack off the base — defenders are answered per unit by return fire
    (:func:`select_local_acquire_target` with ``return_fire=True``).

    When ``objective`` is the enemy main (PUSH_MAIN / L22): **main-base
    buildings first** (townhalls, then production). Do not sticky-siege a
    natural while the main townhall still stands.

    - Keeps ``sticky_tag`` while that building stands — unless it is an expo
      and the main still has a townhall / buildings.
    - Else buildings near the pack; among those townhalls, then production /
      tech, then the rest; ties go to the closest.
    - Flying (lifted) buildings the pack cannot shoot are never picked.
    """
    buildings = [
        e
        for e in filter_attackable_enemies(enemies, ready)
        if _is_building_target(e)
    ]
    if not buildings:
        return None

    def _near_objective(e: Any, center: Point2) -> bool:
        pos = getattr(e, "position", None)
        if not isinstance(pos, Point2):
            return False
        return float(pos.distance_to(center)) <= _MAIN_SIEGE_RADIUS

    main_pool: List[Any] = []
    if isinstance(objective, Point2):
        main_pool = [b for b in buildings if _near_objective(b, objective)]
        main_ths = [b for b in main_pool if _is_townhall(b)]
        if main_ths:
            # Living main townhall always wins over expos / sticky natural.
            anchor = _centroid(ready)
            if anchor is None and ready:
                anchor = getattr(ready[0], "position", None)

            def _d_main(e: Any) -> float:
                if not isinstance(anchor, Point2):
                    return float(e.position.distance_to(objective))
                dist = _unit_distance(e, anchor)
                return dist if dist is not None else 1e9

            return min(main_ths, key=_d_main)
        if main_pool:
            # Main site still has buildings — finish them before expos.
            sticky = _unit_by_tag(main_pool, sticky_tag)
            if sticky is not None:
                return sticky
            anchor = _centroid(ready)
            if anchor is None and ready:
                anchor = getattr(ready[0], "position", None)

            def _d_mp(e: Any) -> float:
                if not isinstance(anchor, Point2):
                    return 0.0
                dist = _unit_distance(e, anchor)
                return dist if dist is not None else 1e9

            return min(main_pool, key=lambda b: (_siege_tier(b), _d_mp(b)))

    sticky = _unit_by_tag(buildings, sticky_tag)
    if sticky is not None:
        return sticky

    anchor = _centroid(ready)
    if anchor is None and ready:
        anchor = getattr(ready[0], "position", None)

    def _dist(e: Any) -> float:
        if not isinstance(anchor, Point2):
            return 0.0
        dist = _unit_distance(e, anchor)
        return dist if dist is not None else 1e9

    near = [b for b in buildings if _dist(b) <= _FOCUS_PICK_RADIUS]
    pool = near if near else buildings
    return min(pool, key=lambda b: (_siege_tier(b), _dist(b)))


def front_units_in_contact(
    ready: Sequence[Any],
    enemies: Sequence[Any],
    *,
    toward: Optional[Point2],
    radius: float = _ENGAGE_RADIUS,
) -> bool:
    """
    True once the tip of the all-in pack reached something it can attack.

    Counts attackable army and buildings (not workers / summons / flyers the
    pack cannot shoot). Only the forward group is sampled so a newborn unit
    at home next to an enemy scout does not count as "the wave arrived".
    """
    if not ready:
        return False
    front = front_engage_group(ready, toward) if toward is not None else list(ready)
    for e in enemies:
        if _is_worker(e) or _is_broodling(e) or _is_ignored_enemy_morph(e):
            continue
        if not pack_can_hit_enemy(ready, e):
            continue
        for u in front:
            dist = _unit_distance(u, e)
            if dist is not None and dist <= radius:
                return True
    return False


def all_in_is_hopeless(
    ready: Sequence[Any],
    enemies: Sequence[Any],
    *,
    radius: float = _ENGAGE_RADIUS,
) -> bool:
    """
    True when the units actually fighting are completely outclassed.

    Only attackable combatants count (a Broodlord over a Roach pack can never
    make the siege "hopeless" — we cannot fight it either way), and only the
    bodies in the fight bubble are weighed, so fresh units still at home do
    not hide a front that is being deleted.
    """
    foes = [
        e
        for e in enemies
        if _is_enemy_combatant(e) and pack_can_hit_enemy(ready, e)
    ]
    if not foes or not ready:
        return False

    def _near(a: Any, b: Any) -> bool:
        dist = _unit_distance(a, b)
        return dist is not None and dist <= radius

    front = [u for u in ready if any(_near(u, e) for e in foes)]
    if not front:
        return False
    engaged = [e for e in foes if any(_near(u, e) for u in front)]
    return is_hopeless_fight(front, engaged)


def _harass_still_relevant(
    harass: Any,
    ready: Sequence[Any],
    primary: Optional[Any],
) -> bool:
    """Sticky peel only while still near the pack or the siege objective."""
    pos = getattr(harass, "position", None)
    if not isinstance(pos, Point2):
        return False
    anchor = _centroid(ready)
    if isinstance(anchor, Point2) and float(pos.distance_to(anchor)) <= _FOCUS_PICK_RADIUS:
        return True
    primary_pos = getattr(primary, "position", None) if primary is not None else None
    if isinstance(primary_pos, Point2) and float(
        pos.distance_to(primary_pos)
    ) <= _HARASS_NEAR_OBJECTIVE:
        return True
    return False


def select_harass_target(
    enemies: Sequence[Any],
    ready: Sequence[Any],
    primary: Optional[Any],
) -> Optional[Any]:
    """
    Optional peel target while sieging: workers / combatants near the objective.

    Prefer mineral-line targets next to the townhall over chasing an isolated
    scout across the map. Only when ``primary`` is a building/townhall.
    """
    if primary is None or not _is_siege_objective(primary):
        return None
    anchor = _centroid(ready)
    if anchor is None:
        return None
    primary_pos = getattr(primary, "position", None)

    mobiles = []
    for e in enemies:
        if e is primary:
            continue
        if _is_siege_objective(e) and not (
            getattr(e, "type_id", None) in _UNIT_LIKE_STRUCTURES
        ):
            continue
        if bool(getattr(e, "is_structure", False)) and not (
            getattr(e, "type_id", None) in _UNIT_LIKE_STRUCTURES
        ):
            continue
        # Never peel onto flyers the pack cannot shoot (Broodlord).
        if not pack_can_hit_enemy(ready, e):
            continue
        pos = getattr(e, "position", None)
        if not isinstance(pos, Point2):
            continue
        if float(pos.distance_to(anchor)) > _FOCUS_PICK_RADIUS:
            continue
        mobiles.append(e)
    if not mobiles:
        return None

    # Mineral line / defenders at the base first; fall back to pack-local.
    near_obj: List[Any] = []
    if isinstance(primary_pos, Point2):
        near_obj = [
            m
            for m in mobiles
            if float(m.position.distance_to(primary_pos)) <= _HARASS_NEAR_OBJECTIVE
        ]
    pool_src = near_obj if near_obj else mobiles
    workers = [m for m in pool_src if _is_worker(m)]
    pool = workers if workers else pool_src

    def _harass_key(e: Any) -> Tuple[float, float, float, float]:
        epos = getattr(e, "position", None)
        dist_obj = (
            float(epos.distance_to(primary_pos))
            if isinstance(epos, Point2) and isinstance(primary_pos, Point2)
            else 1e9
        )
        dist_pack = float(e.distance_to(anchor))
        return (
            0.0 if _is_worker(e) else 1.0,
            dist_obj,
            unit_vitality(e),
            dist_pack,
        )

    return min(pool, key=_harass_key)


def select_local_acquire_target(
    unit: Any,
    enemies: Sequence[Any],
    *,
    assigned: Optional[Any] = None,
    return_fire: bool = False,
) -> Optional[Any]:
    """
    Stop-and-fight target in bump range so hard building orders do not walk
    through enemy army while taking free damage.

    Workers stay on the sized harass peel (otherwise the whole pack abandons
    the townhall whenever drones sit on the mineral line). Static buildings
    stay on the siege assignment.

    ``return_fire`` (all-in siege): also answer anything that has this unit in
    its weapon range — ranged defenders, Zealots, armed buildings (cannon /
    spine) and Broodlings in bump range. The reach is the shooter's range plus
    a small slack, so units fight back without being dragged off the base.
    """
    pos = getattr(unit, "position", None)
    if not isinstance(pos, Point2) or not enemies:
        return None
    own_range = _safe_float(getattr(unit, "ground_range", None), 0.1)
    reach = max(_LOCAL_ACQUIRE_RADIUS, own_range + 0.75)

    skip_zealot = _is_fragile_melee(unit) and not return_fire
    mobiles: List[Any] = []
    for e in enemies:
        if e is assigned and not _is_siege_objective(assigned):
            continue
        if _is_worker(e) or _is_ignored_enemy_morph(e):
            continue
        if _is_broodling(e) and not return_fire:
            continue
        if _is_building_target(e) and not (
            return_fire and unit_can_attack_ground(e)
        ):
            continue
        # Never bump-acquire flyers this unit cannot shoot (Broodlord).
        if not unit_can_hit_enemy(unit, e):
            continue
        # Speed lings: do not stop-and-fight Zealots while running to workers.
        if skip_zealot and _is_ling_runby_ignore(e):
            continue
        try:
            dist = float(unit.distance_to(e))
        except (TypeError, ValueError):
            epos = getattr(e, "position", None)
            if not isinstance(epos, Point2):
                continue
            dist = float(pos.distance_to(epos))
        e_reach = reach
        if return_fire and not _is_broodling(e):
            e_reach = max(
                reach, enemy_weapon_range(e) + _ALL_IN_RETURN_FIRE_SLACK
            )
        if dist > e_reach:
            continue
        mobiles.append(e)
    if not mobiles:
        return None

    return min(
        mobiles,
        key=lambda e: (unit_vitality(e), float(unit.distance_to(e))),
    )


def order_outer_targets(
    targets: Sequence[Any],
    *,
    ref: Optional[Point2],
) -> List[Any]:
    """Sort targets so the rim facing ``ref`` (own base / pack) comes first."""
    if not targets:
        return []
    if not isinstance(ref, Point2):
        return list(targets)

    def _key(e: Any) -> Tuple[float, float]:
        pos = getattr(e, "position", None)
        if not isinstance(pos, Point2):
            return (1e9, 0.0)
        return (float(pos.distance_to(ref)), unit_vitality(e))

    return sorted(targets, key=_key)


def assign_worker_squads(
    attackers: Sequence[Any],
    workers: Sequence[Any],
    *,
    ref: Optional[Point2] = None,
    squad_size: int = _WORKER_SQUAD_SIZE,
) -> Dict[int, Any]:
    """
    Split the pack into small squads, each hard-targeting one outer worker.

    Avoids the whole blob diving the middle of a mineral line.
    """
    out: Dict[int, Any] = {}
    if not attackers or not workers:
        return out
    ordered_workers = order_outer_targets(workers, ref=ref)
    remaining = list(attackers)
    for worker in ordered_workers:
        if not remaining:
            break
        wpos = getattr(worker, "position", None)
        if isinstance(wpos, Point2):
            remaining.sort(
                key=lambda u: float(
                    getattr(u, "position", wpos).distance_to(wpos)
                )
            )
        squad = remaining[: max(1, int(squad_size))]
        remaining = remaining[len(squad) :]
        for u in squad:
            tag = getattr(u, "tag", None)
            if tag is not None:
                out[int(tag)] = worker
    if remaining and ordered_workers:
        spill = ordered_workers[0]
        for u in remaining:
            tag = getattr(u, "tag", None)
            if tag is not None:
                out[int(tag)] = spill
    return out


_EXPO_WATCH_ISOLATED_WORKER_RADIUS = 10.0
_EXPO_WATCH_ARMY_LEFT_BASE = 28.0
_EXPO_WATCH_SHADOW_DIST = 14.0  # keep this far from army centroid
_EXPO_WATCH_TIP_KEEP_OUT = 9.0  # tip never stands this close to melee combat
_EXPO_WATCH_RANGE_MARGIN = 5.0  # extra gap vs Stalker/Adept/Marine range
_EXPO_WATCH_MOVE_HYSTERESIS = 2.5  # skip re-move when already near dest
_EXPO_WATCH_FLEE_STEP = 12.0
_EXPO_ATTACK_COMMIT_MIN = 3
_EXPO_ATTACK_COMMIT_FRAC = 0.45  # nearer our half of the map axis
# Abort a force_forward main dive once Zealots/Adepts are in reach of the pack.
_FORCE_FORWARD_ABORT_RADIUS = 14.0


def _issue_move_if_far(
    do: Any,
    unit: Any,
    dest: Point2,
    *,
    radius: float = _EXPO_WATCH_MOVE_HYSTERESIS,
) -> None:
    """
    Move only when far from ``dest``.

    Per-frame ``move`` soft-locks units so they never auto-attack a Zealot that
    walks into the pack (classic run-by wipe).
    """
    if not isinstance(dest, Point2):
        return
    pos = getattr(unit, "position", None)
    if isinstance(pos, Point2) and float(pos.distance_to(dest)) <= float(radius):
        return
    do(unit.move(dest))


def _is_zergling_unit(unit: Any) -> bool:
    tid = getattr(unit, "type_id", None)
    name = str(getattr(tid, "name", tid) or "").upper()
    return tid in (UnitTypeId.ZERGLING, UnitTypeId.ZERGLINGBURROWED) or (
        "ZERGLING" in name and "BANELING" not in name
    )


def _is_force_forward_diver(unit: Any) -> bool:
    """Lings + Banelings join the worker dive / FE flood; Roaches stay home (L18)."""
    return _is_zergling_unit(unit) or _is_baneling(unit)


def force_forward_dive_floor(enemies: Sequence[Any]) -> int:
    """
    Minimum dive bodies before leaving home.

    Always ≥ ``_MIN_TIMING_ENGAGE_COUNT`` (6). When enemy combat is visible,
    require at least that many divers (capped at ``_MIN_ENGAGE_COUNT``) so
    2-ling SCV taps and tip-trickles never leave.
    """
    combat_n = sum(
        1
        for e in enemies
        if _is_enemy_combatant(e) and not _is_worker(e)
    )
    return max(
        _MIN_TIMING_ENGAGE_COUNT,
        min(_MIN_ENGAGE_COUNT, int(combat_n)),
    )


def select_expo_watch_tip(
    army: Sequence[Any],
    *,
    n: int = 2,
    sticky_tags: Optional[Set[int]] = None,
) -> List[Any]:
    """
    Prefer Zerglings for expo deny / contain watch (fast, disposable tip).

    Keeps ``sticky_tags`` alive until they die, then fills with new lings.
    """
    if n <= 0 or not army:
        return []
    by_tag = {
        int(u.tag): u
        for u in army
        if getattr(u, "tag", None) is not None
    }
    tip: List[Any] = []
    if sticky_tags:
        for t in list(sticky_tags):
            u = by_tag.get(int(t))
            if u is not None:
                tip.append(u)
            if len(tip) >= n:
                return tip[:n]
    used = {int(u.tag) for u in tip if getattr(u, "tag", None) is not None}
    lings: List[Any] = []
    other: List[Any] = []
    for u in army:
        tag = getattr(u, "tag", None)
        if tag is not None and int(tag) in used:
            continue
        if _is_zergling_unit(u):
            lings.append(u)
        else:
            other.append(u)
    for u in lings + other:
        tip.append(u)
        if len(tip) >= n:
            break
    return tip[:n]


def isolated_enemy_workers(
    enemies: Sequence[Any],
    *,
    combatants: Sequence[Any],
    radius: float = _EXPO_WATCH_ISOLATED_WORKER_RADIUS,
) -> List[Any]:
    """Workers with no enemy combatant within ``radius`` (free kills for the tip)."""
    out: List[Any] = []
    for w in enemies:
        if not _is_worker(w):
            continue
        wp = getattr(w, "position", None)
        if not isinstance(wp, Point2):
            continue
        guarded = False
        for c in combatants:
            cp = getattr(c, "position", None)
            if not isinstance(cp, Point2):
                continue
            if float(cp.distance_to(wp)) <= radius:
                guarded = True
                break
        if not guarded:
            out.append(w)
    return out


def enemy_combat_left_base(
    combatants: Sequence[Any],
    enemy_start: Optional[Point2],
    *,
    radius: float = _EXPO_WATCH_ARMY_LEFT_BASE,
) -> List[Any]:
    """Combatants farther than ``radius`` from the enemy main."""
    if enemy_start is None or not isinstance(enemy_start, Point2):
        return list(combatants)
    out: List[Any] = []
    for e in combatants:
        ep = getattr(e, "position", None)
        if not isinstance(ep, Point2):
            continue
        if float(ep.distance_to(enemy_start)) > radius:
            out.append(e)
    return out


def shadow_point_for_army(
    army_units: Sequence[Any],
    *,
    home: Optional[Point2],
    dist: float = _EXPO_WATCH_SHADOW_DIST,
    toward: Optional[Point2] = None,
) -> Optional[Point2]:
    """
    Stand ``dist`` from the enemy army centroid toward a safe anchor.

    Default anchor is ``home``. For ling run-by, pass the off-path rest
    staging as ``toward`` so the tip does not retreat onto the attack
    corridor to our base.
    """
    cen = _centroid(army_units)
    if cen is None:
        return None
    anchor = toward if isinstance(toward, Point2) else home
    if anchor is None or not isinstance(anchor, Point2):
        return cen
    vec = anchor - cen
    length = float(vec.length) if hasattr(vec, "length") else float(
        (vec.x ** 2 + vec.y ** 2) ** 0.5
    )
    if length < 1e-3:
        return cen
    scale = float(dist) / length
    return Point2((cen.x + vec.x * scale, cen.y + vec.y * scale))


def enemy_attack_commit(
    combatants: Sequence[Any],
    *,
    own_start: Optional[Point2],
    enemy_start: Optional[Point2],
    min_count: int = _EXPO_ATTACK_COMMIT_MIN,
) -> bool:
    """
    True when a meaningful enemy combat blob is advancing toward our half.

    Used to latch defense-only macro (army only, no drones).
    """
    if (
        own_start is None
        or enemy_start is None
        or not isinstance(own_start, Point2)
        or not isinstance(enemy_start, Point2)
    ):
        return False
    axis = float(own_start.distance_to(enemy_start))
    if axis < 1e-3:
        return False
    advancing = 0
    for e in combatants:
        ep = getattr(e, "position", None)
        if not isinstance(ep, Point2):
            continue
        # Closer to us than ``frac`` along the own↔enemy axis.
        if float(ep.distance_to(own_start)) <= axis * _EXPO_ATTACK_COMMIT_FRAC:
            advancing += 1
    return advancing >= int(min_count)


def assign_attack_targets(
    attackers: Sequence[Any],
    *,
    primary: Optional[Any],
    harass: Optional[Any],
    workers: Sequence[Any] = (),
    ref: Optional[Point2] = None,
) -> Dict[int, Any]:
    """
    Map attacker tags → targets.

    - Worker-only fights: split into per-drone squads (outer drones first).
    - Siege + workers: keep a core on ``primary``, peel squads onto outer workers.
    - Single ``harass``: classic sized detachment; everyone else on ``primary``.
    """
    out: Dict[int, Any] = {}
    if not attackers:
        return out

    worker_list = [w for w in workers if _is_worker(w)]
    if (
        worker_list
        and (primary is None or _is_worker(primary))
        and (harass is None or _is_worker(harass))
    ):
        return assign_worker_squads(attackers, worker_list, ref=ref)

    if (
        primary is not None
        and _is_siege_objective(primary)
        and len(worker_list) >= 2
        and len(attackers) > 1
    ):
        # Too few to siege and fight workers → everyone cleans the mineral line.
        if len(attackers) < _MIN_SIEGE_CORE + _WORKER_SQUAD_SIZE:
            return assign_worker_squads(attackers, worker_list, ref=ref)
        keep = max(
            _MIN_SIEGE_CORE,
            int(len(attackers) * _DETACH_KEEP_ON_OBJECTIVE_FRAC),
        )
        peel_n = len(attackers) - keep
        peel_n = min(peel_n, len(worker_list) * _WORKER_SQUAD_SIZE)
        if peel_n <= 0:
            return assign_worker_squads(attackers, worker_list, ref=ref)
        primary_pos = getattr(primary, "position", None)
        ordered = list(attackers)
        if isinstance(primary_pos, Point2):
            # Peel units already nearest the mineral line / workers.
            w_anchor = _centroid(worker_list) or primary_pos
            ordered.sort(
                key=lambda u: float(
                    getattr(u, "position", w_anchor).distance_to(w_anchor)
                )
            )
        peel_units = ordered[:peel_n]
        core = ordered[peel_n:]
        out.update(assign_worker_squads(peel_units, worker_list, ref=ref))
        for u in core:
            tag = getattr(u, "tag", None)
            if tag is not None:
                out[int(tag)] = primary
        return out

    if primary is None and harass is None:
        return out
    if harass is None or primary is None or harass is primary:
        for u in attackers:
            tag = getattr(u, "tag", None)
            if tag is not None and primary is not None:
                out[int(tag)] = primary
        return out

    n = detachment_size_for_target(harass, attackers)
    # Always leave someone on a siege objective when possible — but never a
    # useless 2-ling building tip while the rest fights workers.
    if _is_siege_objective(primary) and len(attackers) > 1:
        if len(attackers) - min(n, len(attackers) - 1) < _MIN_SIEGE_CORE:
            if worker_list:
                return assign_worker_squads(attackers, worker_list, ref=ref)
            for u in attackers:
                tag = getattr(u, "tag", None)
                if tag is not None:
                    out[int(tag)] = harass
            return out
        n = min(n, len(attackers) - _MIN_SIEGE_CORE)
        n = max(1, n)

    harass_pos = getattr(harass, "position", None)
    ordered = list(attackers)
    if isinstance(harass_pos, Point2):
        ordered.sort(
            key=lambda u: float(
                getattr(u, "position", harass_pos).distance_to(harass_pos)
            )
        )
    peel = set()
    for u in ordered[:n]:
        tag = getattr(u, "tag", None)
        if tag is not None:
            out[int(tag)] = harass
            peel.add(int(tag))
    for u in attackers:
        tag = getattr(u, "tag", None)
        if tag is None:
            continue
        tid = int(tag)
        if tid not in peel:
            out[tid] = primary
    return out


def front_pack_anchor(
    ready: Sequence[Any],
    toward: Point2,
) -> Optional[Point2]:
    """
    Centroid of the forward half of the pack (closest to ``toward``).

    Using the full-pack centroid pulls the anchor backward when late units
    spawn — lead units then look like "stragglers" and run home. The front
    half stays at the tip of the attack.
    """
    scored: List[Tuple[float, Point2]] = []
    for u in ready:
        pos = getattr(u, "position", None)
        if isinstance(pos, Point2):
            scored.append((float(pos.distance_to(toward)), pos))
    if not scored:
        return None
    scored.sort(key=lambda t: t[0])
    n_front = max(1, (len(scored) + 1) // 2)
    pts = [p for _, p in scored[:n_front]]
    return Point2(
        (
            sum(p.x for p in pts) / len(pts),
            sum(p.y for p in pts) / len(pts),
        )
    )


def _is_baneling(unit: Any) -> bool:
    return getattr(unit, "type_id", None) in _BANELING_TYPES


def prefer_baneling_target(
    enemies: Sequence[Any],
    baneling: Any,
    *,
    fallback: Optional[Any] = None,
) -> Optional[Any]:
    """
    Banelings should suicide into bio clumps (Marines first), not walk onto CC.

    Prefers nearest preferred bio in focus radius; else ``fallback``.
    """
    pos = getattr(baneling, "position", None)
    if not isinstance(pos, Point2):
        return fallback
    preferred: List[Any] = []
    for e in enemies:
        if getattr(e, "type_id", None) not in _BANELING_PREFER:
            continue
        epos = getattr(e, "position", None)
        if not isinstance(epos, Point2):
            continue
        if float(pos.distance_to(epos)) > _FOCUS_PICK_RADIUS:
            continue
        preferred.append(e)
    if not preferred:
        return fallback
    return min(
        preferred,
        key=lambda e: (
            unit_vitality(e),
            float(pos.distance_to(e.position)),
        ),
    )


def pack_rallied_at(
    ready: Sequence[Any],
    rally: Point2,
    *,
    radius: float = _WAVE_RALLY_RADIUS,
    frac: float = _WAVE_RALLY_READY_FRAC,
) -> bool:
    """True when enough of the ready pack sits near the rebuild rally."""
    if not ready:
        return False
    near = 0
    for u in ready:
        pos = getattr(u, "position", None)
        if isinstance(pos, Point2) and float(pos.distance_to(rally)) <= radius:
            near += 1
    return near >= max(1, int(math.ceil(len(ready) * frac)))


def pack_is_clustered(
    ready: Sequence[Any],
    *,
    radius: float = _WAVE_CLUSTER_RADIUS,
    frac: float = _WAVE_CLUSTER_FRAC,
) -> bool:
    """
    True when most of the pack sits near its own centroid.

    Stops tip Roaches / leftover Lings from marching while the rest are still
    forming up after a crushed timing wave.
    """
    if not ready:
        return False
    if len(ready) == 1:
        return True
    anchor = _centroid(ready)
    if anchor is None:
        return False
    near = 0
    for u in ready:
        pos = getattr(u, "position", None)
        if isinstance(pos, Point2) and float(pos.distance_to(anchor)) <= radius:
            near += 1
    return near >= max(1, int(math.ceil(len(ready) * frac)))


def count_roaches(ready: Sequence[Any]) -> int:
    """Ready Roach count — the rebound wave must be Roach-led, not Ling tips."""
    return sum(
        1
        for u in ready
        if getattr(u, "type_id", None)
        in (UnitTypeId.ROACH, UnitTypeId.ROACHBURROWED)
    )


def rebound_has_roach_wave(
    ready: Sequence[Any], *, min_roaches: int = _REBOUND_MIN_ARMY
) -> bool:
    """True once at least ``min_roaches`` Roaches are ready for the rebound."""
    return count_roaches(ready) >= int(min_roaches)


def _bot_has_ready_baneling_nest(bot: Any) -> bool:
    """True when a finished Baneling Nest exists (Terran rebound tech)."""
    if bot is None:
        return False
    try:
        nests = bot.structures(UnitTypeId.BANELINGNEST)
        ready = getattr(nests, "ready", nests)
        if ready is None or getattr(ready, "exists", True) is False:
            return False
        return len(list(ready)) >= 1
    except Exception:
        return False


def count_banelings(ready: Sequence[Any]) -> int:
    return sum(
        1 for u in ready if getattr(u, "type_id", None) == UnitTypeId.BANELING
    )


def count_lings(ready: Sequence[Any]) -> int:
    return sum(
        1 for u in ready if getattr(u, "type_id", None) == UnitTypeId.ZERGLING
    )


def rebound_has_bane_wave(
    ready: Sequence[Any],
    bot: Any = None,
    *,
    min_banelings: int = 4,
    min_army: int = 12,
) -> bool:
    """
    True once the Baneling Nest is up and we have a real rebound pack.

    Either ``min_banelings`` Banelings, or ``min_army`` Lings+Banelings total
    (pressure while morphing). Without a nest this never fires — leftover
    Lings alone must not tip-dive after a crushed timing.
    """
    if not _bot_has_ready_baneling_nest(bot):
        return False
    banes = count_banelings(ready)
    if banes >= int(min_banelings):
        return True
    return (banes + count_lings(ready)) >= int(min_army)


def rebound_has_tech_wave(ready: Sequence[Any], bot: Any = None) -> bool:
    """Roach rebound *or* Baneling rebound (Terran mid-game)."""
    return rebound_has_roach_wave(ready) or rebound_has_bane_wave(ready, bot)


def rebound_army_is_superior(
    ready: Sequence[Any],
    combat_enemies: Sequence[Any],
    *,
    remembered_power: float = 0.0,
    margin: float = _ADVANTAGE_MARGIN,
    bot: Any = None,
) -> bool:
    """
    True when the rebound wave is big enough and beats visible / remembered foes.

    Used after ``army_crushed`` so we never trickle leftover Lings; only a
    Roach- or Baneling-led Überzahl push leaves home.
    """
    if not rebound_has_tech_wave(ready, bot):
        return False
    if combat_enemies:
        if not has_local_advantage(ready, combat_enemies, margin=margin):
            return False
    elif float(remembered_power) <= 1e-6:
        # No live combatants and no memory (fog after a wipe) — do not all-in
        # just because 8 Roaches / a bane pack exist; wait for a threat read.
        return False
    if float(remembered_power) > 1e-6:
        own = side_combat_power(ready, opposing=combat_enemies)
        if own < float(remembered_power) * _WAVE_POWER_MARGIN:
            return False
    return True


def unit_needs_regroup(
    unit: Any,
    front_anchor: Optional[Point2],
    *,
    toward: Optional[Point2],
    radius: float = _COHESION_RADIUS,
) -> bool:
    """
    True only for rear stragglers — never for units ahead of the front anchor.

    A unit must be farther from ``toward`` than the anchor (behind the tip)
    and more than ``radius`` from the anchor. Lead units keep pushing.
    """
    if front_anchor is None or toward is None:
        return False
    pos = getattr(unit, "position", None)
    if not isinstance(pos, Point2):
        return False
    if float(pos.distance_to(toward)) <= float(front_anchor.distance_to(toward)) + 0.5:
        # At or ahead of the front — do not pull back.
        return False
    return float(pos.distance_to(front_anchor)) > radius


def _home_point(bot: Any) -> Optional[Point2]:
    hatch = getattr(bot, "townhalls", None)
    if hatch is not None and getattr(hatch, "exists", True):
        try:
            first = hatch.first
            pos = getattr(first, "position", None)
            if isinstance(pos, Point2):
                return pos
        except Exception:
            pass
    start = getattr(bot, "start_location", None)
    if isinstance(start, Point2):
        return start
    return None


def own_main_ramp_park_point(bot: Any) -> Optional[Point2]:
    """
    High-ground side of the ramp closest to our main.

    Idle army parks here instead of on the hatch/mineral line so early
    Zerglings do not block drone mining paths.
    """
    home = _home_point(bot)
    start = getattr(bot, "start_location", None)
    anchor = home if isinstance(home, Point2) else (
        start if isinstance(start, Point2) else None
    )
    if anchor is None:
        return None
    game_info = getattr(bot, "game_info", None)
    ramps = getattr(game_info, "map_ramps", None) if game_info is not None else None
    if not ramps:
        return home if isinstance(home, Point2) else anchor

    def _ramp_dist(ramp: Any) -> float:
        for attr in ("top_center", "bottom_center", "barracks_in_middle"):
            pt = getattr(ramp, attr, None)
            if isinstance(pt, Point2):
                return float(pt.distance_to(anchor))
        return float("inf")

    ramp = min(ramps, key=_ramp_dist)
    for attr in ("top_center", "barracks_in_middle", "bottom_center"):
        pt = getattr(ramp, attr, None)
        if isinstance(pt, Point2):
            return pt
    return home if isinstance(home, Point2) else anchor


def own_base_positions(bot: Any) -> List[Point2]:
    """Positions of own townhalls (main + naturals), else start location."""
    out: List[Point2] = []
    seen: Set[Tuple[float, float]] = set()
    ths = getattr(bot, "townhalls", None)
    if ths is not None and getattr(ths, "exists", True) is not False:
        items: List[Any] = []
        # Prefer a finite custom __iter__ (tests); cap so bare MagicMock
        # does not expand forever.
        try:
            for i, th in enumerate(ths):
                if i >= 32:
                    break
                if th is not None:
                    items.append(th)
        except TypeError:
            items = []
        if not items:
            first = getattr(ths, "first", None)
            if first is not None:
                items = [first]
        for th in items:
            pos = getattr(th, "position", None)
            if isinstance(pos, Point2):
                key = (round(float(pos.x), 1), round(float(pos.y), 1))
                if key not in seen:
                    seen.add(key)
                    out.append(pos)
    if out:
        return out
    home = _home_point(bot)
    return [home] if home is not None else []


def enemies_threatening_bases(
    enemies: Sequence[Any],
    bases: Sequence[Point2],
    *,
    radius: float = _BASE_DEFEND_RADIUS,
) -> List[Any]:
    """
    Enemy combatants / buildings inside ``radius`` of any own base.

    Workers count too (probe/scv/drone harass). Broodlings count — they chew
    drones at home and must be cleared, not soft-retreated from.
    """
    if not enemies or not bases:
        return []
    near: List[Any] = []
    for e in enemies:
        if _is_ignored_enemy_morph(e):
            continue
        pos = getattr(e, "position", None)
        if not isinstance(pos, Point2):
            continue
        for base in bases:
            if float(pos.distance_to(base)) <= float(radius):
                near.append(e)
                break
    return near


def bases_under_attack(
    bot: Any,
    enemies: Sequence[Any],
    *,
    radius: float = _BASE_DEFEND_RADIUS,
) -> List[Any]:
    """Enemies inside the home-defense bubble around any own townhall."""
    return enemies_threatening_bases(
        enemies, own_base_positions(bot), radius=radius
    )


def _centroid(units: Sequence[Any]) -> Optional[Point2]:
    pts = []
    for u in units:
        pos = getattr(u, "position", None)
        if isinstance(pos, Point2):
            pts.append(pos)
    if not pts:
        return None
    return Point2(
        (
            sum(p.x for p in pts) / len(pts),
            sum(p.y for p in pts) / len(pts),
        )
    )


def local_enemy_combatants(
    enemies: Sequence[Any],
    ready_army: Sequence[Any],
    *,
    radius: float = _ENGAGE_RADIUS,
) -> List[Any]:
    """
    Enemy combatants near the ready army (local fight, not whole map).

    Speed-ling packs ignore Zealots here so run-bys are not cancelled by a
    Zealot screen in front of the mineral line.
    """
    skip_zealot = _is_melee_pack(ready_army)
    combatants = [
        e
        for e in enemies
        if _is_enemy_combatant(e)
        and not (skip_zealot and _is_ling_runby_ignore(e))
    ]
    if not combatants or not ready_army:
        return []
    center = _centroid(ready_army)
    if center is None:
        return list(combatants)
    local = []
    for e in combatants:
        pos = getattr(e, "position", None)
        if pos is None:
            continue
        if float(pos.distance_to(center)) <= radius:
            local.append(e)
            continue
        # Also count enemies in range of any ready unit.
        for u in ready_army:
            try:
                if float(u.distance_to(e)) <= radius:
                    local.append(e)
                    break
            except (TypeError, ValueError):
                continue
    return local


def has_local_advantage(
    ready: Sequence[Any],
    enemies: Sequence[Any],
    *,
    margin: float = _ADVANTAGE_MARGIN,
) -> bool:
    """
    True when adjusted own fight power beats local enemies by ``margin``.

    Uses DPS × soft-EHP, approach-range penalty, melee surround bonus, and
    bunker floor DPS. Empty ``enemies`` → advantage (caller short-circuits).
    """
    if not enemies:
        return True
    if not ready:
        return False
    adjusted = adjusted_own_fight_power(ready, enemies)
    enemy = side_combat_power(enemies, opposing=ready)
    return adjusted > enemy * margin


def is_heavily_outmatched(
    ready: Sequence[Any],
    enemies: Sequence[Any],
    *,
    ratio: float = _HEAVY_UNDERDOG_RATIO,
) -> bool:
    """True when our adjusted power is clearly below the enemy (fall back home)."""
    if not enemies or not ready:
        return False
    own = adjusted_own_fight_power(ready, enemies)
    enemy = side_combat_power(enemies, opposing=ready)
    if enemy <= 1e-6:
        return False
    return own < enemy * ratio


def is_hopeless_fight(
    ready: Sequence[Any],
    enemies: Sequence[Any],
    *,
    ratio: float = _HOPELESS_RATIO,
) -> bool:
    """True only when the fight is completely lost — finish kills otherwise."""
    return is_heavily_outmatched(ready, enemies, ratio=ratio)


def has_crushing_melee_surround(
    ready: Sequence[Any],
    enemies: Sequence[Any],
) -> bool:
    """
    True when a melee blob clearly outnumbers few targets (e.g. 6 lings vs 1 Roach).

    Used to stop attack/flee oscillation — once we have the bodies, stay on them.
    """
    if not ready or not enemies or not _is_melee_pack(ready):
        return False
    combat = [e for e in enemies if _is_enemy_combatant(e)]
    if not combat:
        return False
    if len(ready) < max(4, 2 * len(combat)):
        return False
    return has_local_advantage(ready, combat, margin=1.0)


def front_engage_group(
    ready: Sequence[Any],
    toward: Point2,
    *,
    radius: float = _MARCH_COHESION_RADIUS,
) -> List[Any]:
    """Units near the forward tip — the ones that would open the fight."""
    tip = front_pack_anchor(ready, toward)
    if tip is None:
        return list(ready)
    out: List[Any] = []
    for u in ready:
        pos = getattr(u, "position", None)
        if isinstance(pos, Point2) and float(pos.distance_to(tip)) <= radius:
            out.append(u)
    return out if out else list(ready)


def enough_army_to_engage(
    ready: Sequence[Any],
    local_enemies: Sequence[Any],
    *,
    toward: Optional[Point2] = None,
    min_engage: Optional[int] = None,
) -> bool:
    """
    True when we have a real wave to open with — not 2 freshly morphing lings.

    Requires a front group of at least ``min_engage`` (default 12, or 6 for
    the pure-ling timing pack) before committing into local combatants.
    """
    if not local_enemies:
        return True
    if not ready:
        return False
    if has_crushing_melee_surround(ready, local_enemies):
        return True
    floor = int(min_engage) if min_engage is not None else _MIN_ENGAGE_COUNT
    # Pure melee timing packs leave at 6 — do not demand 12 or they peel on
    # first sight of army and never reach workers (user report).
    if min_engage is None and _is_melee_pack(ready) and len(ready) < _MIN_ENGAGE_COUNT:
        floor = _MIN_TIMING_ENGAGE_COUNT
    # Ranged / mixed packs (e.g. Roaches) may open below the ling wave size
    # when fight-power already says they win.
    if len(ready) < floor:
        if not _is_melee_pack(ready) and has_local_advantage(ready, local_enemies):
            return True
        return False
    if toward is None:
        epos = getattr(local_enemies[0], "position", None)
        toward = epos if isinstance(epos, Point2) else None
    if toward is None:
        tip_n = len(ready)
    else:
        tip_n = len(front_engage_group(ready, toward))
    if tip_n >= floor:
        return True
    if tip_n >= max(4, int(len(ready) * _MIN_ENGAGE_FRAC)) and len(ready) >= floor:
        return True
    return False


def required_wave_size(enemy_count: int) -> int:
    """
    How many ready bodies before releasing a rebuild hold.

    Floor ``_MIN_WAVE_REBUILD``, then ~2× remembered enemy combatants (capped).
    """
    scaled = int(math.ceil(max(0, int(enemy_count)) * _WAVE_ENEMY_COUNT_MULT))
    return max(_MIN_WAVE_REBUILD, min(_MAX_WAVE_REBUILD, scaled))


def wave_rebuild_ready(
    ready: Sequence[Any],
    *,
    threat_count: int = 0,
    threat_power: float = 0.0,
) -> bool:
    """
    True when the next attack wave can leave home.

    Uses the stronger of: headcount vs remembered enemy count, and raw fight
    power vs remembered enemy power (so a bio ball forces a bigger rebound).
    """
    if len(ready) < required_wave_size(threat_count):
        return False
    if threat_power > 1e-6:
        own = side_combat_power(ready)
        if own < float(threat_power) * _WAVE_POWER_MARGIN:
            return False
    return True


def enemy_combat_snapshot(
    enemies: Sequence[Any],
    ready: Optional[Sequence[Any]] = None,
) -> Tuple[int, float]:
    """
    ``(count, power)`` of visible enemy combatants (no workers/buildings).

    With ``ready`` given, flyers that pack cannot shoot are left out: a wave
    can never be "big enough" to beat Void Rays it has no weapon against, so
    they must not keep the army parked at home waiting for a rebound.
    """
    combat = [e for e in enemies if _is_enemy_combatant(e)]
    if ready is not None:
        combat = filter_attackable_enemies(combat, ready)
    if not combat:
        return 0, 0.0
    return len(combat), float(side_combat_power(combat))


def pack_under_enemy_fire(
    ready: Sequence[Any],
    enemies: Sequence[Any],
    *,
    slack: float = 0.75,
) -> bool:
    """
    True when any ready unit sits inside an enemy weapon range (+slack).

    Used to forbid "hold and eat shots" — either fight or fully kite out.
    """
    if not ready or not enemies:
        return False
    for u in ready:
        up = getattr(u, "position", None)
        if not isinstance(up, Point2):
            continue
        for e in enemies:
            try:
                dist = float(u.distance_to(e))
            except (TypeError, ValueError):
                ep = getattr(e, "position", None)
                if not isinstance(ep, Point2):
                    continue
                dist = float(up.distance_to(ep))
            if dist <= enemy_weapon_range(e) + slack:
                return True
    return False


def should_trade_under_fire(
    ready: Sequence[Any],
    enemies: Sequence[Any],
) -> bool:
    """
    True when we must return fire instead of holding in enemy range.

    Skips hopeless trades and kite matchups (Hellion vs Ling): those should
    still peel out even while taking shots. Roaches / Queens are slower — dig in.
    """
    if not pack_under_enemy_fire(ready, enemies):
        return False
    if is_hopeless_fight(ready, enemies):
        return False
    # Enemy outruns us → keep trying to leave (do not dig into a kite).
    if speed_matchup_factor(ready, enemies) < 1.0:
        return False
    return True


def _point_in_pathing(bot: Any, pos: Point2) -> Optional[bool]:
    """True/False when pathing is known; None if the bot has no grid."""
    fn = getattr(bot, "in_pathing_grid", None)
    if callable(fn):
        try:
            return bool(fn(pos))
        except Exception:
            return None
    grid = getattr(getattr(bot, "game_info", None), "pathing_grid", None)
    if grid is None:
        return None
    try:
        return bool(grid[pos])
    except Exception:
        return None


def _pathable_run_length(
    bot: Any,
    pos: Point2,
    *,
    axis: str,
    max_check: int = _CHOKE_WIDTH_CHECK,
) -> Optional[int]:
    """Count consecutive pathable cells through ``pos`` along x or y."""
    cx, cy = int(round(pos.x)), int(round(pos.y))
    origin = _point_in_pathing(bot, Point2((float(cx), float(cy))))
    if origin is None:
        return None
    if not origin:
        return 0
    count = 1
    for sign in (-1, 1):
        for step in range(1, max_check + 1):
            if axis == "x":
                sample = Point2((float(cx + sign * step), float(cy)))
            else:
                sample = Point2((float(cx), float(cy + sign * step)))
            flag = _point_in_pathing(bot, sample)
            if flag is None:
                return None
            if not flag:
                break
            count += 1
    return count


def local_pathing_width(
    bot: Any,
    pos: Point2,
    *,
    max_check: int = _CHOKE_WIDTH_CHECK,
) -> Optional[int]:
    """
    Narrowest corridor width at ``pos`` (min of horizontal and vertical runs).

    Open ground → large width; a 2-tile ramp corridor → ~2.
    """
    horiz = _pathable_run_length(bot, pos, axis="x", max_check=max_check)
    vert = _pathable_run_length(bot, pos, axis="y", max_check=max_check)
    if horiz is None or vert is None:
        return None
    return min(horiz, vert)


def near_map_ramp(
    bot: Any,
    pos: Point2,
    *,
    proximity: float = _CHOKE_RAMP_PROXIMITY,
) -> bool:
    """True when ``pos`` sits close to a known map ramp center."""
    ramps = getattr(getattr(bot, "game_info", None), "map_ramps", None)
    if not ramps:
        return False
    for ramp in ramps:
        for attr in ("top_center", "bottom_center", "centre", "center"):
            pt = getattr(ramp, attr, None)
            if isinstance(pt, Point2) and float(pos.distance_to(pt)) <= proximity:
                return True
    return False


def is_choke_position(bot: Any, pos: Optional[Point2]) -> bool:
    """
    Heuristic choke: near a map ramp, or local pathing width ≤ ``_CHOKE_MAX_WIDTH``.

    Without pathing/ramp data, returns False (do not block fights blindly).
    """
    if not isinstance(pos, Point2):
        return False
    if near_map_ramp(bot, pos):
        return True
    width = local_pathing_width(bot, pos)
    if width is None:
        return False
    return width <= _CHOKE_MAX_WIDTH


def fight_point_in_choke(
    bot: Any,
    ready: Sequence[Any],
    enemies: Sequence[Any],
) -> bool:
    """True when the army↔enemy contact zone looks like a choke/ramp."""
    own_c = _centroid(ready)
    enemy_c = _centroid(enemies)
    samples: List[Point2] = []
    if isinstance(own_c, Point2):
        samples.append(own_c)
    if isinstance(enemy_c, Point2):
        samples.append(enemy_c)
    if isinstance(own_c, Point2) and isinstance(enemy_c, Point2):
        samples.append(
            Point2(((own_c.x + enemy_c.x) * 0.5, (own_c.y + enemy_c.y) * 0.5))
        )
    return any(is_choke_position(bot, p) for p in samples)


def required_advantage_margin(
    bot: Any,
    ready: Sequence[Any],
    enemies: Sequence[Any],
) -> float:
    """Raise the Überzahl bar when the local fight sits in a choke."""
    if enemies and fight_point_in_choke(bot, ready, enemies):
        return _CHOKE_ADVANTAGE_MARGIN
    return _ADVANTAGE_MARGIN


def select_hold_point(
    unit_pos: Point2,
    threats: Sequence[Any],
    *,
    home: Optional[Point2],
    range_buffer: float = _RANGE_BUFFER,
) -> Optional[Point2]:
    """Backward-compatible alias for :func:`select_disengage_move_target`."""
    return select_disengage_move_target(
        unit_pos, threats, home=home, range_buffer=range_buffer
    )


def select_disengage_move_target(
    unit_pos: Point2,
    threats: Sequence[Any],
    *,
    home: Optional[Point2],
    range_buffer: float = _RANGE_BUFFER,
) -> Optional[Point2]:
    """
    Active Move destination that keeps the unit outside enemy weapon range.

    SC2 auto-acquires when idle near enemies. Destination is always nudged so
    a fresh Move order is issued (never "move to current position" → idle).
    If already inside the danger bubble, kite further toward home.
    """
    if not threats:
        return home
    try:
        threat = min(threats, key=lambda e: e.distance_to(unit_pos))
    except Exception:
        return home
    threat_pos = getattr(threat, "position", None)
    if not isinstance(threat_pos, Point2):
        return home
    safe = enemy_weapon_range(threat) + range_buffer
    anchor = home if home is not None else unit_pos
    dist = float(unit_pos.distance_to(threat_pos))

    if threat_pos.distance_to(anchor) < 1e-3:
        # Threat on home — step away from the threat along unit→threat axis.
        if dist < 1e-3:
            return unit_pos
        dest = unit_pos.towards(threat_pos, -max(safe, _MIN_MOVE_NUDGE))
    elif dist < safe + 0.75:
        # Inside / on the edge of danger — kite deeper toward home.
        dest = threat_pos.towards(anchor, safe + 2.5)
    else:
        # Comfortably outside — hold the safe ring (still an active Move).
        dest = threat_pos.towards(anchor, safe + 0.75)

    # Never order a no-op move onto our own feet (that idles → auto-aggro).
    if float(dest.distance_to(unit_pos)) < _MIN_MOVE_NUDGE:
        if anchor.distance_to(unit_pos) > 1e-3:
            dest = unit_pos.towards(anchor, _MIN_MOVE_NUDGE)
        elif threat_pos.distance_to(unit_pos) > 1e-3:
            dest = unit_pos.towards(threat_pos, -_MIN_MOVE_NUDGE)
    return dest


def select_creep_retreat_point(bot: Any, unit_pos: Point2) -> Optional[Point2]:
    """
    Point on own creep to fall back to.

    Prefer the main hatch (always on creep for Zerg). If ``has_creep`` is
    available, walk from the unit toward home and stop on the first creep cell
    closer to home — otherwise just return home.
    """
    home = _home_point(bot)
    if home is None:
        return None

    has_creep = getattr(bot, "has_creep", None)
    if not callable(has_creep):
        return home

    try:
        if has_creep(home):
            return home
    except Exception:
        return home

    # Sample along unit → home; pick the creep cell nearest the home end.
    best: Optional[Point2] = None
    best_home_dist = float("inf")
    steps = 12
    for i in range(steps + 1):
        t = i / steps
        x = unit_pos.x + (home.x - unit_pos.x) * t
        y = unit_pos.y + (home.y - unit_pos.y) * t
        cand = Point2((x, y))
        try:
            on_creep = bool(has_creep(cand))
        except Exception:
            on_creep = False
        if not on_creep:
            continue
        d = cand.distance_to(home)
        if d < best_home_dist:
            best_home_dist = d
            best = cand
    return best if best is not None else home


def bot_has_upgrade(bot: Any, upgrade: UpgradeId) -> bool:
    """True when ``upgrade`` is completed on the live bot (or test double)."""
    state = getattr(bot, "state", None)
    upgrades = getattr(state, "upgrades", None) if state is not None else None
    if upgrades is None:
        upgrades = getattr(bot, "upgrades", None)
    if upgrades is None:
        return False
    try:
        return upgrade in upgrades
    except TypeError:
        return False


def is_roach_unit(unit: Any) -> bool:
    tid = getattr(unit, "type_id", None)
    return tid in (_ROACH_SURFACE, _ROACH_BURROWED)


def is_burrowed_roach(unit: Any) -> bool:
    tid = getattr(unit, "type_id", None)
    if tid == _ROACH_BURROWED:
        return True
    return bool(getattr(unit, "is_burrowed", False)) and tid == _ROACH_SURFACE


def select_burrow_fallback_point(
    unit_pos: Point2,
    army: Sequence[Any],
    *,
    home: Optional[Point2],
    toward: Optional[Point2] = None,
    dist: float = _BURROW_FALLBACK_DIST,
) -> Point2:
    """
    Next burrow-heal step: ``dist`` further behind own lines.

    Each call steps from the unit's *current* position toward home (or away
    from the fight), so a damaged Roach keeps falling back frame after frame
    until it heals and unreburrows — and the cycle can repeat until it dies.
    If the unit is still ahead of the living pack, snap behind the centroid
    first so it does not heal in front of the line.
    """
    form = _centroid(army)
    # Still in front of the pack → drop behind the line, then keep stepping.
    if (
        form is not None
        and isinstance(home, Point2)
        and float(unit_pos.distance_to(home))
        > float(form.distance_to(home)) + 0.5
    ):
        return form.towards(home, float(dist))

    if isinstance(home, Point2) and float(unit_pos.distance_to(home)) > 1e-3:
        return unit_pos.towards(home, float(dist))
    if isinstance(toward, Point2) and float(unit_pos.distance_to(toward)) > 1e-3:
        return unit_pos.towards(toward, -float(dist))
    if isinstance(home, Point2):
        return home
    return Point2((float(unit_pos.x), float(unit_pos.y)))


class StubCombatController:
    """Apply standing ATTACK / DEFEND to non-worker army with focus priority."""

    def __init__(self) -> None:
        # Units currently healing on creep (hysteresis between retreat/rejoin).
        self._retreating_tags: Set[int] = set()
        # Per-role disengage latches (anchors vs fragile melee).
        self._anchor_disengaging: bool = False
        self._anchor_advantage_streak: int = 0
        self._fragile_disengaging: bool = False
        self._fragile_advantage_streak: int = 0
        # Backward-compatible mirror for tests / callers.
        self._disengaging: bool = False
        self._advantage_streak: int = 0
        # Stay on a fight until the focus dies (or the fight is hopeless).
        self._fight_committed: bool = False
        self._commit_peel_streak: int = 0
        self._doomed_kite_streak: int = 0
        # After a failed wave: hold at home until a sized rebound wave is ready.
        self._holding_for_wave: bool = False
        self._wave_threat_count: int = 0
        self._wave_threat_power: float = 0.0
        # Peak ready size this attack — used to detect a wiped / collapsed wave.
        self._attack_peak_ready: int = 0
        # Latched once a wave collapses; teacher scout reads this for tech switch.
        self.army_crushed: bool = False
        # Primary siege/army focus (sticky); optional harass peel target.
        self._focus_tag: Optional[int] = None
        self._harass_tag: Optional[int] = None
        # Observed peak weapon_cooldown per ranged unit (stutter-step kite).
        self._weapon_cd_peak: Dict[int, float] = {}
        # All-in: latched when the rebound wave (after ``army_crushed``) leaves
        # home clustered and superior. From then on every body attacks, enemy
        # buildings are the objective, and nothing short of a wipe or a truly
        # hopeless fight pulls the army back.
        self._all_in: bool = False
        # Set once the tip reached the enemy — cohesion gates stop applying.
        self._all_in_engaged: bool = False
        self._all_in_hopeless_streak: int = 0
        # After the enemy main townhall is gone: sweep expansion waypoints.
        self.enemy_main_cleared: bool = False
        self._search_checked: Set[Tuple[int, int]] = set()
        self._search_waypoint: Optional[Point2] = None
        # Parallel mop wings (L23): sticky tags + per-group waypoints.
        self._mop_group_tags: List[Set[int]] = []
        self._mop_group_waypoints: List[Optional[Point2]] = []
        self._mop_march_by_tag: Dict[int, Point2] = {}
        # From army planner Command.engage_army (None = legacy).
        self._cmd_engage_army: Optional[bool] = None
        # Sticky expo-watch tip tags (refill when dead).
        self._expo_watch_tip_tags: Set[int] = set()
        # Executor Baneling morph latch — skip attack until cocoon / timeout.
        self.baneling_morph_tags: Set[int] = set()
        self.baneling_morph_ability_ids: Set[int] = set()

    @property
    def all_in_active(self) -> bool:
        """True while the rebound all-in is committed (teacher keeps ATTACK)."""
        return bool(self._all_in)

    def _update_enemy_main_cleared(
        self,
        bot: Any,
        enemies: Sequence[Any],
        pack: Sequence[Any],
    ) -> None:
        """Latch once the enemy main townhall is gone (search hidden bases)."""
        if should_latch_enemy_main_cleared(
            bot,
            enemies,
            pack=pack,
            attack_peak_ready=self._attack_peak_ready,
            already=self.enemy_main_cleared,
        ):
            self.enemy_main_cleared = True

    def _visible_enemy_buildings(
        self,
        enemies: Sequence[Any],
        ready: Sequence[Any],
    ) -> List[Any]:
        return [
            e
            for e in filter_attackable_enemies(enemies, ready)
            if _is_building_target(e)
        ]

    @staticmethod
    def _nearest_building_point(
        buildings: Sequence[Any],
        pack: Sequence[Any],
        *,
        fallback: Point2,
    ) -> Point2:
        """March point for the closest already-detected enemy building (L24)."""
        anchor = _centroid(pack)
        if anchor is None and pack:
            anchor = getattr(pack[0], "position", None)
        if not isinstance(anchor, Point2):
            anchor = fallback

        def _dist(b: Any) -> float:
            d = _unit_distance(b, anchor)
            return d if d is not None else 1e9

        best = min(buildings, key=_dist)
        pos = getattr(best, "position", None)
        return pos if isinstance(pos, Point2) else fallback

    def _clear_mop_search(self) -> None:
        """Drop pad-search state (known buildings / not mopping)."""
        self._search_waypoint = None
        self._mop_group_waypoints = []
        self._mop_group_tags = []
        self._mop_march_by_tag = {}

    def _mop_march_for(self, unit: Any, fallback: Point2) -> Point2:
        """Per-unit mop target (multi-group) with single-waypoint fallback."""
        tag = getattr(unit, "tag", None)
        if tag is not None:
            hit = self._mop_march_by_tag.get(int(tag))
            if isinstance(hit, Point2):
                return hit
        if isinstance(self._search_waypoint, Point2):
            return self._search_waypoint
        return fallback

    def _hidden_base_march_point(
        self,
        bot: Any,
        pack: Sequence[Any],
        enemies: Sequence[Any],
        *,
        fallback: Point2,
    ) -> Point2:
        """
        Mop march point after the enemy main falls (L23/L24).

        1. Already-detected buildings first — never keep sweeping empty pads
           while a visible structure still stands.
        2. Else split into up to 3 search wings across expansions (incl. enemy
           main) / inter-expansion midpoints until win.
        """
        buildings = self._visible_enemy_buildings(enemies, pack)
        if buildings:
            # Known buildings beat map search (L24).
            self._clear_mop_search()
            return self._nearest_building_point(
                buildings, pack, fallback=fallback
            )
        if not self.enemy_main_cleared:
            self._clear_mop_search()
            return fallback

        self._refresh_mop_search_groups(bot, pack, fallback=fallback)
        return self._search_waypoint if self._search_waypoint is not None else fallback

    def _refresh_mop_search_groups(
        self,
        bot: Any,
        pack: Sequence[Any],
        *,
        fallback: Point2,
    ) -> None:
        """Advance / assign up to 3 mop wings (L23). Updates ``_mop_march_by_tag``."""
        # Seed from legacy single waypoint (tests / first frame).
        if (
            not self._mop_group_waypoints
            and isinstance(self._search_waypoint, Point2)
        ):
            self._mop_group_waypoints = [self._search_waypoint]
            self._mop_group_tags = [set()]

        # Mark pads reached by their wing; free that wing for a new pad.
        still_wps: List[Point2] = []
        still_tags: List[Set[int]] = []
        for i, wp in enumerate(list(self._mop_group_waypoints)):
            if wp is None:
                continue
            tags = (
                self._mop_group_tags[i]
                if i < len(self._mop_group_tags)
                else set()
            )
            wing = [
                u
                for u in pack
                if getattr(u, "tag", None) is not None and int(u.tag) in tags
            ]
            if not wing and i == 0:
                wing = list(pack)
            if wing and pack_reached_waypoint(wing, wp):
                mark_waypoint_checked(self._search_checked, wp)
                continue
            still_wps.append(wp)
            still_tags.append(set(tags))

        toward = _centroid(pack) or fallback
        all_free = hidden_base_search_waypoints(
            bot, toward=toward, checked=self._search_checked
        )
        target_groups = mop_search_group_count(len(pack), len(all_free) or 1)

        reserved: Set[Tuple[int, int]] = set()
        for wp in still_wps:
            key = _waypoint_key(wp)
            if key is not None:
                reserved.add(key)

        available = hidden_base_search_waypoints(
            bot,
            toward=toward,
            checked=self._search_checked,
            reserved=reserved,
        )
        avail_i = 0
        while len(still_wps) < target_groups and avail_i < len(available):
            cand = available[avail_i]
            avail_i += 1
            key = _waypoint_key(cand)
            if key is not None and key in reserved:
                continue
            wp = (
                cand
                if isinstance(cand, Point2)
                else Point2((float(cand.x), float(cand.y)))
            )
            still_wps.append(wp)
            still_tags.append(set())
            if key is not None:
                reserved.add(key)

        if not still_wps:
            self._search_waypoint = None
            self._mop_group_waypoints = []
            self._mop_group_tags = []
            self._mop_march_by_tag = {}
            return

        assigned = assign_mop_search_groups(
            pack, still_wps, sticky_tags=still_tags
        )
        self._mop_group_waypoints = []
        self._mop_group_tags = []
        self._mop_march_by_tag = {}
        for units, wp in assigned:
            tags = {
                int(u.tag)
                for u in units
                if getattr(u, "tag", None) is not None
            }
            self._mop_group_waypoints.append(wp)
            self._mop_group_tags.append(tags)
            if isinstance(wp, Point2):
                for tid in tags:
                    self._mop_march_by_tag[tid] = wp

        self._search_waypoint = (
            self._mop_group_waypoints[0]
            if self._mop_group_waypoints
            else None
        )

    def _begin_all_in(self) -> None:
        # Army planner harass / avoid: never commit an all-in.
        if getattr(self, "_cmd_engage_army", None) is False:
            return
        self._all_in = True
        self._all_in_engaged = False
        self._all_in_hopeless_streak = 0
        # Nobody sits out: healing units rejoin, no rebuild hold stays latched.
        self._retreating_tags.clear()
        self._holding_for_wave = False
        self._wave_threat_count = 0
        self._wave_threat_power = 0.0

    def _apply_expanded_ling_flood(
        self,
        bot: Any,
        army: Sequence[Any],
        *,
        enemies: Sequence[Any],
        target: Point2,
        home: Optional[Point2],
        do: Any,
    ) -> None:
        """
        L5 / L25 / L26 FE flood: fight at the natural, then continue into main.

        Worker-dive micro only a-moves the townhall, so Queens / Zealots /
        Marines delete the pack one-by-one while it chews the Hatch. Here the
        whole pack hard-targets combatants near the objective (return-fire),
        then workers, then buildings. When the FE pad is empty, do **not**
        camp it — march on the enemy main / remaining buildings (L26).
        """
        self._attack_peak_ready = max(self._attack_peak_ready, len(army))
        self._retreating_tags.clear()
        self._reset_commit_latches()
        self._clear_wave_hold()
        self._fragile_disengaging = False
        self._anchor_disengaging = False
        self._fight_committed = True

        enemy_main: Optional[Point2] = None
        starts = getattr(bot, "enemy_start_locations", None) or []
        if starts:
            sp = getattr(starts[0], "position", starts[0])
            if isinstance(sp, Point2):
                enemy_main = sp

        def _near_obj(e: Any, obj: Point2) -> bool:
            return _near_objective(e, obj) or any(
                (d := _unit_distance(u, e)) is not None and d <= _FOCUS_PICK_RADIUS
                for u in army
            )

        combatants = [
            e
            for e in enemies
            if _is_enemy_combatant(e)
            and pack_can_hit_enemy(army, e)
            and _near_obj(e, target)
        ]
        workers = [
            e
            for e in enemies
            if _is_worker(e) and pack_can_hit_enemy(army, e) and _near_objective(e, target)
        ]
        buildings = [
            e
            for e in enemies
            if _is_building_target(e)
            and pack_can_hit_enemy(army, e)
            and _near_objective(e, target)
        ]

        # FE wiped but main still has structures / army in vision — roll forward.
        continue_main = False
        if not combatants and not workers and not buildings:
            continue_main = True
            combatants = [
                e
                for e in enemies
                if _is_enemy_combatant(e) and pack_can_hit_enemy(army, e)
            ]
            workers = [
                e
                for e in enemies
                if _is_worker(e) and pack_can_hit_enemy(army, e)
            ]
            buildings = [
                e
                for e in enemies
                if _is_building_target(e) and pack_can_hit_enemy(army, e)
            ]

        focus: Optional[Any] = None
        if combatants:
            focus = select_squad_focus_target(
                combatants, army, sticky_tag=self._focus_tag
            )
        elif workers:
            focus = select_worker_harass_focus(
                workers,
                army,
                home=home,
                objective=enemy_main if continue_main else target,
            )
            if focus is None:
                ref = enemy_main if continue_main and enemy_main is not None else target
                focus = min(
                    workers,
                    key=lambda e: float(e.position.distance_to(ref)),
                )
        elif buildings:
            ref = enemy_main if continue_main and enemy_main is not None else target
            focus = min(
                buildings,
                key=lambda e: float(e.position.distance_to(ref)),
            )

        focus_tag = getattr(focus, "tag", None) if focus is not None else None
        self._focus_tag = int(focus_tag) if focus_tag is not None else None
        self._harass_tag = None

        march = target
        if continue_main:
            if focus is not None and isinstance(
                getattr(focus, "position", None), Point2
            ):
                march = focus.position
            elif enemy_main is not None:
                march = enemy_main

        for unit in army:
            upos = getattr(unit, "position", None)
            near_march = isinstance(upos, Point2) and _near_objective(unit, march)
            local = select_local_acquire_target(
                unit,
                enemies,
                assigned=focus,
                return_fire=True,
            )
            if local is not None:
                self._order_attack(
                    do, unit, local, enemies=enemies, point=march
                )
                continue
            if focus is not None and (
                near_march
                or (
                    isinstance(upos, Point2)
                    and (d := _unit_distance(unit, focus)) is not None
                    and d <= _FOCUS_PICK_RADIUS
                )
            ):
                self._order_attack(
                    do, unit, focus, enemies=enemies, point=march
                )
                continue
            if near_march and not continue_main:
                # Still clearing the FE pad — a-move here.
                self._order_attack(
                    do, unit, None, enemies=enemies, point=march
                )
                continue
            # Empty FE or still approaching: march (a-move once near main).
            if near_march:
                self._order_attack(
                    do, unit, None, enemies=enemies, point=march
                )
            else:
                do(unit.move(march))

    def _apply_force_forward_dive(
        self,
        bot: Any,
        army: Sequence[Any],
        *,
        enemies: Sequence[Any],
        target: Point2,
        home: Optional[Point2],
        do: Any,
        flood_expanded: bool = False,
    ) -> None:
        """
        Ling worker-dive: reach the enemy MAIN mineral line, then harass workers.

        Approach is **per unit**, not pack-centroid gated — early arrivals among
        drones must attack (distract mining), not keep ``move(main)`` while the
        pack centroid is still outside. Still outside → plain ``move(main)``
        (no attack-move / natural focus). Prefer workers clear of Zealots;
        never hard-commit into Zealot/Adept reach — planner peels to run-by on
        1-base hard defense; micro only kites / picks safe probes. When
        Zealot/Adept are already on the pack, **abort** the dive (L13) so
        enough bodies survive for the run-by.

        Combat-before-workers (L28/L31): if enemy **combat** is in reach of
        the pack / main (Zerglings, Marines, Marauders, … — **not**
        Zealot/Adept), **fight them first**. Do not peel onto workers mid-trade
        once SCVs/drones enter vision.

        ``flood_expanded`` (L5/L25): FE natural flood — fight defending army
        instead of chewing the townhall while ignoring units.

        Pool gate (L32): never leave with fewer than 6 divers (Lings +
        Banelings); raise the floor to match visible enemy combatants.
        """
        ready = list(army)
        floor = force_forward_dive_floor(enemies)
        if len(ready) < floor:
            # Form up on the ramp — do not trickle 1–2 into SCVs / the FE.
            self._holding_for_wave = True
            self._fight_committed = False
            self._retreating_tags.clear()
            self._reset_commit_latches()
            rally = own_main_ramp_park_point(bot) or home
            if do is not None and isinstance(rally, Point2):
                for unit in ready:
                    do(unit.move(rally))
            return

        if flood_expanded:
            self._holding_for_wave = False
            self._fight_committed = True
            self._apply_expanded_ling_flood(
                bot,
                army,
                enemies=enemies,
                target=target,
                home=home,
                do=do,
            )
            return

        flee_toward = home if isinstance(home, Point2) else target
        self._attack_peak_ready = max(self._attack_peak_ready, len(army))
        self._retreating_tags.clear()
        self._reset_commit_latches()
        self._clear_wave_hold()
        self._fragile_disengaging = False
        self._anchor_disengaging = False
        self._holding_for_wave = False
        self._fight_committed = True

        has_anti_melee = any(_is_ling_runby_ignore(e) for e in enemies)
        # Abort the dive when Zealot/Adept are already on the pack — keep
        # bodies for the planner run-by peel instead of picking one more probe.
        pack_cen = _centroid(army)
        if (
            has_anti_melee
            and isinstance(pack_cen, Point2)
            and zealots_near_point(
                pack_cen, enemies, radius=_FORCE_FORWARD_ABORT_RADIUS
            )
        ):
            anti = [e for e in enemies if _is_ling_runby_ignore(e)]
            for unit in army:
                if _is_fragile_melee(unit) and self._avoid_zealots(
                    bot,
                    unit,
                    None,
                    enemies,
                    toward=flee_toward,
                    do=do,
                ):
                    continue
                up = getattr(unit, "position", None)
                if isinstance(up, Point2):
                    flee = select_zealot_avoid_point(
                        bot, up, anti, toward=flee_toward
                    )
                    do(unit.move(flee if flee is not None else up))
            return

        # L28/L31: clear nearby combat (not Zealot/Adept) before workers.
        dive_combat = [
            e
            for e in enemies
            if _is_enemy_combatant(e)
            and not _is_ling_runby_ignore(e)
            and pack_can_hit_enemy(army, e)
            and (
                _near_objective(e, target)
                or any(
                    (d := _unit_distance(u, e)) is not None
                    and d <= _FOCUS_PICK_RADIUS
                    for u in army
                )
            )
        ]
        if dive_combat:
            focus = select_squad_focus_target(
                dive_combat, army, sticky_tag=self._focus_tag
            )
            focus_tag = getattr(focus, "tag", None) if focus is not None else None
            self._focus_tag = int(focus_tag) if focus_tag is not None else None
            self._harass_tag = None
            for unit in army:
                upos = getattr(unit, "position", None)
                unit_in_main = (
                    isinstance(upos, Point2) and _near_objective(unit, target)
                )
                local = select_local_acquire_target(
                    unit,
                    dive_combat,
                    assigned=focus,
                    return_fire=True,
                )
                if local is not None:
                    self._order_attack(
                        do, unit, local, enemies=enemies, point=target
                    )
                    continue
                if focus is not None and (
                    unit_in_main
                    or (
                        isinstance(upos, Point2)
                        and (d := _unit_distance(unit, focus)) is not None
                        and d <= _FOCUS_PICK_RADIUS
                    )
                ):
                    self._order_attack(
                        do, unit, focus, enemies=enemies, point=target
                    )
                    continue
                if unit_in_main:
                    # In the main fight — a-move into the combat ball, not SCVs.
                    march = (
                        getattr(focus, "position", None)
                        if focus is not None
                        else target
                    )
                    self._order_attack(
                        do,
                        unit,
                        None,
                        enemies=enemies,
                        point=march if isinstance(march, Point2) else target,
                    )
                    continue
                do(unit.move(target))
            return

        workers_safe = [
            e
            for e in enemies
            if _is_worker(e)
            and _near_objective(e, target)
            and pack_can_hit_enemy(army, e)
            and not zealots_near_point(
                e.position, enemies, radius=_LING_ZEALOT_AVOID_RADIUS
            )
        ]
        workers_any = [
            e
            for e in enemies
            if _is_worker(e)
            and _near_objective(e, target)
            and pack_can_hit_enemy(army, e)
        ]
        # With Zealots/Adepts on the field, only touch unguarded workers.
        workers = workers_safe if has_anti_melee else (workers_safe or workers_any)

        for unit in army:
            upos = getattr(unit, "position", None)
            near_worker = None
            if workers and isinstance(upos, Point2):
                near_worker = min(
                    workers,
                    key=lambda w: float(
                        getattr(w, "position", target).distance_to(upos)
                    ),
                )
            unit_in_main = _near_objective(unit, target)
            worker_in_reach = False
            if near_worker is not None and isinstance(upos, Point2):
                wpos = getattr(near_worker, "position", None)
                if isinstance(wpos, Point2):
                    worker_in_reach = (
                        float(upos.distance_to(wpos))
                        <= _FORCE_FORWARD_WORKER_STRIKE_RADIUS
                    )
            if unit_in_main or worker_in_reach:
                if near_worker is not None:
                    if _is_fragile_melee(unit) and self._avoid_zealots(
                        bot,
                        unit,
                        near_worker,
                        enemies,
                        toward=target,
                        do=do,
                    ):
                        continue
                    self._order_attack(
                        do, unit, near_worker, enemies=enemies, point=target
                    )
                    continue
                # In main, no safe worker: kite anti-melee or a-move the line.
                if has_anti_melee and _is_fragile_melee(unit):
                    if self._avoid_zealots(
                        bot,
                        unit,
                        None,
                        enemies,
                        toward=target,
                        do=do,
                    ):
                        continue
                self._order_attack(
                    do, unit, None, enemies=enemies, point=target
                )
                continue
            do(unit.move(target))

    def _avoid_zealots(
        self,
        bot: Any,
        unit: Any,
        unit_target: Optional[Any],
        enemies: Sequence[Any],
        *,
        toward: Optional[Point2],
        do: Any,
    ) -> bool:
        """
        Keep a Zergling out of Zealot reach. Returns True when an order was issued.

        1. A Zealot within ``_LING_ZEALOT_AVOID_RADIUS`` → move to a spot that
           is clear of every nearby Zealot (closest to the objective).
        2. The assigned target stands next to a Zealot → switch to the nearest
           drone that does not, or hold position clear of Zealots.
        """
        if not any(_is_ling_runby_ignore(e) for e in enemies):
            return False
        pos = getattr(unit, "position", None)
        if not isinstance(pos, Point2):
            return False
        reach = _LING_ZEALOT_AVOID_RADIUS + _LING_ZEALOT_FLEE_STEP + 2.0
        nearby = zealots_near_point(pos, enemies, radius=reach)

        tpos = getattr(unit_target, "position", None) if unit_target is not None else None
        goal = tpos if isinstance(tpos, Point2) else toward

        in_reach = zealots_near_point(pos, enemies, radius=_LING_ZEALOT_AVOID_RADIUS)
        if in_reach:
            dest = select_zealot_avoid_point(bot, pos, nearby, toward=goal)
            if dest is not None:
                do(unit.move(dest))
                return True
            return False

        if unit_target is None or not isinstance(tpos, Point2):
            return False
        if not zealots_near_point(tpos, enemies, radius=_LING_ZEALOT_AVOID_RADIUS):
            return False

        # Target is guarded by a Zealot: pick a drone that is not.
        safe_workers = [
            e
            for e in enemies
            if _is_worker(e)
            and isinstance(getattr(e, "position", None), Point2)
            and float(pos.distance_to(e.position)) <= _LING_ZEALOT_WORKER_SEARCH
            and not zealots_near_point(
                e.position, enemies, radius=_LING_ZEALOT_AVOID_RADIUS
            )
        ]
        if safe_workers:
            worker = min(safe_workers, key=lambda e: float(pos.distance_to(e.position)))
            self._order_attack(do, unit, worker, enemies=enemies, point=toward)
            return True
        hold = (
            select_zealot_avoid_point(bot, pos, nearby, toward=pos)
            if nearby
            else None
        )
        do(unit.move(hold if hold is not None else pos))
        return True

    def _end_all_in(self) -> None:
        self._all_in = False
        self._all_in_engaged = False
        self._all_in_hopeless_streak = 0

    @staticmethod
    def _order_attack(
        do: Any,
        unit: Any,
        wanted: Optional[Any],
        *,
        enemies: Sequence[Any],
        point: Optional[Point2],
    ) -> None:
        """
        Single exit for every hard attack order.

        A unit is never ordered onto a flyer it has no weapon for, whatever
        focus / harass / sticky / assignment logic picked upstream: it takes a
        nearby attackable ground target instead, else attack-moves to ``point``
        (attack-move ignores air for ground-only weapons).
        """
        tgt: Optional[Any] = wanted
        if tgt is not None and not isinstance(tgt, Point2):
            tgt = resolve_unit_attack_target(unit, tgt, enemies)
        if tgt is None:
            tgt = point
        if tgt is not None:
            do(unit.attack(tgt))

    def _begin_wave_hold(
        self,
        enemies: Sequence[Any],
        ready: Optional[Sequence[Any]] = None,
    ) -> None:
        """Latch a rebuild hold from the combatants visible at collapse time."""
        self._holding_for_wave = True
        count, power = enemy_combat_snapshot(enemies, ready)
        # Peak only at latch time — live refreshes shrink via ``_refresh_wave_threat``.
        if count > 0:
            self._wave_threat_count = max(self._wave_threat_count, count)
            self._wave_threat_power = max(self._wave_threat_power, power)

    def _refresh_wave_threat(
        self,
        enemies: Sequence[Any],
        ready: Optional[Sequence[Any]] = None,
    ) -> Tuple[int, float]:
        """
        Replace remembered threat with currently visible combatants.

        Dead / fogged units leave the snapshot so a wiped enemy army does not
        keep the pack parked for a rebound sized to the old fight. Flyers the
        pack cannot shoot never count (see :func:`enemy_combat_snapshot`).
        """
        count, power = enemy_combat_snapshot(enemies, ready)
        self._wave_threat_count = count
        self._wave_threat_power = power
        return count, power

    def _clear_wave_hold(self) -> None:
        self._holding_for_wave = False
        self._wave_threat_count = 0
        self._wave_threat_power = 0.0
        self._attack_peak_ready = 0

    def _note_wave_collapse(
        self,
        enemies: Sequence[Any],
        ready: Optional[Sequence[Any]] = None,
    ) -> None:
        """Latch a failed wave for rebuild + strategy switch (roach/bane)."""
        self._begin_wave_hold(enemies, ready)
        self.army_crushed = True
        self._fight_committed = False
        self._commit_peel_streak = 0
        self._focus_tag = None
        self._harass_tag = None

    def apply(self, bot: Any, combat_cmd: Optional[Command]) -> None:
        do = getattr(bot, "do", None)
        # Skip Baneling morphs — attack/rally would cancel them (iter16: 538g
        # bank, nest up, zero Banelings). Also skip units that already got a
        # command this frame (executor morphs before combat). Latch covers the
        # gap before the morph order appears in unit.orders next observation.
        received = getattr(bot, "unit_tags_received_action", None)
        received_tags: Set[int] = received if isinstance(received, set) else set()
        morph_latched = getattr(self, "baneling_morph_tags", None)
        morph_tags: Set[int] = (
            set(int(t) for t in morph_latched)
            if isinstance(morph_latched, (set, frozenset, list, tuple))
            else set()
        )
        extra_ids = getattr(self, "baneling_morph_ability_ids", None)
        army = [
            u
            for u in self._iter_own_units(bot)
            if _is_army_unit(u)
            and not _is_morphing_baneling(u, extra_ability_ids=extra_ids)
            and int(getattr(u, "tag", -1)) not in received_tags
            and int(getattr(u, "tag", -1)) not in morph_tags
        ]
        home = _home_point(bot)

        if combat_cmd is None:
            # Waiting for the next attack order (roach rebound) — but if the
            # enemy is already in our base, fight immediately. Never ignore a
            # home raid just because ATTACK standing was cleared.
            enemies = self._iter_enemies(bot)
            base_threats = filter_attackable_enemies(
                bases_under_attack(bot, enemies), army
            )
            if base_threats and army:
                self._issue_home_defense_orders(
                    army,
                    base_threats,
                    fallback_target=home,
                    home=home if isinstance(home, Point2) else None,
                    do=do,
                )
                return
            # Park on the main ramp — not on the hatch/mineral line.
            park = own_main_ramp_park_point(bot) or home
            self._rally_army_home(bot, army, home=park, do=do)
            return

        target = combat_cmd.target_pos
        if target is None:
            if home is None:
                return
            target = home
        if not isinstance(target, Point2):
            target = Point2((float(target[0]), float(target[1])))

        if not army:
            self._retreating_tags.clear()
            self._reset_commit_latches()
            # An all-in ends when the army is dead; the next wave re-gates.
            self._end_all_in()
            if combat_cmd.command_type == CommandType.ATTACK:
                # Wiped — keep prior threat snapshot and latch tech switch.
                self._holding_for_wave = True
                if self._attack_peak_ready >= _MIN_WAVE_COLLAPSE_PEAK:
                    self.army_crushed = True
            self._focus_tag = None
            self._harass_tag = None
            return

        live_tags = {int(u.tag) for u in army if getattr(u, "tag", None) is not None}
        self._retreating_tags &= live_tags
        self._weapon_cd_peak = {
            t: v for t, v in self._weapon_cd_peak.items() if t in live_tags
        }

        if do is None:
            return

        engage_flag = getattr(combat_cmd, "engage_army", None)
        self._cmd_engage_army = engage_flag
        detach_n = getattr(combat_cmd, "detachment_size", None)
        hold_pos = getattr(combat_cmd, "hold_pos", None)
        if not isinstance(hold_pos, Point2):
            hold_pos = None
        rest_forward = bool(getattr(combat_cmd, "rest_forward", False))
        force_forward = bool(getattr(combat_cmd, "force_forward", False))
        flood_expanded = bool(getattr(combat_cmd, "flood_expanded", False))

        # Expo watch / harass tip: only N bodies to target; rest defend at hold.
        # Full ling worker-dive must never enter this split (2 tip + rest home).
        if (
            not force_forward
            and detach_n is not None
            and int(detach_n) > 0
            and army
            and combat_cmd.command_type
            in (CommandType.ATTACK, CommandType.DEFEND)
        ):
            self._apply_expo_watch_split(
                bot,
                army,
                enemies=self._iter_enemies(bot),
                target=target,
                home=home,
                hold_pos=hold_pos,
                detachment_size=int(detach_n),
                rest_forward=rest_forward,
                do=do,
            )
            return

        if force_forward:
            # Clear stale expo-watch tip so leftover tags cannot strand 2 lings.
            self._expo_watch_tip_tags.clear()
            # Commit-dive owns the whole frame: do NOT fall through into
            # attack-move / Zealot-avoid / natural-focus logic. Attack-moving
            # toward the main used to stop the pack on the natural screen
            # forever (avoid dance + outer-building focus).
            # L18: Lings + Banelings dive; Roaches stay home until the Roach
            # attack gate — but they must *fight* a home raid (never move
            # soft-lock). Banelings used to be parked as home_guard so only
            # 1–2 leftover Lings trickled into the main.
            if (
                combat_cmd.command_type == CommandType.ATTACK
                and isinstance(target, Point2)
                and army
                and do is not None
            ):
                divers = [u for u in army if _is_force_forward_diver(u)]
                home_guard = [
                    u for u in army if not _is_force_forward_diver(u)
                ]
                enemies = self._iter_enemies(bot)
                if home_guard:
                    self._park_or_defend_home_guard(
                        bot,
                        home_guard,
                        enemies=enemies,
                        home=home,
                        do=do,
                    )
                if divers:
                    self._apply_force_forward_dive(
                        bot,
                        divers,
                        enemies=enemies,
                        target=target,
                        home=home,
                        do=do,
                        flood_expanded=flood_expanded,
                    )
                return

        if combat_cmd.command_type == CommandType.ATTACK:
            enemies = self._iter_enemies(bot)
            self._update_enemy_main_cleared(bot, enemies, army)
            # Army planner: harass / avoid — never start all-in; peel if crushed.
            if engage_flag is False:
                if self._all_in:
                    self._end_all_in()
                if army and do is not None:
                    combat_vis = [
                        e
                        for e in enemies
                        if _is_enemy_combatant(e) and pack_can_hit_enemy(army, e)
                    ]
                    if combat_vis and is_heavily_outmatched(army, combat_vis):
                        rally = (
                            own_main_ramp_park_point(bot)
                            or home
                            or target
                        )
                        if rally is not None:
                            for unit in army:
                                do(unit.move(rally))
                        return
            # Attack-gate / L19–L20 full push (engage_army=True): commit the
            # whole Roach ball together — no tip-12 / advantage peel trickle.
            if (
                engage_flag is True
                and not self._all_in
                and rebound_has_roach_wave(army, min_roaches=_REBOUND_MIN_ARMY)
            ):
                self._begin_all_in()
            if self._all_in:
                # A ling-only remnant after Roaches/Banelings die is not an
                # all-in — re-latch the crush hold so tip Lings stop diving.
                still_tech = rebound_has_roach_wave(
                    army, min_roaches=1
                ) or rebound_has_bane_wave(
                    army, bot, min_banelings=1, min_army=6
                )
                if not still_tech:
                    self._end_all_in()
                    self._note_wave_collapse(enemies, army)
                else:
                    # Committed rebound all-in — own code path, none of the
                    # peel / hold / soft-retreat logic below applies any more.
                    self._apply_all_in(
                        bot, army, enemies, target=target, home=home, do=do
                    )
                    return
            # Only raiders the army can actually shoot make this a home
            # defense. Mutalisks over the hatch must not cancel the wave hold
            # and send a ground-only tip across the map "to defend".
            base_threats = filter_attackable_enemies(
                bases_under_attack(bot, enemies), army
            )
            defending_home = bool(base_threats)

            # Soft-retreat only on the attack march — never while the base is
            # under fire (damaged units must still help clear the raid).
            ready: List[Any] = []
            for unit in army:
                if not defending_home and self._handle_retreat(
                    bot,
                    unit,
                    do,
                    army=army,
                    home=home,
                    toward=target,
                ):
                    continue
                ready.append(unit)

            if defending_home:
                # Cancel attack-wave camping; everyone available fights at home.
                self._retreating_tags.clear()
                self._clear_wave_hold()
                self._reset_commit_latches()

            if not ready:
                if not defending_home:
                    self._note_wave_collapse(enemies, army)
                return

            # Track peak + detect collapsed first/follow-up waves so newborns
            # rally home instead of trickling across the map one-by-one.
            # ling_rush worker dive (force_forward): never latch a home hold —
            # that pulled 10/12 lings off the enemy natural back to our ramp.
            if (
                not force_forward
                and not self._holding_for_wave
                and not defending_home
            ):
                self._attack_peak_ready = max(self._attack_peak_ready, len(ready))
                peak = self._attack_peak_ready
                collapsed = (
                    peak >= _MIN_WAVE_COLLAPSE_PEAK
                    and len(ready) <= int(peak * _WAVE_COLLAPSE_FRAC)
                )
                # Timing wave (~6) can leave 2–3 survivors still fight-committed;
                # pull them home even when they sit just above the fraction cut.
                tip_leftover = (
                    peak >= _MIN_WAVE_COLLAPSE_PEAK
                    and len(ready) <= _MAX_TIP_CONTINUE
                )
                if collapsed or tip_leftover:
                    self._note_wave_collapse(enemies, ready)
            elif force_forward:
                self._attack_peak_ready = max(self._attack_peak_ready, len(ready))

            # Broodlings after a building dies: step back until they despawn —
            # except at home, where we must clear them off the mineral line.
            broodlings = nearby_broodlings(enemies, ready)
            if broodlings and not defending_home:
                for unit in ready:
                    dest = select_disengage_move_target(
                        unit.position, broodlings, home=home or target
                    )
                    if dest is not None:
                        do(unit.move(dest))
                return

            # After a wiped / failed wave: rebuild a wave sized to the *live*
            # enemy. Dead combatants drop out of the snapshot. If none remain,
            # release immediately and siege — do not walk home first (that gave
            # the opponent free rebuild time while a forward army sat idle).
            # Home raids always interrupt the hold.
            if self._holding_for_wave and not defending_home:
                # Unattackable flyers never count: no wave is "big enough"
                # for Void Rays it has no weapon against.
                visible_combat, _ = self._refresh_wave_threat(enemies, ready)
                rally = home if home is not None else target
                rallied = (
                    isinstance(rally, Point2)
                    and pack_rallied_at(ready, rally)
                )
                if self.army_crushed:
                    # After the ling wipe: stay home until a Roach- or
                    # Baneling-led rebound is ready. Fog / empty threat must
                    # NOT release leftover Lings into another tip dive.
                    combat_vis = [
                        e
                        for e in enemies
                        if _is_enemy_combatant(e)
                        and pack_can_hit_enemy(ready, e)
                    ]
                    if (
                        rallied
                        and rebound_has_tech_wave(ready, bot)
                        and pack_is_clustered(ready)
                        and rebound_army_is_superior(
                            ready,
                            combat_vis,
                            remembered_power=self._wave_threat_power,
                            bot=bot,
                        )
                    ):
                        self._clear_wave_hold()
                elif visible_combat == 0:
                    self._clear_wave_hold()
                elif (
                    wave_rebuild_ready(
                        ready,
                        threat_count=self._wave_threat_count,
                        threat_power=self._wave_threat_power,
                    )
                    and rallied
                ):
                    self._clear_wave_hold()
                elif (
                    rallied
                    and self._attack_peak_ready > 0
                    and self._attack_peak_ready < _MIN_ENGAGE_COUNT
                    and len(ready) >= _MIN_WAVE_REBUILD
                    and len(ready)
                    >= max(_MIN_WAVE_REBUILD, int(self._attack_peak_ready * 0.70))
                ):
                    # Opening timing wipe (peak < 12): do not sit home forever
                    # waiting for a 2× rebound while larva is dry (iter2 0/27 —
                    # 13 Lings idle with 1370m). Larger failed waves still use
                    # required_wave_size / threat scaling above.
                    self._clear_wave_hold()

            if (
                self._holding_for_wave
                and not self._fight_committed
                and not defending_home
                and not force_forward
            ):
                # Always rally home for the next wave — kite-to-range camping
                # mid-map left tip leftovers feeding forever.
                rally = home if home is not None else target
                for unit in ready:
                    if rally is not None:
                        do(unit.move(rally))
                return

            local_enemies = local_enemy_combatants(enemies, ready)
            if defending_home:
                # Pull the whole army onto the raid — not just units already
                # standing next to it (mid-map ATTACK packs must turn around).
                local_enemies = list(base_threats) or local_enemies
            # Fight-power / focus / wave gates ignore flyers we cannot shoot
            # (Broodlord vs Roach). They still count for under-fire and kite.
            fight_enemies = filter_attackable_enemies(local_enemies, ready)
            anchors, fragile = split_ready_by_role(ready)
            if defending_home:
                # Every ready combat body joins — no Hellion-style peel at home.
                commit_a = bool(anchors) or not fragile
                commit_f = bool(fragile)
                if anchors:
                    self._anchor_disengaging = False
                    self._anchor_advantage_streak = 0
                if fragile:
                    self._fragile_disengaging = False
                    self._fragile_advantage_streak = 0
            else:
                commit_a, commit_f = self._commit_by_role(
                    bot, anchors, fragile, fight_enemies
                )
            # Already eating shots from a tradeable foe → fight back.
            # (Crushing surround must NOT clear the disengage latch here — that
            # would re-engage after one frame when a blob suddenly looks favored.)
            hopeless = is_hopeless_fight(ready, fight_enemies)
            if local_enemies and should_trade_under_fire(ready, local_enemies):
                if anchors and should_trade_under_fire(anchors, local_enemies):
                    commit_a = True
                    self._anchor_disengaging = False
                    self._anchor_advantage_streak = 0
                if fragile and should_trade_under_fire(fragile, local_enemies):
                    commit_f = True
                    self._fragile_disengaging = False
                    self._fragile_advantage_streak = 0

            # Stay on the current focus until it dies or the fight is hopeless.
            # Leaving the engage bubble must not clear this (attack/flee loops).
            sticky_focus = _unit_by_tag(enemies, self._focus_tag)
            if sticky_focus is not None and not pack_can_hit_enemy(
                ready, sticky_focus
            ):
                # Drop Broodlord (etc.) stickiness for ground-only packs.
                sticky_focus = None
                self._focus_tag = None
            sticky_foes: Sequence[Any]
            if sticky_focus is not None and fight_enemies:
                sticky_foes = fight_enemies
            elif sticky_focus is not None:
                sticky_foes = [sticky_focus]
            else:
                sticky_foes = fight_enemies
            hopeless_sticky = (
                is_hopeless_fight(ready, sticky_foes) if sticky_foes else False
            )
            if (
                self._fight_committed
                and sticky_focus is not None
                and not hopeless_sticky
            ):
                self._commit_peel_streak = 0
                if anchors:
                    commit_a = True
                    self._anchor_disengaging = False
                    self._anchor_advantage_streak = 0
                if fragile and (
                    not anchors
                    or fragile_units_should_join(
                        fragile, anchors, sticky_foes
                    )
                    or should_trade_under_fire(fragile, sticky_foes)
                    or has_crushing_melee_surround(
                        list(anchors) + list(fragile), sticky_foes
                    )
                    or _is_unit_priority_target(sticky_focus)
                ):
                    commit_f = True
                    self._fragile_disengaging = False
                    self._fragile_advantage_streak = 0
            elif self._fight_committed and (
                sticky_focus is None or hopeless_sticky
            ):
                self._commit_peel_streak += 1
                if (
                    sticky_focus is None
                    or self._commit_peel_streak >= _COMMIT_PEEL_FRAMES
                ):
                    self._fight_committed = False
                    self._commit_peel_streak = 0
                    # Hopeless vs remaining combatants → rebuild at home.
                    # Focus died with only buildings / workers left → keep
                    # sieging (do not park a large army idle at the rally).
                    combat_left, _ = enemy_combat_snapshot(enemies, ready)
                    if (
                        hopeless_sticky
                        and combat_left > 0
                        and not defending_home
                    ):
                        threat_src = (
                            sticky_foes if sticky_foes else enemies
                        )
                        self._note_wave_collapse(threat_src, ready)

            # Wait for a real wave — tip-of-the-spear 2-ling dives get deleted.
            # Gate on attackable combatants only (a lone Broodlord is not a
            # "wait for 12" fight when we cannot shoot it). Home defense never
            # waits for a rebound wave — every body fights the raid.
            # Timing packs (pure melee, peak still the opening wave) use floor 6.
            timing_floor = (
                _MIN_TIMING_ENGAGE_COUNT
                if (
                    not self.army_crushed
                    and fragile
                    and not anchors
                    and self._attack_peak_ready < _MIN_ENGAGE_COUNT
                )
                else None
            )
            wave_ok = (
                True
                if defending_home or force_forward
                else enough_army_to_engage(
                    ready, fight_enemies, toward=target, min_engage=timing_floor
                )
            )
            # Classic opening (6–7 lings): COMMIT through the screen to workers.
            # Advantage latch used to walk the timing home every skirmish.
            # Larger packs keep the latch / doomed-kite abort; tip leftovers
            # and wave-holds are never force-committed.
            # force_forward (ling scout dive): always commit every body — packs
            # of 8–12 were peeling home because force-commit capped at 7.
            if force_forward and not defending_home and fragile:
                commit_f = True
                self._fragile_disengaging = False
                self._fragile_advantage_streak = 0
            elif (
                wave_ok
                and not defending_home
                and not self.army_crushed
                and not self._holding_for_wave
                and fragile
                and not anchors
                and fight_enemies
                and _MIN_TIMING_ENGAGE_COUNT
                <= len(ready)
                <= _MAX_TIMING_FORCE_COMMIT
                and self._attack_peak_ready < _MIN_ENGAGE_COUNT
                and not is_heavily_outmatched(ready, fight_enemies)
            ):
                commit_f = True
                self._fragile_disengaging = False
                self._fragile_advantage_streak = 0
            if fight_enemies and not wave_ok and not force_forward:
                # Under heavy fire with almost nobody left: still try to fight
                # rather than stand still, but otherwise hold for regroup.
                under = should_trade_under_fire(ready, local_enemies)
                if not under or len(ready) <= _MAX_TIP_CONTINUE:
                    commit_a = False
                    commit_f = False
                    self._anchor_disengaging = True
                    self._fragile_disengaging = True
                # Tiny leftover after a real wave: clear sticky commit and latch
                # a home hold so 2 lings do not keep diving alone.
                if (
                    len(ready) <= _MAX_TIP_CONTINUE
                    and self._attack_peak_ready >= _MIN_WAVE_COLLAPSE_PEAK
                ):
                    self._fight_committed = False
                    if not self._holding_for_wave:
                        self._begin_wave_hold(enemies, ready)

            # Never feed ≤3 lings into enemy *army* (workers alone are OK for a
            # runby). Covers newborn 2-packs that morph after the wave left.
            # Skip during force_forward scout dive — the whole pack stays up.
            army_foes = [
                e
                for e in fight_enemies
                if _is_enemy_combatant(e) and not _is_worker(e)
            ]
            if (
                not force_forward
                and not defending_home
                and army_foes
                and len(ready) <= _MAX_TIP_CONTINUE
            ):
                commit_a = False
                commit_f = False
                self._fight_committed = False
                self._anchor_disengaging = True
                self._fragile_disengaging = True
                if (
                    self._attack_peak_ready >= _MIN_WAVE_COLLAPSE_PEAK
                    and not self._holding_for_wave
                ):
                    self._begin_wave_hold(enemies, ready)

            # Air-to-ground flyers (Broodlord, Mutalisk, …): ground packs cannot
            # delete them, so do not kite/peel — commit every ready body onto
            # attackable targets (buildings / ground army) instead.
            a2g_near = nearby_air_to_ground(enemies, ready)
            if a2g_near and wave_ok:
                if anchors:
                    commit_a = True
                    self._anchor_disengaging = False
                    self._anchor_advantage_streak = 0
                if fragile:
                    commit_f = True
                    self._fragile_disengaging = False
                    self._fragile_advantage_streak = 0

            # After a crushed timing wave: never send tip Lings alone.
            # Require a Roach- or Baneling-led clustered Überzahl, then go.
            if self.army_crushed and not defending_home:
                combat_vis = [
                    e
                    for e in enemies
                    if _is_enemy_combatant(e) and pack_can_hit_enemy(ready, e)
                ]
                clustered = pack_is_clustered(ready)
                superior = rebound_army_is_superior(
                    ready,
                    combat_vis,
                    remembered_power=self._wave_threat_power,
                    bot=bot,
                )
                tech_wave = rebound_has_tech_wave(ready, bot)
                if not tech_wave or not clustered or not superior:
                    commit_a = False
                    commit_f = False
                    self._fight_committed = False
                    self._anchor_disengaging = True
                    self._fragile_disengaging = True
                    if not self._holding_for_wave:
                        self._begin_wave_hold(enemies, ready)
                    form = _centroid(ready)
                    rally = home if isinstance(home, Point2) else form
                    # Prefer home until tech wave exists; form-up only when
                    # the rebound is almost ready but still stretched.
                    if tech_wave and not clustered and form is not None:
                        rally = form
                    elif home is not None:
                        rally = home
                    if rally is not None:
                        for unit in ready:
                            do(unit.move(rally))
                    return
                # Joint wave — tech + leftover Lings leave as one ball,
                # and from here on it is an all-in: the gates above are not
                # re-checked every frame (a dip below the Überzahl margin or a
                # stretched siege ring used to pull the whole army back off
                # the enemy base). Soft-retreating bodies join as well.
                self._begin_all_in()
                self._apply_all_in(
                    bot, army, enemies, target=target, home=home, do=do
                )
                return

            attackers = []
            if commit_a:
                attackers.extend(anchors)
            if commit_f:
                attackers.extend(fragile)
            any_commit = bool(attackers)

            # Abort a doomed mid-map kite after sustained refuse+underdog.
            # One-frame crush blocked the advantage latch (re-engage forever
            # stuck behind army_crushed → roach gate). Tip leftovers still
            # crush immediately via wave-hold paths above.
            doomed = (
                not force_forward
                and not any_commit
                and not defending_home
                and not self._all_in
                and fight_enemies
                and self._attack_peak_ready >= _MIN_WAVE_COLLAPSE_PEAK
                and is_heavily_outmatched(ready, fight_enemies)
            )
            if doomed:
                self._doomed_kite_streak += 1
            else:
                self._doomed_kite_streak = 0
            if doomed and self._doomed_kite_streak >= _DOOMED_KITE_FRAMES:
                self._note_wave_collapse(fight_enemies, ready)
                self._doomed_kite_streak = 0
                rally = home if isinstance(home, Point2) else target
                if rally is not None:
                    for unit in ready:
                        do(unit.move(rally))
                return

            focus = None
            harass = None
            assignments: Dict[int, Any] = {}
            if any_commit:
                if defending_home:
                    # Focus the raid at home — ignore mid-map siege objectives.
                    # No "or everything" fallback: an all-flyer pool must stay
                    # empty rather than hand a Mutalisk to ground-only units.
                    raid_pool = filter_attackable_enemies(
                        base_threats, attackers
                    )
                    focus = select_squad_focus_target(
                        raid_pool,
                        attackers,
                        sticky_tag=self._focus_tag,
                    )
                    harass = None
                else:
                    # force_forward dive OR full-army push (engage_army): keep
                    # the objective on the enemy MAIN — do not let a visible
                    # natural steal focus / mop expos first (L22).
                    # Exception (L24): once the main is cleared and buildings
                    # are already in vision, do not pin focus to a search pad
                    # — raze known structures before map sweep.
                    known_bld = (
                        self.enemy_main_cleared
                        and bool(
                            self._visible_enemy_buildings(enemies, attackers)
                        )
                    )
                    if known_bld:
                        # Pause pad search while razing detected buildings (L24).
                        self._clear_mop_search()
                    dive_obj = (
                        target
                        if (
                            force_forward or engage_flag is True
                        )
                        and isinstance(target, Point2)
                        and not known_bld
                        else None
                    )
                    focus = select_objective_focus(
                        enemies,
                        attackers,
                        sticky_tag=self._focus_tag,
                        home=home,
                        objective=dive_obj,
                    )
                    harass = (
                        None
                        if dive_obj is not None
                        else select_harass_target(enemies, attackers, focus)
                    )
                if not defending_home:
                    sticky_h = _unit_by_tag(enemies, self._harass_tag)
                    if (
                        sticky_h is not None
                        and focus is not None
                        and _is_siege_objective(focus)
                        and sticky_h is not focus
                        # A sticky peel can turn into a flyer (Viking lift-off,
                        # last Hydra died) — never keep it then.
                        and pack_can_hit_enemy(attackers, sticky_h)
                        and _harass_still_relevant(sticky_h, attackers, focus)
                    ):
                        harass = sticky_h
                worker_pool = (
                    []
                    if defending_home
                    else [e for e in enemies if _is_worker(e)]
                )
                # Worker-only: outer toward our base. Siege peels: near the objective
                # (do not peel onto a scout sitting between us and home).
                if focus is not None and _is_siege_objective(focus):
                    focus_pos = getattr(focus, "position", None)
                    pack_ref = (
                        focus_pos
                        if isinstance(focus_pos, Point2)
                        else _centroid(attackers)
                    )
                elif isinstance(home, Point2):
                    pack_ref = home
                else:
                    pack_ref = _centroid(attackers)
                assignments = assign_attack_targets(
                    attackers,
                    primary=focus,
                    harass=harass,
                    workers=worker_pool,
                    ref=pack_ref,
                )
                focus_tag = getattr(focus, "tag", None) if focus is not None else None
                self._focus_tag = int(focus_tag) if focus_tag is not None else None
                harass_tag = (
                    getattr(harass, "tag", None) if harass is not None else None
                )
                self._harass_tag = int(harass_tag) if harass_tag is not None else None
                if focus is not None:
                    self._fight_committed = True
                    self._commit_peel_streak = 0
            else:
                if not self._fight_committed:
                    self._focus_tag = None
                    self._harass_tag = None
            # Keep legacy mirror flags in sync after forced commits.
            if fragile and not anchors:
                self._disengaging = self._fragile_disengaging
            elif anchors and not fragile:
                self._disengaging = self._anchor_disengaging
            else:
                self._disengaging = (
                    self._anchor_disengaging and self._fragile_disengaging
                )

            toward: Optional[Point2] = None
            front_anchor: Optional[Point2] = None
            march_toward = target
            mop_split = False
            focus_pos = getattr(focus, "position", None) if focus is not None else None
            if force_forward and isinstance(target, Point2):
                # Always keep marching on the main. Only snap onto a focus
                # that is already inside the main (workers / TH) — never a
                # natural building or Zealot screen mid-path.
                if (
                    isinstance(focus_pos, Point2)
                    and float(focus_pos.distance_to(target))
                    <= _FORCE_FORWARD_OBJECTIVE_RADIUS
                ):
                    march_toward = focus_pos
            elif isinstance(focus_pos, Point2):
                march_toward = focus_pos
            elif self.enemy_main_cleared and not defending_home:
                # Main gone, nothing visible — multi-wing mop (L23).
                fb = target if isinstance(target, Point2) else Point2((0.0, 0.0))
                march_toward = self._hidden_base_march_point(
                    bot, ready, enemies, fallback=fb
                )
                mop_split = bool(self._mop_march_by_tag)
            if any_commit and local_enemies:
                toward = march_toward
                front_anchor = front_pack_anchor(attackers, toward)
            elif ready:
                # March as one ball — stragglers catch the tip before trickling in.
                toward = march_toward
                front_anchor = front_pack_anchor(ready, toward)

            for unit in ready:
                # Pure-ling / pure-roach: empty role is unused — fall through.
                if _is_fragile_melee(unit):
                    unit_commit = commit_f if fragile else commit_a
                else:
                    unit_commit = commit_a if anchors else commit_f

                if not unit_commit:
                    # Sit out / kite / wait for the wave. Undersized tips fall
                    # back home (join the next wave) — never walk home-spawned
                    # 2-lings into the tip that is already dying in their army.
                    group = fragile if _is_fragile_melee(unit) else anchors
                    fall_home = (
                        not force_forward
                        and (
                            (local_enemies and not wave_ok)
                            or (not wave_ok and self._holding_for_wave)
                            or is_heavily_outmatched(group, local_enemies)
                            or (
                                not any_commit
                                and local_enemies
                                and is_heavily_outmatched(ready, local_enemies)
                                and wave_ok
                            )
                            or (
                                len(ready) <= _MAX_TIP_CONTINUE
                                and self._attack_peak_ready
                                >= _MIN_WAVE_COLLAPSE_PEAK
                            )
                        )
                    )
                    if fall_home and home is not None:
                        dest = home
                    elif force_forward and not unit_commit:
                        # Stay on the scout objective — never own main/ramp.
                        dest = target
                    elif local_enemies:
                        dest = select_disengage_move_target(
                            unit.position, local_enemies, home=home or target
                        )
                    elif front_anchor is not None and wave_ok:
                        dest = front_anchor
                    else:
                        dest = home or target
                    if dest is not None:
                        do(unit.move(dest))
                    continue
                unit_tag = getattr(unit, "tag", None)
                unit_target = (
                    assignments.get(int(unit_tag))
                    if unit_tag is not None
                    else focus
                )
                if _is_baneling(unit):
                    unit_target = prefer_baneling_target(
                        enemies, unit, fallback=unit_target
                    )
                # Lings ignore Zealots as targets but must never stand next to
                # one: step away, and only hit drones that are clear of them.
                if _is_fragile_melee(unit) and not defending_home:
                    if self._avoid_zealots(
                        bot,
                        unit,
                        unit_target,
                        enemies,
                        toward=march_toward,
                        do=do,
                    ):
                        continue
                # In bump range of a mobile: melee fights immediately (do not
                # walk past into a hard building target). Ranged defer to the
                # stutter-step block below so they can kite on cooldown.
                local = select_local_acquire_target(
                    unit, enemies, assigned=unit_target
                )
                unit_march = (
                    self._mop_march_for(unit, march_toward)
                    if mop_split
                    else march_toward
                )
                ranged = is_ranged_stutter_unit(unit)
                if local is not None and not ranged:
                    self._order_attack(
                        do, unit, local, enemies=enemies, point=unit_march
                    )
                    continue
                # Keep the ball together: rear units catch the tip before diving.
                # Rebound waves stay tight even while marching (no tip trickle).
                # Multi-wing mop skips cohesion — wings must fan out (L23).
                cohesion_r = (
                    _COHESION_RADIUS
                    if (local_enemies and any_commit) or self.army_crushed
                    else _MARCH_COHESION_RADIUS
                )
                if (
                    not mop_split
                    and unit_needs_regroup(
                        unit, front_anchor, toward=toward, radius=cohesion_r
                    )
                    and (unit_target is focus or unit_target is None)
                ):
                    dest = front_anchor if front_anchor is not None else toward
                    if dest is not None:
                        do(unit.move(dest))
                    continue
                # Ranged stutter-step: after a shot, step ~3 toward home / open
                # ground until ~90% of the weapon cooldown has elapsed.
                if ranged:
                    dest = self._stutter_step_dest(unit, local_enemies, home)
                    if dest is not None:
                        do(unit.move(dest))
                        continue
                # Every hard target goes through the per-unit flyer gate.
                wanted = local
                if wanted is None:
                    wanted = unit_target if unit_target is not None else focus
                self._order_attack(
                    do, unit, wanted, enemies=enemies, point=unit_march
                )
        elif combat_cmd.command_type == CommandType.DEFEND:
            # Standing DEFEND: fight anything near bases / the defend point.
            # Never soft-retreat — damaged units still help clear the raid.
            # An explicit DEFEND also ends a running all-in.
            self._end_all_in()
            enemies = self._iter_enemies(bot)
            bases = own_base_positions(bot)
            if isinstance(target, Point2) and not any(
                float(target.distance_to(b)) <= 1.0 for b in bases
            ):
                bases = list(bases) + [target]
            threats = enemies_threatening_bases(
                enemies, bases, radius=_BASE_DEFEND_RADIUS
            )
            if not threats:
                # Nothing in the bubble — hold the defend point.
                self._retreating_tags.clear()
                self._reset_commit_latches()
                self._clear_wave_hold()
                self._focus_tag = None
                self._harass_tag = None
                for unit in army:
                    do(unit.move(target))
                return
            self._issue_home_defense_orders(
                army,
                threats,
                fallback_target=target,
                home=home if isinstance(home, Point2) else None,
                do=do,
            )

    def _home_guard_threats(
        self,
        bot: Any,
        home_guard: Sequence[Any],
        enemies: Sequence[Any],
        *,
        home: Optional[Point2],
    ) -> List[Any]:
        """
        Raiders the home-guard must fight.

        Includes the hatchery bubble **and** enemies on the ramp / on top of
        the guard — L18 park is often outside ``_BASE_DEFEND_RADIUS``.
        """
        threats = list(bases_under_attack(bot, enemies))
        if threats:
            return threats
        anchors: List[Point2] = []
        ramp = own_main_ramp_park_point(bot)
        if isinstance(ramp, Point2):
            anchors.append(ramp)
        if isinstance(home, Point2):
            anchors.append(home)
        for u in home_guard:
            pos = getattr(u, "position", None)
            if isinstance(pos, Point2):
                anchors.append(pos)
        return enemies_threatening_bases(
            enemies, anchors, radius=_HOME_GUARD_CONTACT_RADIUS
        )

    def _park_or_defend_home_guard(
        self,
        bot: Any,
        home_guard: Sequence[Any],
        *,
        enemies: Sequence[Any],
        home: Optional[Point2],
        do: Any,
    ) -> None:
        """
        L18 home-guard: park on own main ramp when safe; fight when raided.

        Never issue only ``move`` while enemies are chewing the guard — that
        soft-locks Roaches so they never fire (replay 20261206_153626).
        """
        if do is None or not home_guard:
            return
        threats = self._home_guard_threats(
            bot, home_guard, enemies, home=home
        )
        ramp = own_main_ramp_park_point(bot) or home
        if threats:
            self._issue_home_defense_orders(
                home_guard,
                threats,
                fallback_target=ramp if isinstance(ramp, Point2) else home,
                home=home if isinstance(home, Point2) else None,
                do=do,
            )
            return
        if isinstance(ramp, Point2):
            for unit in home_guard:
                _issue_move_if_far(do, unit, ramp)

    def _issue_home_defense_orders(
        self,
        army: Sequence[Any],
        threats: Sequence[Any],
        *,
        fallback_target: Optional[Point2],
        do: Any,
        home: Optional[Point2] = None,
    ) -> None:
        """
        All combat units fight a base raid — no soft retreat, no wave hold.

        Used from ATTACK (defending_home), DEFEND, and the no-standing-combat
        wait (roach rebound) so a home raid is never ignored. Ranged bodies
        still stutter-step on cooldown (same kite as the ATTACK path).
        """
        if do is None or not army or not threats:
            return
        self._retreating_tags.clear()
        self._reset_commit_latches()
        self._clear_wave_hold()
        # Flyers the army cannot shoot are never a raid focus (no "or all
        # threats" fallback) — a Mutalisk-only raid leaves ``focus`` empty.
        raid_pool = filter_attackable_enemies(threats, army)
        focus = select_squad_focus_target(
            raid_pool, army, sticky_tag=self._focus_tag
        )
        focus_tag = getattr(focus, "tag", None) if focus is not None else None
        self._focus_tag = int(focus_tag) if focus_tag is not None else None
        self._harass_tag = None
        self._fight_committed = focus is not None
        kite_home = home if isinstance(home, Point2) else fallback_target
        for unit in army:
            local = select_local_acquire_target(unit, threats, assigned=focus)
            # Per-unit gate: in a mixed army the focus may be a flyer only the
            # Hydras can hit — Roaches take a ground raider or hold the point.
            wanted = local if local is not None else focus
            if is_ranged_stutter_unit(unit):
                dest = self._stutter_step_dest(unit, threats, kite_home)
                if dest is not None:
                    do(unit.move(dest))
                    continue
            self._order_attack(
                do,
                unit,
                wanted,
                enemies=threats,
                point=fallback_target,
            )

    def _stutter_step_dest(
        self,
        unit: Any,
        local_enemies: Sequence[Any],
        home: Optional[Point2],
    ) -> Optional[Point2]:
        """
        Where a ranged unit steps while its weapon cools, or ``None`` to shoot.

        Only enemies this unit can actually shoot trigger the dance: stepping
        back from a Broodlord after every hit on a Hatchery just halves the
        siege damage — it is not a target and cannot be out-ranged.
        """
        foes = [e for e in local_enemies if unit_can_hit_enemy(unit, e)]
        if not foes or not unit_near_kite_range(unit, foes):
            return None
        unit_tag = getattr(unit, "tag", None)
        utag = int(unit_tag) if unit_tag is not None else None
        cd = unit_weapon_cooldown(unit)
        peak = (
            float(self._weapon_cd_peak.get(utag, 0.0))
            if utag is not None
            else 0.0
        )
        if cd > peak:
            peak = cd
            if utag is not None:
                self._weapon_cd_peak[utag] = peak
        if ranged_weapon_ready(unit, peak):
            return None
        return select_kite_retreat_point(
            unit.position,
            home=home if isinstance(home, Point2) else None,
            threats=local_enemies,
        )

    def _apply_all_in(
        self,
        bot: Any,
        army: Sequence[Any],
        enemies: Sequence[Any],
        *,
        target: Point2,
        home: Optional[Point2],
        do: Any,
    ) -> None:
        """
        One frame of the committed rebound all-in.

        Contract while ``_all_in`` is latched:

        - EVERY combat body attacks (Roaches + leftover Lings): no role peel,
          no home soft-retreat, no wave hold, no tip-leftover pull-back, no
          worker harass detachment.
        - Exception: Roaches with Tunneling Claws still burrow-heal behind
          own lines (``_handle_retreat``) — that is the point of Claws.
        - The objective is enemy buildings (:func:`select_all_in_objective`).
          Defenders only get answered by the units they have in range
          (``return_fire``) — the pack does not chase army off the base, and
          never reacts to flyers it cannot shoot.
        - Marching: stay one ball until the tip reaches the enemy; after that
          nothing pulls the army back together.
        - Ends only when the army is dead, an explicit order replaces ATTACK,
          or the bodies in the fight are truly hopeless for several frames.
        - A raid on our own base is cleared by bodies still near home (fresh
          spawns); the forward pack does not turn around.
        """
        self._holding_for_wave = False

        # Drop non-burrow retreat latches (Lings etc.); keep Roach burrow heals.
        if not bot_has_upgrade(bot, UpgradeId.TUNNELINGCLAWS):
            self._retreating_tags.clear()
        else:
            live_roach = {
                int(u.tag)
                for u in army
                if getattr(u, "tag", None) is not None and is_roach_unit(u)
            }
            self._retreating_tags &= live_roach

        pack: List[Any] = []
        for unit in army:
            if self._handle_retreat(
                bot,
                unit,
                do,
                army=army,
                home=home,
                toward=target,
            ):
                continue
            pack.append(unit)
        if not pack:
            return
        base_threats = filter_attackable_enemies(
            bases_under_attack(bot, enemies), army
        )
        if base_threats:
            bases = own_base_positions(bot)
            guards = []
            for u in pack:
                dists = [_unit_distance(u, b) for b in bases]
                if any(
                    d is not None and d <= _ALL_IN_HOME_GUARD_RADIUS
                    for d in dists
                ):
                    guards.append(u)
            if guards:
                raid_focus = select_squad_focus_target(base_threats, guards)
                for unit in guards:
                    local = select_local_acquire_target(
                        unit, base_threats, assigned=raid_focus
                    )
                    self._order_attack(
                        do,
                        unit,
                        local if local is not None else raid_focus,
                        enemies=base_threats,
                        point=home if home is not None else target,
                    )
                guard_ids = {id(u) for u in guards}
                # Keep burrow-healers out of the siege pack (already filtered).
                pack = [u for u in pack if id(u) not in guard_ids]
            if not pack:
                return

        # Truly hopeless (sustained) is the only way out besides dying.
        if all_in_is_hopeless(pack, enemies):
            self._all_in_hopeless_streak += 1
        else:
            self._all_in_hopeless_streak = 0
        if self._all_in_hopeless_streak >= _COMMIT_PEEL_FRAMES:
            self._end_all_in()
            self._note_wave_collapse(enemies, pack)
            rally = home if home is not None else target
            for unit in pack:
                do(unit.move(rally))
            return

        self._attack_peak_ready = max(self._attack_peak_ready, len(pack))
        self._anchor_disengaging = False
        self._anchor_advantage_streak = 0
        self._fragile_disengaging = False
        self._fragile_advantage_streak = 0
        self._disengaging = False
        self._advantage_streak = 0

        self._update_enemy_main_cleared(bot, enemies, pack)
        # PUSH_MAIN target is the enemy start — raze main before expos (L22).
        # After main is gone: known buildings first (L24), else mop pads /
        # gaps (L23). Never pin main_obj to a search pad while structures
        # are already detected — that skipped them for empty-pad sweeps.
        known_buildings = self._visible_enemy_buildings(enemies, pack)
        mopping = bool(self.enemy_main_cleared and not known_buildings)
        if self.enemy_main_cleared and known_buildings:
            # Pause pad search while razing detected buildings (L24).
            self._clear_mop_search()
        main_obj = (
            None
            if (mopping or (self.enemy_main_cleared and known_buildings))
            else (target if isinstance(target, Point2) else None)
        )
        focus = select_all_in_objective(
            enemies,
            pack,
            sticky_tag=self._focus_tag,
            objective=main_obj,
        )
        if focus is None:
            # No building known yet (fog / still marching): fight what is in
            # the way, exactly like a normal attack wave would.
            focus = select_objective_focus(
                enemies,
                pack,
                sticky_tag=self._focus_tag,
                home=home,
                objective=main_obj,
            )
        focus_tag = getattr(focus, "tag", None) if focus is not None else None
        self._focus_tag = int(focus_tag) if focus_tag is not None else None
        self._harass_tag = None
        self._fight_committed = focus is not None
        self._commit_peel_streak = 0

        march = target
        focus_pos = getattr(focus, "position", None) if focus is not None else None
        if isinstance(focus_pos, Point2):
            march = focus_pos
        elif self.enemy_main_cleared:
            # Main cleared, fog hides other bases — multi-wing mop (L23).
            fb = target if isinstance(target, Point2) else Point2((0.0, 0.0))
            march = self._hidden_base_march_point(
                bot, pack, enemies, fallback=fb
            )

        if mopping:
            # Empty-map mop: never freeze the ball for cohesion — wings fan
            # out across pads / gaps (L23).
            self._all_in_engaged = True
        elif not self._all_in_engaged:
            if front_units_in_contact(pack, enemies, toward=march):
                self._all_in_engaged = True
            elif not pack_is_clustered(pack):
                # Still marching and the ball stretched (Lings outrun
                # Roaches) — close up on the pack, never back home.
                form = _centroid(pack)
                if form is not None:
                    for unit in pack:
                        do(unit.move(form))
                    return

        local_enemies = local_enemy_combatants(enemies, pack)
        for unit in pack:
            unit_target = focus
            if _is_baneling(unit):
                unit_target = prefer_baneling_target(
                    enemies, unit, fallback=focus
                )
            local = select_local_acquire_target(
                unit, enemies, assigned=unit_target, return_fire=True
            )
            unit_march = (
                self._mop_march_for(unit, march) if mopping else march
            )
            if is_ranged_stutter_unit(unit):
                dest = self._stutter_step_dest(unit, local_enemies, home)
                if dest is not None:
                    do(unit.move(dest))
                    continue
            self._order_attack(
                do,
                unit,
                local if local is not None else unit_target,
                enemies=enemies,
                point=unit_march,
            )

    def _apply_expo_watch_split(
        self,
        bot: Any,
        army: Sequence[Any],
        *,
        enemies: Sequence[Any],
        target: Optional[Point2],
        home: Optional[Point2],
        hold_pos: Optional[Point2],
        detachment_size: int,
        do: Any,
        rest_forward: bool = False,
    ) -> None:
        """
        Expo watch tip: never fight a defended army head-on.

        - Kill only *isolated* workers (no combat escort).
        - Tip scouts move-out; rest parks off-path (run-by) or on own ramp.
        - If a Zealot (etc.) chases into the staging pack: flee off-path, or
          surround only a *lone melee* when heavily outnumbering. Never
          soft-lock the pack on per-frame ``move`` to the natural.
        - Tip keep-out scales with ranged weapons — no ramp poke.
        """
        from src.teacher.runby_geometry import (
            combatants_near_point,
            enemy_has_ranged_combatants,
            flee_point_from_threats,
            pull_point_out_of_range,
            should_surround_lone_melee,
            tip_keep_out_radius,
        )

        self._end_all_in()
        self._cmd_engage_army = False

        combatants = [e for e in enemies if _is_enemy_combatant(e)]
        keep_out = tip_keep_out_radius(
            combatants,
            base=_EXPO_WATCH_TIP_KEEP_OUT,
            range_margin=_EXPO_WATCH_RANGE_MARGIN,
        )
        enemy_start = None
        starts = getattr(bot, "enemy_start_locations", None) or []
        if starts:
            try:
                enemy_start = Point2((float(starts[0].x), float(starts[0].y)))
            except (TypeError, ValueError, AttributeError):
                enemy_start = None

        # Forward staging must never fall back to the own main ramp — that
        # sent 10/12 lings home while 2 watched the natural.
        # Also never collapse rest onto the tip watch (natural): a chasing
        # Zealot then wipes the whole move-locked clump.
        if rest_forward:
            from src.teacher.runby_geometry import (
                rest_clears_leave_paths,
                runby_rest_staging_point,
            )

            # Always resolve through geometry so rest never idles on the
            # natural→own leave path (planner third / hold_pos alone was not
            # enough — live packs waited on the attack route and never ran by).
            if home is not None and enemy_start is not None:
                park = runby_rest_staging_point(
                    home,
                    enemy_start,
                    natural=target if isinstance(target, Point2) else None,
                    third=hold_pos if isinstance(hold_pos, Point2) else None,
                )
            else:
                park = hold_pos if isinstance(hold_pos, Point2) else None
                if park is None:
                    park = target if isinstance(target, Point2) else enemy_start
            if (
                isinstance(park, Point2)
                and home is not None
                and enemy_start is not None
                and not rest_clears_leave_paths(
                    park,
                    home,
                    enemy_start,
                    natural=target if isinstance(target, Point2) else None,
                )
            ):
                park = runby_rest_staging_point(
                    home,
                    enemy_start,
                    natural=target if isinstance(target, Point2) else None,
                    third=hold_pos if isinstance(hold_pos, Point2) else None,
                )
        else:
            park = (
                own_main_ramp_park_point(bot)
                or hold_pos
                or home
                or target
            )
        # L18: ling run-by is Zergling-only. Roaches (etc.) stay home — park on
        # the ramp when safe, but fight a home raid (move soft-lock used to
        # leave them walking while Adepts killed them).
        runby_army = list(army)
        if rest_forward:
            runby_army = [u for u in army if _is_zergling_unit(u)]
            home_guard = [u for u in army if not _is_zergling_unit(u)]
            if home_guard:
                self._park_or_defend_home_guard(
                    bot,
                    home_guard,
                    enemies=enemies,
                    home=home,
                    do=do,
                )

        tip = select_expo_watch_tip(
            runby_army,
            n=max(1, int(detachment_size)),
            sticky_tags=self._expo_watch_tip_tags,
        )
        tip_tags = {
            int(u.tag) for u in tip if getattr(u, "tag", None) is not None
        }
        self._expo_watch_tip_tags = set(tip_tags)
        rest = [
            u
            for u in runby_army
            if getattr(u, "tag", None) is None or int(u.tag) not in tip_tags
        ]

        # Shadow / pull-back anchor: off-path rest park for run-by, else home.
        tip_anchor = (
            park
            if rest_forward and isinstance(park, Point2)
            else (home or park)
        )

        field = enemy_combat_left_base(combatants, enemy_start)
        rest_cen = _centroid(rest) or (
            park if isinstance(park, Point2) else None
        )
        threats_on_rest = []
        if isinstance(rest_cen, Point2):
            threats_on_rest = combatants_near_point(
                rest_cen, combatants, radius=keep_out + 4.0
            )
        if not threats_on_rest and isinstance(park, Point2):
            threats_on_rest = combatants_near_point(
                park, combatants, radius=keep_out + 2.0
            )

        # Rest body orders.
        if rest:
            if threats_on_rest and should_surround_lone_melee(
                rest, threats_on_rest
            ):
                focus = threats_on_rest[0]
                for unit in rest:
                    if unit_can_hit_enemy(unit, focus):
                        do(unit.attack(focus))
                    else:
                        fp = getattr(focus, "position", None)
                        do(unit.attack(fp if isinstance(fp, Point2) else focus))
            elif threats_on_rest:
                for unit in rest:
                    up = getattr(unit, "position", None)
                    if not isinstance(up, Point2):
                        continue
                    flee = flee_point_from_threats(
                        up,
                        threats_on_rest,
                        toward=tip_anchor if isinstance(tip_anchor, Point2) else park,
                        step=_EXPO_WATCH_FLEE_STEP,
                    )
                    do(unit.move(flee))
            elif rest_forward:
                # Owner run-by: park near main off the leave path until
                # **move-out is confirmed**, then dive workers / attack-move
                # main. Never re-enter a held main (that wiped the pack).
                from src.teacher.runby_geometry import (
                    enemy_runby_move_out_confirmed,
                    runby_worker_dive_clear,
                )

                _MIN_REST_WORKER_DIVE = 4
                anchor = enemy_start or target or park
                dive_origin = (
                    park if isinstance(park, Point2) else rest_cen
                )
                move_out = (
                    isinstance(home, Point2)
                    and isinstance(enemy_start, Point2)
                    and enemy_runby_move_out_confirmed(
                        combatants,
                        enemy_start,
                        home,
                        # Tip target is the enemy natural when known.
                        natural=target if isinstance(target, Point2) else None,
                    )
                )
                dive_ok = (
                    move_out
                    and len(rest) >= _MIN_REST_WORKER_DIVE
                    and isinstance(dive_origin, Point2)
                    and isinstance(anchor, Point2)
                    and runby_worker_dive_clear(
                        dive_origin, anchor, combatants
                    )
                )
                safe = (
                    isolated_enemy_workers(enemies, combatants=combatants)
                    if dive_ok
                    else []
                )
                if dive_ok and not safe and anchor is not None:
                    safe = [
                        e
                        for e in enemies
                        if _is_worker(e)
                        and isinstance(getattr(e, "position", None), Point2)
                        and float(e.position.distance_to(anchor)) <= 18.0
                    ]
                if dive_ok and safe and anchor is not None:
                    focus = min(
                        safe,
                        key=lambda w: float(
                            getattr(w, "position", anchor).distance_to(anchor)
                        ),
                    )
                    for unit in rest:
                        if unit_can_hit_enemy(unit, focus):
                            do(unit.attack(focus))
                        else:
                            wp = getattr(focus, "position", None)
                            do(
                                unit.attack(
                                    wp if isinstance(wp, Point2) else focus
                                )
                            )
                elif dive_ok and anchor is not None:
                    # Move-out confirmed, path clear, FoW OK → run-by the main.
                    for unit in rest:
                        do(unit.attack(anchor))
                elif isinstance(park, Point2):
                    # Waiting for move-out / dive blocked: stay at near-main park.
                    for unit in rest:
                        _issue_move_if_far(do, unit, park)
            elif isinstance(park, Point2):
                for unit in rest:
                    _issue_move_if_far(do, unit, park)

        if not tip:
            return

        # Tip: flee first if a Zealot (etc.) is on top of them.
        tip_free = []
        for unit in tip:
            up = getattr(unit, "position", None)
            if isinstance(up, Point2):
                close = combatants_near_point(up, combatants, radius=keep_out)
                if close:
                    flee = flee_point_from_threats(
                        up,
                        close,
                        toward=tip_anchor if isinstance(tip_anchor, Point2) else home,
                        step=_EXPO_WATCH_FLEE_STEP,
                    )
                    do(unit.move(flee))
                    continue
            tip_free.append(unit)
        if not tip_free:
            return

        # 1) Isolated worker pick (no ranged cover). Skip when hard anti-ling
        #    sit near the tip — that was the main-ramp poke wipe.
        from src.teacher.runby_geometry import (
            pull_tip_off_enemy_main,
            unit_is_hard_anti_ling,
        )

        tip_cen = _centroid(tip_free) or target or tip_anchor
        hard_near_tip = False
        if isinstance(tip_cen, Point2):
            hard_near_tip = any(
                unit_is_hard_anti_ling(e)
                and isinstance(getattr(e, "position", None), Point2)
                and float(e.position.distance_to(tip_cen))
                <= float(keep_out) + 6.0
                for e in combatants
            )
        loners = isolated_enemy_workers(enemies, combatants=combatants)
        if (
            loners
            and not enemy_has_ranged_combatants(combatants)
            and not hard_near_tip
        ):
            focus = min(
                loners,
                key=lambda w: float(
                    getattr(w, "position", tip_cen).distance_to(tip_cen)
                ),
            )
            for unit in tip_free:
                if unit_can_hit_enemy(unit, focus):
                    do(unit.attack(focus))
                elif isinstance(tip_anchor, Point2):
                    _issue_move_if_far(do, unit, tip_anchor)
            return

        # 2) Army left their main → tip shadows (toward rest park / home),
        #    then keep-out so we do not shadow into Adept range (L9).
        if field:
            shadow = shadow_point_for_army(
                field,
                home=home,
                toward=tip_anchor,
                dist=max(keep_out, _EXPO_WATCH_SHADOW_DIST),
            )
            if shadow is not None and isinstance(tip_anchor, Point2):
                shadow = pull_point_out_of_range(
                    shadow,
                    combatants,
                    toward=tip_anchor,
                    keep_out=keep_out,
                )
            if (
                shadow is not None
                and isinstance(enemy_start, Point2)
                and isinstance(tip_anchor, Point2)
            ):
                shadow = pull_tip_off_enemy_main(
                    shadow, enemy_start, toward=tip_anchor
                )
            if shadow is not None:
                for unit in tip_free:
                    _issue_move_if_far(do, unit, shadow)
                return

        # 3) Idle watch — on the leave path (see move-out); dual flanks when
        #    rest_forward. Main clearance pulls **homeward**, never toward the
        #    deep rest park (that hid the army leave — L14).
        watch = target if isinstance(target, Point2) else park
        if watch is None:
            return
        homeward = home if isinstance(home, Point2) else tip_anchor
        flank_posts: Optional[list] = None
        if (
            rest_forward
            and isinstance(home, Point2)
            and isinstance(enemy_start, Point2)
            and len(tip_free) >= 2
        ):
            from src.teacher.runby_geometry import runby_tip_watch_flanks

            left, right = runby_tip_watch_flanks(
                home,
                enemy_start,
                natural=target if isinstance(target, Point2) else None,
                rest_stage=park if isinstance(park, Point2) else None,
            )
            flank_posts = [left, right]
        if flank_posts is not None:
            # Nearest-tip assignment so both sides of the leave path are covered.
            remaining = list(tip_free)
            for post in flank_posts:
                if not remaining:
                    break
                safe_post = post
                if isinstance(homeward, Point2):
                    safe_post = pull_point_out_of_range(
                        post,
                        combatants,
                        toward=homeward,
                        keep_out=keep_out,
                    )
                    if isinstance(enemy_start, Point2):
                        safe_post = pull_tip_off_enemy_main(
                            safe_post, enemy_start, toward=homeward
                        )
                unit = min(
                    remaining,
                    key=lambda u: float(
                        getattr(u, "position", safe_post).distance_to(safe_post)
                    ),
                )
                remaining.remove(unit)
                _issue_move_if_far(do, unit, safe_post)
            for unit in remaining:
                _issue_move_if_far(do, unit, flank_posts[0])
            return
        safe_watch = watch
        if isinstance(homeward, Point2):
            safe_watch = pull_point_out_of_range(
                watch,
                combatants,
                toward=homeward,
                keep_out=keep_out,
            )
            if isinstance(enemy_start, Point2):
                safe_watch = pull_tip_off_enemy_main(
                    safe_watch, enemy_start, toward=homeward
                )
        for unit in tip_free:
            _issue_move_if_far(do, unit, safe_watch)

    def _rally_army_home(
        self,
        bot: Any,
        army: Sequence[Any],
        *,
        home: Optional[Point2],
        do: Any,
    ) -> None:
        """
        Pull the army to a home rally (main ramp when idle) with no ATTACK.

        Used before the timing attack leaves and after a ling wipe while
        waiting for a rebound — leftover Lings must not trickle across the
        map or idle on the mineral line. Callers must check
        ``bases_under_attack`` first.
        """
        self._retreating_tags.clear()
        self._reset_commit_latches()
        # Explicit withdrawal (no ATTACK standing) also ends an all-in. The
        # teacher executor keeps ATTACK latched while ``all_in_active``, so
        # this only happens when a caller really wants the army home.
        self._end_all_in()
        self._focus_tag = None
        self._harass_tag = None
        # Preserve collapse memory for the tech switch; latch a hold so the
        # next ATTACK waits for a real wave instead of releasing tip Lings.
        if self._attack_peak_ready >= _MIN_WAVE_COLLAPSE_PEAK:
            self._holding_for_wave = True
        rally = home
        if rally is None:
            rally = own_main_ramp_park_point(bot) or _home_point(bot)
        if do is None or rally is None:
            return
        for unit in army:
            do(unit.move(rally))

    def _reset_commit_latches(self) -> None:
        self._anchor_disengaging = False
        self._anchor_advantage_streak = 0
        self._fragile_disengaging = False
        self._fragile_advantage_streak = 0
        self._disengaging = False
        self._advantage_streak = 0
        self._fight_committed = False
        self._commit_peel_streak = 0

    def _latch_role_commit(
        self,
        *,
        disengaging_attr: str,
        streak_attr: str,
        raw_advantage: bool,
    ) -> bool:
        """Hysteresis: require sustained advantage before leaving disengage."""
        if not raw_advantage:
            setattr(self, disengaging_attr, True)
            setattr(self, streak_attr, 0)
            return False
        if getattr(self, disengaging_attr):
            streak = int(getattr(self, streak_attr)) + 1
            setattr(self, streak_attr, streak)
            if streak >= _ADVANTAGE_COMMIT_FRAMES:
                setattr(self, disengaging_attr, False)
                setattr(self, streak_attr, 0)
                return True
            return False
        setattr(self, streak_attr, 0)
        return True

    def _commit_by_role(
        self,
        bot: Any,
        anchors: Sequence[Any],
        fragile: Sequence[Any],
        local_enemies: Sequence[Any],
    ) -> Tuple[bool, bool]:
        """
        Returns ``(commit_anchors, commit_fragile)``.

        Mixed army: Roaches may engage while Zerglings peel from Hellions.
        """
        if not local_enemies:
            self._reset_commit_latches()
            return True, True

        # Margin from the units that might actually stand in the choke.
        sample = list(anchors) + list(fragile)
        margin = required_advantage_margin(bot, sample, local_enemies)

        if anchors:
            raw_a = has_local_advantage(
                anchors, local_enemies, margin=margin
            ) or has_crushing_melee_surround(anchors, local_enemies)
            commit_a = self._latch_role_commit(
                disengaging_attr="_anchor_disengaging",
                streak_attr="_anchor_advantage_streak",
                raw_advantage=raw_a,
            )
        else:
            self._anchor_disengaging = False
            self._anchor_advantage_streak = 0
            commit_a = False

        if fragile:
            if anchors:
                raw_f = fragile_units_should_join(
                    fragile, anchors, local_enemies, margin=margin
                ) or has_crushing_melee_surround(
                    list(anchors) + list(fragile), local_enemies
                )
            else:
                raw_f = has_local_advantage(
                    fragile, local_enemies, margin=margin
                ) or has_crushing_melee_surround(fragile, local_enemies)
            commit_f = self._latch_role_commit(
                disengaging_attr="_fragile_disengaging",
                streak_attr="_fragile_advantage_streak",
                raw_advantage=raw_f,
            )
        else:
            self._fragile_disengaging = False
            self._fragile_advantage_streak = 0
            commit_f = False

        # Mirror legacy flags for all-ling / all-roach tests.
        if fragile and not anchors:
            self._disengaging = self._fragile_disengaging
            self._advantage_streak = self._fragile_advantage_streak
        elif anchors and not fragile:
            self._disengaging = self._anchor_disengaging
            self._advantage_streak = self._anchor_advantage_streak
        else:
            self._disengaging = self._anchor_disengaging and self._fragile_disengaging
            self._advantage_streak = min(
                self._anchor_advantage_streak, self._fragile_advantage_streak
            )
        return commit_a, commit_f

    def _handle_retreat(
        self,
        bot: Any,
        unit: Any,
        do: Any,
        *,
        army: Optional[Sequence[Any]] = None,
        home: Optional[Point2] = None,
        toward: Optional[Point2] = None,
    ) -> bool:
        """
        Soft retreat / rejoin hysteresis.

        Returns True if this unit was ordered to fall back (caller should skip
        attack orders).

        With ``TUNNELINGCLAWS``, Roaches burrow and fall ``_BURROW_FALLBACK_DIST``
        behind own lines (stay burrowed until healed) instead of walking home.
        The burrow → fall back → heal → unburrow → fight loop repeats every
        time HP drops below ``RETREAT_HP_FRAC`` until the unit dies.
        """
        tag = getattr(unit, "tag", None)
        if tag is None:
            return False
        tag = int(tag)
        frac = unit_health_frac(unit)
        if frac is None:
            return False

        use_burrow = is_roach_unit(unit) and bot_has_upgrade(
            bot, UpgradeId.TUNNELINGCLAWS
        )
        pack = list(army) if army is not None else [unit]
        home_pt = home if isinstance(home, Point2) else _home_point(bot)
        toward_pt = toward if isinstance(toward, Point2) else None

        def _burrow_fallback_move() -> None:
            if not is_burrowed_roach(unit):
                do(unit(_BURROW_DOWN_ROACH))
            dest = select_burrow_fallback_point(
                unit.position,
                pack,
                home=home_pt,
                toward=toward_pt,
            )
            do(unit.move(dest))

        if tag in self._retreating_tags:
            if frac > REJOIN_HP_FRAC:
                # Healed — surface and rejoin. Next low-HP hit re-latches.
                if use_burrow and is_burrowed_roach(unit):
                    do(unit(_BURROW_UP_ROACH))
                self._retreating_tags.discard(tag)
                return False
            if use_burrow:
                # Still healing: keep stepping back behind the lines.
                _burrow_fallback_move()
                return True
            retreat_to = select_creep_retreat_point(bot, unit.position)
            if retreat_to is not None:
                do(unit.move(retreat_to))
            return True

        if frac < RETREAT_HP_FRAC:
            # Fresh dip below the floor — latch again (repeat until death).
            self._retreating_tags.add(tag)
            if use_burrow:
                _burrow_fallback_move()
                return True
            retreat_to = select_creep_retreat_point(bot, unit.position)
            if retreat_to is not None:
                do(unit.move(retreat_to))
            return True

        return False

    @staticmethod
    def _iter_own_units(bot: Any) -> Iterable[Any]:
        units = getattr(bot, "units", None)
        if units is None:
            return []
        if hasattr(units, "__iter__"):
            return list(units)
        return []

    @staticmethod
    def _iter_enemies(bot: Any) -> List[Any]:
        """Visible enemy units + structures, deduped by tag."""
        seen = set()
        out: List[Any] = []
        for attr in ("enemy_units", "enemy_structures"):
            group = getattr(bot, attr, None)
            if group is None:
                continue
            try:
                items = list(group)
            except TypeError:
                continue
            for u in items:
                tag = getattr(u, "tag", None)
                if tag is not None and tag in seen:
                    continue
                if tag is not None:
                    seen.add(tag)
                # Skip dead / empty husks when HP is exposed.
                health = getattr(u, "health", None)
                if health is not None and float(health) <= 0:
                    continue
                out.append(u)
        return out
