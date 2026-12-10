"""Matchup-aware army unit picker — spend larva/gas on the best counter."""

from __future__ import annotations

import math
from typing import Dict, Mapping, Optional, Sequence

from src.teacher.world_state import WorldState

# How strongly each own unit wants to be built given visible enemy types.
# Positive = good answer; negative = poor answer (prefer something else).
_COUNTER_WEIGHTS: Dict[str, Dict[str, float]] = {
    "BANELING": {
        "MARINE": 4.0,
        "GHOST": 3.0,
        "HELLION": 2.0,
        "HELLIONTANK": 1.5,
        "REAPER": 2.0,
        "WIDOWMINE": 1.0,
        "WIDOWMINEBURROWED": 1.0,
        "MARAUDER": -1.0,
        "SIEGETANK": -2.0,
        "SIEGETANKSIEGED": -2.0,
        "STALKER": -1.5,
        "ROACH": -1.5,
    },
    "ZERGLING": {
        "MARAUDER": 3.0,
        "ZEALOT": 2.5,
        "ZERGLING": 1.5,
        "ADEPT": 1.0,
        "PROBE": 1.0,
        "SCV": 1.0,
        "DRONE": 1.0,
        "MARINE": 0.5,
        "STALKER": -1.5,
        "ROACH": -2.0,
        "HELLION": -2.5,
        "HELLIONTANK": -2.0,
        "BANELING": -2.0,
    },
    "ROACH": {
        "STALKER": 3.0,
        "ROACH": 2.0,
        "HELLION": 2.5,
        "HELLIONTANK": 2.0,
        "ZEALOT": 1.5,
        "ADEPT": 1.5,
        "MARAUDER": 1.5,
        "MARINE": 1.0,
        "ZERGLING": 0.5,
        "SIEGETANK": 1.0,
        "SIEGETANKSIEGED": 0.5,
    },
    "HYDRALISK": {
        "PHOENIX": 4.0,
        "ORACLE": 3.5,
        "VOIDRAY": 4.0,
        "TEMPEST": 3.5,
        "CARRIER": 5.0,
        "MOTHERSHIP": 4.0,
        "MUTALISK": 3.5,
        "CORRUPTOR": 3.0,
        "BROODLORD": 4.0,
        "BROODLORDMP": 4.0,
        "VIKINGFIGHTER": 3.0,
        "VIKINGASSAULT": 2.5,
        "LIBERATOR": 3.5,
        "LIBERATORAG": 3.0,
        "BANSHEE": 3.5,
        "BATTLECRUISER": 5.0,
        "RAVEN": 2.0,
        "MEDIVAC": 1.5,
        "WARPPRISM": 1.5,
        "WARPPRISMPHASING": 1.5,
        "INTERCEPTOR": 0.5,
        # Ground bio still OK for Hydras, but lings often cheaper.
        "MARINE": 1.0,
        "STALKER": 1.5,
    },
}

# Soft bias when nothing is visible (or FoW) so race transitions still work.
# Baneling ≥ Ling so a nest + gas bank morphs under FoW (iter8: 146g unused).
_DEFAULT_BIAS: Dict[str, float] = {
    "ZERGLING": 0.5,
    "BANELING": 0.6,
    "ROACH": 0.3,
    "HYDRALISK": 0.4,
}

# Tech buildings required before a compose option is eligible.
_TECH_READY: Dict[str, str] = {
    "ZERGLING": "SPAWNINGPOOL",
    "BANELING": "BANELINGNEST",
    "ROACH": "ROACHWARREN",
    "HYDRALISK": "HYDRALISKDEN",
}

# Hydras needed per visible air unit (HAVE target via count_from: ENEMY_AIR).
_AIR_HYDRA_WEIGHT: Dict[str, float] = {
    "PHOENIX": 2.0,
    "ORACLE": 2.0,
    "VOIDRAY": 3.0,
    "TEMPEST": 3.0,
    "CARRIER": 6.0,
    "MOTHERSHIP": 4.0,
    "INTERCEPTOR": 0.25,
    "MUTALISK": 1.5,
    "CORRUPTOR": 2.0,
    "BROODLORD": 3.0,
    "BROODLORDMP": 3.0,
    "VIKINGFIGHTER": 1.5,
    "VIKINGASSAULT": 1.5,
    "LIBERATOR": 2.5,
    "LIBERATORAG": 2.0,
    "BANSHEE": 2.0,
    "BATTLECRUISER": 6.0,
    "RAVEN": 1.0,
    "MEDIVAC": 0.75,
    "WARPPRISM": 0.75,
    "WARPPRISMPHASING": 0.75,
    "OVERLORDTRANSPORT": 0.5,
    "OVERSEER": 0.25,
}

_HYDRA_AIR_FLOOR = 8
_HYDRA_AIR_CEILING = 30


def matchup_score(unit: str, enemy_army: Mapping[str, int]) -> float:
    """Weighted sum of counter bonuses for ``unit`` vs visible enemy counts."""
    name = unit.upper()
    weights = _COUNTER_WEIGHTS.get(name, {})
    score = float(_DEFAULT_BIAS.get(name, 0.0))
    if not enemy_army:
        return score
    for enemy, count in enemy_army.items():
        n = int(count or 0)
        if n <= 0:
            continue
        score += float(weights.get(str(enemy).upper(), 0.0)) * n
    return score


def unit_producible(world: WorldState, unit: str) -> bool:
    """True when tech is ready and we can afford at least one (incl. morph)."""
    name = unit.upper()
    tech = _TECH_READY.get(name)
    if tech and world.ready(tech) < 1:
        return False
    if name == "BANELING":
        # Morph fuel: keep a thin ling screen (was 8 — delayed morphs forever
        # while the nest sat idle and gas banked below 25 after the spend).
        if world.ready("ZERGLING") < 4:
            return False
        if world.minerals < 25 or world.vespene < 25:
            return False
        # L40: before Centrifugal Hooks, morph only when an attack is incoming
        # so gas funds Lair → Hooks. After Hooks, morph freely.
        if not world.has_upgrade("CENTRIFICALHOOKS") and not bool(
            getattr(world, "under_threat", False)
        ):
            return False
        return True
    if name == "ROACH":
        if world.minerals < 75 or world.vespene < 25:
            return False
        if world.larva < 1 or world.supply_left < 2:
            return False
        return True
    if name == "HYDRALISK":
        if world.minerals < 100 or world.vespene < 50:
            return False
        if world.larva < 1 or world.supply_left < 2:
            return False
        return True
    if name == "ZERGLING":
        if world.minerals < 50:
            return False
        if world.larva < 1 or world.supply_left < 2:
            return False
        return True
    return world.larva >= 1 and world.supply_left >= 1


# L43: one Overseer per this many cloaked / burrowed enemies (ceil).
_OVERSEER_PER_CLOAKED = 5
_OVERSEER_CLOAK_FLOOR = 1
_OVERSEER_CLOAK_CEILING = 8


def overseer_target_vs_cloak(
    cloaked_count: int,
    *,
    enemy_cloak: bool = False,
) -> int:
    """
    Overseer count vs cloaked / burrowed enemies (L43).

    ``ceil(cloaked / 5)``, floor **1** once cloak is latched (Dark Shrine /
    Lurker Den with no units in vision still needs detection), ceiling **8**.
    """
    if not enemy_cloak and int(cloaked_count or 0) <= 0:
        return 0
    n = max(0, int(cloaked_count or 0))
    if n <= 0:
        return int(_OVERSEER_CLOAK_FLOOR)
    return int(
        max(
            _OVERSEER_CLOAK_FLOOR,
            min(
                _OVERSEER_CLOAK_CEILING,
                math.ceil(n / float(_OVERSEER_PER_CLOAKED)),
            ),
        )
    )


def hydra_target_vs_air(
    enemy_army: Mapping[str, int],
    *,
    enemy_air: bool = False,
) -> int:
    """
    Reasonable Hydralisk count vs visible air (ling_rush anti-air HAVE).

    Weighted by unit type (Phoenix flock needs many; one BC needs a clump).
    Floor **8** once air is latched (even under FoW / only Starport seen);
    ceiling **30** so larva still goes to Lings after the AA ball.
    """
    weighted = 0.0
    for name, count in (enemy_army or {}).items():
        n = int(count or 0)
        if n <= 0:
            continue
        w = float(_AIR_HYDRA_WEIGHT.get(str(name).upper(), 0.0))
        if w <= 0.0:
            continue
        weighted += w * n
    if weighted <= 0.0:
        return int(_HYDRA_AIR_FLOOR) if enemy_air else 0
    return int(
        max(
            _HYDRA_AIR_FLOOR,
            min(_HYDRA_AIR_CEILING, math.ceil(weighted)),
        )
    )


def pick_compose_unit(
    world: WorldState,
    units: Sequence[str],
) -> Optional[str]:
    """
    Pick the best unit from ``units`` for this tick.

    Prefers the highest matchup score among currently producible options.
    """
    best: Optional[str] = None
    best_score = float("-inf")
    enemy = world.enemy_army_counts or {}
    for raw in units:
        name = str(raw).upper()
        if not unit_producible(world, name):
            continue
        score = matchup_score(name, enemy)
        if score > best_score:
            best_score = score
            best = name
    return best


def compose_deficit(world: WorldState, unit: str) -> int:
    """How many of ``unit`` to queue this tick (spend available production)."""
    name = unit.upper()
    if name == "BANELING":
        # Morph as many as gas/minerals/lings allow (leave 4 lings).
        by_ling = max(0, world.ready("ZERGLING") - 4)
        by_gas = world.vespene // 25 if world.vespene else 0
        by_min = world.minerals // 25 if world.minerals else 0
        return max(1, min(by_ling, by_gas, by_min, 12))
    if name == "ZERGLING":
        # One larva → two lings; spend all larva we can afford.
        by_larva = max(1, int(world.larva))
        by_min = max(1, world.minerals // 50) if world.minerals else 1
        by_sup = max(1, world.supply_left // 2) if world.supply_left else 1
        return max(1, min(by_larva, by_min, by_sup) * 2)  # deficit in ling count
    if name == "ROACH":
        # Supply-blocked → 0 (do not fake a TRAIN that the executor drops).
        if int(world.supply_left or 0) < 2 or int(world.larva or 0) < 1:
            return 0
        if int(world.minerals or 0) < 75 or int(world.vespene or 0) < 25:
            return 0
        by_larva = int(world.larva)
        by_res = min(int(world.minerals) // 75, int(world.vespene) // 25)
        by_sup = int(world.supply_left) // 2
        return max(0, min(by_larva, by_res, by_sup))
    if name == "HYDRALISK":
        if int(world.supply_left or 0) < 2 or int(world.larva or 0) < 1:
            return 0
        if int(world.minerals or 0) < 100 or int(world.vespene or 0) < 50:
            return 0
        by_larva = int(world.larva)
        by_res = min(int(world.minerals) // 100, int(world.vespene) // 50)
        by_sup = int(world.supply_left) // 2
        return max(0, min(by_larva, by_res, by_sup))
    return max(1, int(world.larva) or 1)
