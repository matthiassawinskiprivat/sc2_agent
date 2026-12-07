"""Matchup-aware army unit picker — spend larva/gas on the best counter."""

from __future__ import annotations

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
}

# Soft bias when nothing is visible (or FoW) so race transitions still work.
# Baneling ≥ Ling so a nest + gas bank morphs under FoW (iter8: 146g unused).
_DEFAULT_BIAS: Dict[str, float] = {
    "ZERGLING": 0.5,
    "BANELING": 0.6,
    "ROACH": 0.3,
}

# Tech buildings required before a compose option is eligible.
_TECH_READY: Dict[str, str] = {
    "ZERGLING": "SPAWNINGPOOL",
    "BANELING": "BANELINGNEST",
    "ROACH": "ROACHWARREN",
}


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
        return True
    if name == "ROACH":
        if world.minerals < 75 or world.vespene < 25:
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
        by_larva = max(1, int(world.larva))
        by_res = max(1, min(world.minerals // 75, world.vespene // 25))
        by_sup = max(1, world.supply_left // 2) if world.supply_left else 1
        return max(1, min(by_larva, by_res, by_sup))
    return max(1, int(world.larva) or 1)
