"""Dynamic Overlord count from larva, resource bank, and next train unit."""

from __future__ import annotations

from typing import Optional, Tuple

from src.teacher.world_state import WorldState

OVERLORD_SUPPLY = 8
OVERLORD_MINERALS = 100
MAX_OVERLORDS_PER_TICK = 4
# SC2 hard supply ceiling — further Overlords do not raise the cap.
MAX_SUPPLY_CAP = 200

# Supply consumed per larva order (matches ``executor._train_cost``).
_UNIT_SUPPLY_PER_LARVA = {
    "DRONE": 1,
    "ZERGLING": 2,  # one larva → two lings
    "ROACH": 2,
    "HYDRALISK": 2,
    "MUTALISK": 2,
    "CORRUPTOR": 2,
    "INFESTOR": 2,
    "SWARMHOST": 2,
    "VIPER": 3,
    "ULTRALISK": 6,
    "QUEEN": 2,
    "OVERLORD": 0,
}

# Minerals / vespene per larva order.
_UNIT_COST: dict[str, Tuple[int, int]] = {
    "DRONE": (50, 0),
    "ZERGLING": (50, 0),
    "ROACH": (75, 25),
    "HYDRALISK": (100, 50),
    "MUTALISK": (100, 100),
    "CORRUPTOR": (150, 100),
    "INFESTOR": (100, 150),
    "SWARMHOST": (100, 75),
    "VIPER": (100, 200),
    "ULTRALISK": (300, 200),
    "QUEEN": (150, 0),
}


def infer_next_army_unit(world: WorldState) -> str:
    """
    Best-guess next larva spend for supply pressure.

    Tech buildings beat generic drones — warren → Roach, pool → Ling.
    """
    if int(world.ready("ROACHWARREN") or 0) >= 1 or int(
        world.total("ROACHWARREN") or 0
    ) >= 1:
        return "ROACH"
    if int(world.ready("SPAWNINGPOOL") or 0) >= 1 or int(
        world.total("SPAWNINGPOOL") or 0
    ) >= 1:
        return "ZERGLING"
    return "DRONE"


def _affordable_orders(
    *,
    larva: int,
    minerals: int,
    vespene: int,
    unit: str,
) -> int:
    name = unit.upper()
    if larva < 1:
        return 0
    cost_m, cost_v = _UNIT_COST.get(name, (50, 0))
    by_larva = max(0, int(larva))
    by_min = by_larva if cost_m <= 0 else max(0, int(minerals) // int(cost_m))
    if cost_v <= 0:
        by_gas = by_larva
    else:
        by_gas = max(0, int(vespene) // int(cost_v))
    return max(0, min(by_larva, by_min, by_gas))


def overlord_cap_headroom(world: WorldState) -> int:
    """
    How many *new* Overlords can still raise ``supply_cap``.

    SC2 caps supply at ``MAX_SUPPLY_CAP`` (200). Pending cocoons count as
    already reserved headroom so we do not keep morphing OLs into a full cap.
    """
    cap = max(0, int(getattr(world, "supply_cap", 0) or 0))
    pending = max(0, int(world.pending("OVERLORD") or 0))
    room = int(MAX_SUPPLY_CAP) - cap - pending * int(OVERLORD_SUPPLY)
    if room <= 0:
        return 0
    return int(room) // int(OVERLORD_SUPPLY)


def overlords_to_build(
    world: WorldState,
    *,
    min_left: int = 2,
    next_unit: Optional[str] = None,
) -> int:
    """
    How many Overlords to train this tick.

    Pick the smallest ``o`` such that after spending ``o`` larva/minerals on
    Overlords, remaining affordable larva dumps of ``next_unit`` still fit in
    ``supply_left + (pending + o) * 8`` with a ``min_left`` safety buffer.

    Returns 0 when already safe, when the 200 supply cap is full (or pending
    will fill it), or when we cannot afford any Overlord.
    """
    headroom = overlord_cap_headroom(world)
    if headroom <= 0:
        return 0

    unit = str(next_unit or infer_next_army_unit(world)).upper()
    supply_per = int(_UNIT_SUPPLY_PER_LARVA.get(unit, 2))
    larva = max(0, int(world.larva or 0))
    minerals = max(0, int(world.minerals or 0))
    vespene = max(0, int(world.vespene or 0))
    supply_left = max(0, int(world.supply_left or 0))
    pending = max(0, int(world.pending("OVERLORD") or 0))
    buffer = max(0, int(min_left))

    max_o = min(
        MAX_OVERLORDS_PER_TICK,
        headroom,
        larva,
        minerals // OVERLORD_MINERALS if minerals >= OVERLORD_MINERALS else 0,
    )
    # Already covered with zero new OLs?
    for o in range(0, max_o + 1):
        rem_larva = larva - o
        rem_min = minerals - o * OVERLORD_MINERALS
        orders = _affordable_orders(
            larva=rem_larva,
            minerals=rem_min,
            vespene=vespene,
            unit=unit,
        )
        pressure = orders * supply_per
        effective = supply_left + (pending + o) * OVERLORD_SUPPLY
        if effective >= pressure + buffer:
            return o
    return max_o
