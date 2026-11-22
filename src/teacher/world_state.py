"""Own-economy / army snapshot for the teacher kernel (Drools-style \"facts\")."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional, Tuple


@dataclass
class WorldState:
    """Counts and positions derived from a BotAI (or a test double)."""

    minerals: int = 0
    vespene: int = 0
    supply_used: int = 0
    supply_cap: int = 0
    supply_left: int = 0
    larva: int = 0
    # Ready (completed) units/structures by UnitTypeId name, e.g. "DRONE".
    unit_counts: Dict[str, int] = field(default_factory=dict)
    structure_counts: Dict[str, int] = field(default_factory=dict)
    # Incomplete / morphing / in-egg (counts toward Have for production in flight).
    pending_counts: Dict[str, int] = field(default_factory=dict)
    townhall_count: int = 0
    queen_max_energy: float = 0.0
    own_start: Optional[Tuple[float, float]] = None
    enemy_start: Optional[Tuple[float, float]] = None
    game_loop: int = 0

    def ready(self, unit_name: str) -> int:
        name = unit_name.upper()
        return int(self.unit_counts.get(name, 0)) + int(self.structure_counts.get(name, 0))

    def pending(self, unit_name: str) -> int:
        return int(self.pending_counts.get(unit_name.upper(), 0))

    def total(self, unit_name: str) -> int:
        """Ready + pending — used so we do not double-queue the same building."""
        return self.ready(unit_name) + self.pending(unit_name)

    def meets(self, requirements: Mapping[str, Any]) -> bool:
        """
        ``requirements`` forms used in strategy YAML:

        - ``{ "DRONE": 16 }`` — ready count >= n
        - ``{ "ready": { "SPAWNINGPOOL": 1 } }`` — same, nested
        - ``{ "total": { "ZERGLING": 12 } }`` — ready + pending
        """
        if not requirements:
            return True
        if "ready" in requirements or "total" in requirements:
            ready_req = requirements.get("ready") or {}
            total_req = requirements.get("total") or {}
            for name, n in ready_req.items():
                if self.ready(str(name)) < int(n):
                    return False
            for name, n in total_req.items():
                if self.total(str(name)) < int(n):
                    return False
            return True
        for name, n in requirements.items():
            if self.ready(str(name)) < int(n):
                return False
        return True


def world_state_from_bot(bot: Any) -> WorldState:
    """Build a WorldState from a python-sc2 BotAI (or compatible mock)."""
    from sc2.ids.unit_typeid import UnitTypeId

    unit_counts: Dict[str, int] = {}
    structure_counts: Dict[str, int] = {}
    pending_counts: Dict[str, int] = {}

    units = getattr(bot, "units", None)
    if units is not None:
        for u in list(units):
            tid = getattr(u, "type_id", None)
            if tid is None:
                continue
            name = tid.name if hasattr(tid, "name") else str(tid)
            if bool(getattr(u, "is_structure", False)):
                continue  # counted via bot.structures below
            unit_counts[name] = unit_counts.get(name, 0) + 1
            if tid == UnitTypeId.EGG:
                pending_counts["_EGG"] = pending_counts.get("_EGG", 0) + 1

    structures = getattr(bot, "structures", None)
    if structures is not None:
        for s in list(structures):
            tid = getattr(s, "type_id", None)
            if tid is None:
                continue
            name = tid.name if hasattr(tid, "name") else str(tid)
            if bool(getattr(s, "is_ready", True)):
                structure_counts[name] = structure_counts.get(name, 0) + 1
            else:
                pending_counts[name] = pending_counts.get(name, 0) + 1

    larva_attr = getattr(bot, "larva", None)
    if larva_attr is not None and hasattr(larva_attr, "__iter__"):
        larva = len(list(larva_attr))
    else:
        larva = int(unit_counts.get("LARVA", 0))

    townhalls = getattr(bot, "townhalls", None)
    if townhalls is not None:
        townhall_count = len(list(townhalls))
    else:
        townhall_count = (
            structure_counts.get("HATCHERY", 0)
            + structure_counts.get("LAIR", 0)
            + structure_counts.get("HIVE", 0)
        )

    queen_max_energy = 0.0
    if units is not None:
        for u in list(units):
            if getattr(u, "type_id", None) == UnitTypeId.QUEEN:
                queen_max_energy = max(
                    queen_max_energy, float(getattr(u, "energy", 0.0) or 0.0)
                )

    own_start = None
    start = getattr(bot, "start_location", None)
    if start is not None:
        own_start = (float(start.x), float(start.y))

    enemy_start = None
    enemy_locs = getattr(bot, "enemy_start_locations", None) or []
    if enemy_locs:
        loc = enemy_locs[0]
        enemy_start = (float(loc.x), float(loc.y))

    supply_left = int(getattr(bot, "supply_left", 0) or 0)
    supply_cap = int(getattr(bot, "supply_cap", 0) or 0)
    supply_used = int(getattr(bot, "supply_used", 0) or 0)
    if supply_cap and supply_left == 0 and supply_used:
        supply_left = max(0, supply_cap - supply_used)

    game_loop = 0
    state = getattr(bot, "state", None)
    if state is not None:
        game_loop = int(getattr(state, "game_loop", 0) or 0)

    return WorldState(
        minerals=int(getattr(bot, "minerals", 0) or 0),
        vespene=int(getattr(bot, "vespene", 0) or 0),
        supply_used=supply_used,
        supply_cap=supply_cap,
        supply_left=supply_left,
        larva=larva,
        unit_counts=unit_counts,
        structure_counts=structure_counts,
        pending_counts=pending_counts,
        townhall_count=townhall_count,
        queen_max_energy=queen_max_energy,
        own_start=own_start,
        enemy_start=enemy_start,
        game_loop=game_loop,
    )
