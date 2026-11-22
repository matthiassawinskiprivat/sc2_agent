"""Opponent scout blackboard + coarse wall heuristic (Terran only in v1)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Set


@dataclass
class ScoutBlackboard:
    """Facts about the opponent — separate from own WorldState."""

    enemy_race: Optional[str] = None  # "Terran" | "Zerg" | "Protoss" | None
    enemy_walled: bool = False
    enemy_expanded: bool = False
    visible_structure_types: Set[str] = field(default_factory=set)
    # Debug / tests: force wall flag regardless of heuristic.
    force_enemy_walled: Optional[bool] = None

    @property
    def effective_enemy_walled(self) -> bool:
        if self.force_enemy_walled is not None:
            return bool(self.force_enemy_walled)
        return self.enemy_walled


def update_scout_from_bot(scout: ScoutBlackboard, bot: Any) -> ScoutBlackboard:
    """Refresh scout facts from visible enemy units/structures."""
    from sc2.data import Race
    from sc2.ids.unit_typeid import UnitTypeId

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

    # Wall heuristic: only vs Terran; require clear ramp-blocking signals.
    if scout.enemy_race == "Terran" or scout.enemy_race is None:
        scout.enemy_walled = _terrane_wall_heuristic(bot, visible)
    else:
        scout.enemy_walled = False

    # Expansion: second townhall type visible.
    townhalls = {
        "COMMANDCENTER",
        "ORBITALCOMMAND",
        "PLANETARYFORTRESS",
        "NEXUS",
        "HATCHERY",
        "LAIR",
        "HIVE",
    }
    enemy_th = sum(1 for n in visible if n in townhalls)
    scout.enemy_expanded = enemy_th >= 2
    return scout


def _terrane_wall_heuristic(bot: Any, visible: Set[str]) -> bool:
    """
    Conservative wall guess: SupplyDepot + Barracks (or Depot + bunker) visible
    near the enemy main ramp / start. If geometry is missing, require both
    building types in vision without claiming a wall (returns False unless
    depot+rax and we can measure proximity to enemy start).
    """
    from sc2.ids.unit_typeid import UnitTypeId
    from sc2.position import Point2

    wall_pieces = {
        UnitTypeId.SUPPLYDEPOT,
        UnitTypeId.SUPPLYDEPOTLOWERED,
        UnitTypeId.BARRACKS,
        UnitTypeId.BARRACKSREACTOR,
        UnitTypeId.BARRACKSTECHLAB,
        UnitTypeId.BUNKER,
    }
    if "SUPPLYDEPOT" not in visible and "SUPPLYDEPOTLOWERED" not in visible:
        return False
    if "BARRACKS" not in visible and "BUNKER" not in visible:
        return False

    enemy_locs = getattr(bot, "enemy_start_locations", None) or []
    if not enemy_locs:
        # Seen wall pieces but no anchor — do not flip strategy on weak evidence.
        return False
    enemy_start = enemy_locs[0]
    if not isinstance(enemy_start, Point2):
        enemy_start = Point2((float(enemy_start[0]), float(enemy_start[1])))

    enemy_structures = getattr(bot, "enemy_structures", None)
    if enemy_structures is None:
        return False

    near = 0
    for s in list(enemy_structures):
        tid = getattr(s, "type_id", None)
        if tid not in wall_pieces:
            continue
        pos = getattr(s, "position", None)
        if pos is None:
            continue
        if pos.distance_to(enemy_start) <= 25.0:
            near += 1
    # Need at least two wall-related buildings near the main.
    return near >= 2
