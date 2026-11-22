"""Goal types and gap computation (soll − ist)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Dict, List, Mapping, Optional

from src.teacher.world_state import WorldState


class GoalType(Enum):
    HAVE = auto()  # unit/structure count (rebuild when below)
    SUPPLY_BUFFER = auto()  # keep supply_left >= min_left
    INJECT = auto()  # queen inject when energy available
    ATTACK_MAIN = auto()  # standing attack toward enemy start
    DEFEND_NATURAL = auto()  # standing defend near own start
    MINE_ALL = auto()  # standing mine directive
    MINE_GAS = auto()  # standing gas worker quota


@dataclass(frozen=True)
class Goal:
    id: str
    type: GoalType
    unit: Optional[str] = None
    count: int = 1
    after: Mapping[str, Any] = field(default_factory=dict)
    when: Mapping[str, Any] = field(default_factory=dict)
    min_left: int = 2
    worker_count: Optional[int] = None
    # Priority band: lower runs first in the pipeline (0 = supply, 10 = tech, …).
    priority: int = 50


@dataclass(frozen=True)
class Gap:
    """One unsatisfied goal slice the kernel may act on."""

    goal_id: str
    kind: str  # BUILD | TRAIN | INJECT | ATTACK | DEFEND | MINE | MINE_GAS | SUPPLY
    unit: Optional[str] = None
    deficit: int = 1
    priority: int = 50
    reason: str = ""


# Structures vs trainables for Zerg v1 (extend as needed).
_STRUCTURES = {
    "HATCHERY",
    "LAIR",
    "HIVE",
    "SPAWNINGPOOL",
    "ROACHWARREN",
    "EXTRACTOR",
    "EVOLUTIONCHAMBER",
    "HYDRALISKDEN",
    "SPIRE",
    "ULTRALISKCAVERN",
    "BANELINGNEST",
    "INFESTATIONPIT",
    "NYDUSNETWORK",
    "SPINECRAWLER",
    "SPORECRAWLER",
}

# TRAIN from larva / hatch (not BUILD).
_TRAIN_FROM_LARVA = {
    "DRONE",
    "ZERGLING",
    "OVERLORD",
    "ROACH",
    "HYDRALISK",
    "MUTALISK",
    "CORRUPTOR",
    "ULTRALISK",
    "INFESTOR",
    "SWARMHOST",
    "VIPER",
    "OVERSEER",
}

_TRAIN_FROM_HATCH = {"QUEEN"}


def _parse_goal(raw: Mapping[str, Any]) -> Goal:
    type_name = str(raw.get("type", "have")).lower()
    type_map = {
        "have": GoalType.HAVE,
        "supply_buffer": GoalType.SUPPLY_BUFFER,
        "supply": GoalType.SUPPLY_BUFFER,
        "inject": GoalType.INJECT,
        "attack_main": GoalType.ATTACK_MAIN,
        "attack": GoalType.ATTACK_MAIN,
        "defend_natural": GoalType.DEFEND_NATURAL,
        "defend": GoalType.DEFEND_NATURAL,
        "mine_all": GoalType.MINE_ALL,
        "mine": GoalType.MINE_ALL,
        "mine_gas": GoalType.MINE_GAS,
    }
    if type_name not in type_map:
        raise ValueError(f"Unknown goal type: {type_name!r}")
    gtype = type_map[type_name]
    unit = raw.get("unit")
    unit_s = str(unit).upper() if unit is not None else None
    default_prio = {
        GoalType.SUPPLY_BUFFER: 0,
        GoalType.INJECT: 10,
        GoalType.HAVE: 20,
        GoalType.MINE_GAS: 40,
        GoalType.MINE_ALL: 80,
        GoalType.ATTACK_MAIN: 70,
        GoalType.DEFEND_NATURAL: 60,
    }[gtype]
    # Drones after tech by default so pool/queen are not starved.
    if gtype == GoalType.HAVE and unit_s == "DRONE":
        default_prio = 35
    if gtype == GoalType.HAVE and unit_s in _STRUCTURES:
        default_prio = 15
    if gtype == GoalType.HAVE and unit_s in ("ZERGLING", "ROACH", "HYDRALISK"):
        default_prio = 30
    if gtype == GoalType.HAVE and unit_s == "OVERLORD":
        default_prio = 5
    if gtype == GoalType.HAVE and unit_s == "QUEEN":
        default_prio = 18
    return Goal(
        id=str(raw.get("id") or unit_s or type_name),
        type=gtype,
        unit=unit_s,
        count=int(raw.get("count", 1)),
        after=dict(raw.get("after") or {}),
        when=dict(raw.get("when") or {}),
        min_left=int(raw.get("min_left", 2)),
        worker_count=raw.get("worker_count"),
        priority=int(raw.get("priority", default_prio)),
    )


def parse_goals(raw_list: List[Mapping[str, Any]]) -> List[Goal]:
    return [_parse_goal(g) for g in raw_list]


def gaps_from_strategy(world: WorldState, goals: List[Goal]) -> List[Gap]:
    """Compute all open gaps; caller sorts / picks by priority."""
    gaps: List[Gap] = []
    for goal in goals:
        if goal.after and not world.meets(goal.after):
            continue
        if goal.when and not world.meets(goal.when):
            continue
        gap = _gap_for_goal(world, goal)
        if gap is not None:
            gaps.append(gap)
    gaps.sort(key=lambda g: (g.priority, g.goal_id))
    return gaps


def _gap_for_goal(world: WorldState, goal: Goal) -> Optional[Gap]:
    if goal.type == GoalType.HAVE:
        assert goal.unit is not None
        have = world.total(goal.unit)
        if have >= goal.count:
            return None
        deficit = goal.count - have
        if goal.unit in _STRUCTURES:
            kind = "BUILD"
        elif goal.unit in _TRAIN_FROM_LARVA or goal.unit in _TRAIN_FROM_HATCH:
            kind = "TRAIN"
        else:
            # Default: treat unknown as train (army) unless name looks like building.
            kind = "BUILD" if "WARREN" in goal.unit or goal.unit.endswith("DEN") else "TRAIN"
        return Gap(
            goal_id=goal.id,
            kind=kind,
            unit=goal.unit,
            deficit=deficit,
            priority=goal.priority,
            reason=f"Have({goal.unit}) {have}/{goal.count}",
        )

    if goal.type == GoalType.SUPPLY_BUFFER:
        if world.supply_left >= goal.min_left:
            return None
        # Also skip if an overlord is already pending.
        if world.pending("OVERLORD") > 0:
            return None
        return Gap(
            goal_id=goal.id,
            kind="SUPPLY",
            unit="OVERLORD",
            deficit=1,
            priority=goal.priority,
            reason=f"supply_left={world.supply_left} < {goal.min_left}",
        )

    if goal.type == GoalType.INJECT:
        from src.agent.commands import INJECT_ENERGY_COST

        if world.ready("QUEEN") < 1:
            return None
        if world.queen_max_energy < INJECT_ENERGY_COST:
            return None
        return Gap(
            goal_id=goal.id,
            kind="INJECT",
            unit=None,
            deficit=1,
            priority=goal.priority,
            reason=f"queen_energy={world.queen_max_energy:.0f}",
        )

    if goal.type == GoalType.ATTACK_MAIN:
        return Gap(
            goal_id=goal.id,
            kind="ATTACK",
            unit=None,
            deficit=0,
            priority=goal.priority,
            reason="attack_main standing",
        )

    if goal.type == GoalType.DEFEND_NATURAL:
        return Gap(
            goal_id=goal.id,
            kind="DEFEND",
            unit=None,
            deficit=0,
            priority=goal.priority,
            reason="defend standing",
        )

    if goal.type == GoalType.MINE_ALL:
        return Gap(
            goal_id=goal.id,
            kind="MINE",
            unit=None,
            deficit=0,
            priority=goal.priority,
            reason="mine_all standing",
        )

    if goal.type == GoalType.MINE_GAS:
        return Gap(
            goal_id=goal.id,
            kind="MINE_GAS",
            unit=None,
            deficit=0,
            priority=goal.priority,
            reason=f"mine_gas workers={goal.worker_count}",
        )

    return None
