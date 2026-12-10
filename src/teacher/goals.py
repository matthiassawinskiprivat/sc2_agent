"""Goal types and gap computation (soll − ist)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Dict, List, Mapping, Optional, Tuple

from src.teacher.composition import compose_deficit, pick_compose_unit
from src.teacher.supply import overlords_to_build
from src.teacher.world_state import WorldState


class GoalType(Enum):
    HAVE = auto()  # unit/structure count (rebuild when below)
    SUPPLY_BUFFER = auto()  # keep supply_left >= min_left
    INJECT = auto()  # queen inject when energy available
    ATTACK_MAIN = auto()  # standing attack toward enemy start
    DEFEND_NATURAL = auto()  # standing defend near own start
    MINE_ALL = auto()  # standing mine directive
    MINE_GAS = auto()  # standing gas worker quota
    RESEARCH = auto()  # research an upgrade
    # Spend resources on the best matchup unit from ``units`` (no hard cap).
    COMPOSE = auto()
    # Keep expanding while any map expansion site is free (not ours / not enemy).
    EXPAND_MAP = auto()


@dataclass(frozen=True)
class Goal:
    id: str
    type: GoalType
    unit: Optional[str] = None
    count: int = 1
    # When set (e.g. ``HATCHERY`` / ``BASE``), target count is
    # ``max(count, world base/unit total)`` — used for one Queen per base.
    count_from: Optional[str] = None
    # When set, target is ``count * N`` (e.g. 16 drones per Hatchery).
    count_per: Optional[str] = None
    # Allowed army units for COMPOSE (matchup picker).
    units: Tuple[str, ...] = ()
    after: Mapping[str, Any] = field(default_factory=dict)
    when: Mapping[str, Any] = field(default_factory=dict)
    min_left: int = 2
    worker_count: Optional[int] = None
    upgrade: Optional[str] = None
    # Priority band: lower runs first in the pipeline (0 = supply, 10 = tech, …).
    priority: int = 50


@dataclass(frozen=True)
class Gap:
    """One unsatisfied goal slice the kernel may act on."""

    goal_id: str
    kind: str  # BUILD | TRAIN | INJECT | ATTACK | DEFEND | MINE | MINE_GAS | SUPPLY | RESEARCH
    unit: Optional[str] = None
    deficit: int = 1
    priority: int = 50
    reason: str = ""
    upgrade: Optional[str] = None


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

# E8: stock tech that must be rebuilt when destroyed (HAVE gaps reopen).
# Missing these beats RESEARCH / army macros — extractors / Hatch are not here.
CORE_TECH_REBUILD = frozenset(
    {
        "SPAWNINGPOOL",
        "ROACHWARREN",
        "BANELINGNEST",
        "LAIR",
        "HYDRALISKDEN",
        "EVOLUTIONCHAMBER",
    }
)

# Priority band for missing CORE_TECH_REBUILD (below inject/OL speed YAML).
_CORE_TECH_REBUILD_PRIORITY = 4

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
}

_TRAIN_FROM_HATCH = {"QUEEN"}

# Morph from another unit (Zergling → Baneling, Overlord → Overseer).
_MORPH_FROM_UNIT = {"BANELING", "OVERSEER"}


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
        "research": GoalType.RESEARCH,
        "compose": GoalType.COMPOSE,
        "spend_army": GoalType.COMPOSE,
        "army": GoalType.COMPOSE,
        "expand_map": GoalType.EXPAND_MAP,
        "expand_all": GoalType.EXPAND_MAP,
        "claim_bases": GoalType.EXPAND_MAP,
        "expand": GoalType.EXPAND_MAP,
    }
    if type_name not in type_map:
        raise ValueError(f"Unknown goal type: {type_name!r}")
    gtype = type_map[type_name]
    unit = raw.get("unit")
    unit_s = str(unit).upper() if unit is not None else None
    upgrade = raw.get("upgrade")
    upgrade_s = str(upgrade).upper() if upgrade is not None else None
    units_raw = raw.get("units") or ()
    units_t = tuple(str(u).upper() for u in units_raw)
    if gtype == GoalType.COMPOSE and not units_t and unit_s:
        units_t = (unit_s,)
    default_prio = {
        GoalType.SUPPLY_BUFFER: 0,
        GoalType.INJECT: 10,
        GoalType.HAVE: 20,
        GoalType.RESEARCH: 16,
        GoalType.COMPOSE: 29,
        GoalType.MINE_GAS: 40,
        GoalType.MINE_ALL: 80,
        GoalType.ATTACK_MAIN: 70,
        GoalType.DEFEND_NATURAL: 60,
        GoalType.EXPAND_MAP: 17,
    }[gtype]
    # Drones after tech by default so pool/queen are not starved.
    if gtype == GoalType.HAVE and unit_s == "DRONE":
        default_prio = 35
    if gtype == GoalType.HAVE and unit_s in _STRUCTURES:
        default_prio = 15
    if gtype == GoalType.HAVE and unit_s in (
        "ZERGLING",
        "ROACH",
        "HYDRALISK",
        "BANELING",
    ):
        default_prio = 30
    if gtype == GoalType.HAVE and unit_s == "OVERLORD":
        default_prio = 5
    if gtype == GoalType.HAVE and unit_s == "QUEEN":
        default_prio = 18
    count_from_raw = raw.get("count_from")
    count_from = (
        str(count_from_raw).upper() if count_from_raw is not None else None
    )
    count_per_raw = raw.get("count_per")
    count_per = (
        str(count_per_raw).upper() if count_per_raw is not None else None
    )
    return Goal(
        id=str(raw.get("id") or unit_s or upgrade_s or type_name),
        type=gtype,
        unit=unit_s,
        count=int(raw.get("count", 1)),
        count_from=count_from,
        count_per=count_per,
        units=units_t,
        after=dict(raw.get("after") or {}),
        when=dict(raw.get("when") or {}),
        min_left=int(raw.get("min_left", 2)),
        worker_count=raw.get("worker_count"),
        upgrade=upgrade_s,
        priority=int(raw.get("priority", default_prio)),
    )


def _base_count(world: WorldState) -> int:
    bases = int(world.townhall_count or 0)
    if bases > 0:
        return bases
    return max(
        1,
        world.total("HATCHERY") + world.ready("LAIR") + world.ready("HIVE"),
    )


def _goal_target_count(world: WorldState, goal: Goal) -> int:
    """Absolute Have target, honoring optional ``count_per`` / ``count_from``."""
    base = int(goal.count)
    per = (goal.count_per or "").upper()
    if per:
        if per in ("HATCHERY", "BASE", "TOWNHALL"):
            return max(base, base * _base_count(world))
        return max(base, base * max(1, world.total(per)))
    src = (goal.count_from or "").upper()
    if not src:
        return base
    if src in ("HATCHERY", "BASE", "TOWNHALL"):
        return max(base, _base_count(world))
    # Anti-air HAVE: scale Hydras to visible enemy air (ling_rush).
    if src in ("ENEMY_AIR", "AIR", "ENEMY_AIR_ARMY"):
        from src.teacher.composition import hydra_target_vs_air

        return max(
            base,
            int(
                hydra_target_vs_air(
                    world.enemy_army_counts or {},
                    enemy_air=bool(getattr(world, "enemy_air", False)),
                )
            ),
        )
    # L43 detection: scale Overseers to cloaked / burrowed (1 per 5).
    if src in ("ENEMY_CLOAKED", "CLOAKED", "ENEMY_CLOAK", "DETECTION"):
        from src.teacher.composition import overseer_target_vs_cloak

        return max(
            base,
            int(
                overseer_target_vs_cloak(
                    int(getattr(world, "enemy_cloaked_count", 0) or 0),
                    enemy_cloak=bool(getattr(world, "enemy_cloak", False)),
                )
            ),
        )
    return max(base, world.total(src))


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
        target = _goal_target_count(world, goal)
        if have >= target:
            return None
        deficit = target - have
        # SC2 supply ceiling: do not keep training Overlords once cap is 200
        # (pending cocoons count as reserved headroom).
        if goal.unit == "OVERLORD":
            from src.teacher.supply import overlord_cap_headroom

            headroom = int(overlord_cap_headroom(world))
            if headroom <= 0:
                return None
            deficit = min(int(deficit), headroom)
        if goal.unit in _STRUCTURES:
            kind = "BUILD"
        elif goal.unit in _MORPH_FROM_UNIT:
            kind = "MORPH"
        elif goal.unit in _TRAIN_FROM_LARVA or goal.unit in _TRAIN_FROM_HATCH:
            kind = "TRAIN"
        else:
            # Default: treat unknown as train (army) unless name looks like building.
            kind = "BUILD" if "WARREN" in goal.unit or goal.unit.endswith("DEN") else "TRAIN"
        priority = int(goal.priority)
        # E8: destroyed core tech must win over Glial / army / dual-gas.
        # Only boost when midgame evidence says the building should already
        # exist (Lair / army bodies) — or always for Spawning Pool (opening).
        # Never-built warren mid-saturate keeps YAML priority so phase lock
        # can prefer drones over a prio-4 warren that enforce_roach strips.
        if (
            goal.unit in CORE_TECH_REBUILD
            and kind == "BUILD"
            and int(world.ready(goal.unit) or 0) < 1
            and int(world.total(goal.unit) or 0) < 1
        ):
            midgame = (
                goal.unit == "SPAWNINGPOOL"
                or int(world.ready("LAIR") or 0) >= 1
                or int(world.ready("HIVE") or 0) >= 1
                or int(world.ready("ROACH") or 0) >= 1
                or int(world.ready("BANELING") or 0) >= 1
                or int(world.ready("HYDRALISK") or 0) >= 1
            )
            if midgame:
                priority = min(priority, _CORE_TECH_REBUILD_PRIORITY)
        return Gap(
            goal_id=goal.id,
            kind=kind,
            unit=goal.unit,
            deficit=deficit,
            priority=priority,
            reason=f"Have({goal.unit}) {have}/{target}",
        )

    if goal.type == GoalType.SUPPLY_BUFFER:
        # Larva + bank + next unit supply → how many OLs this tick (not a
        # fixed min_left check + single pending OL). See supply.py.
        needed = overlords_to_build(world, min_left=int(goal.min_left))
        if needed <= 0:
            return None
        return Gap(
            goal_id=goal.id,
            kind="SUPPLY",
            unit="OVERLORD",
            deficit=int(needed),
            priority=goal.priority,
            reason=(
                f"need {needed} overlords "
                f"(supply_left={world.supply_left}, larva={world.larva}, "
                f"bank={world.minerals}/{world.vespene}, "
                f"pending_ol={world.pending('OVERLORD')})"
            ),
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

    if goal.type == GoalType.COMPOSE:
        options = goal.units or ((goal.unit,) if goal.unit else ())
        if not options:
            return None
        chosen = pick_compose_unit(world, options)
        if chosen is None:
            return None
        deficit = compose_deficit(world, chosen)
        if deficit <= 0:
            return None
        if chosen in _MORPH_FROM_UNIT:
            kind = "MORPH"
        else:
            kind = "TRAIN"
        priority = int(goal.priority)
        # E5/E7: stranded mineral bank + spendable larva → army beats OL-speed
        # RESEARCH / Queens (ling_rush has no economy pipeline). Require 2-base
        # + ≥800 minerals so early natural expand (400 minerals / 1-base) is
        # not stolen by compose.
        th = int(world.townhall_count or 0)
        if th <= 0:
            th = int(world.total("HATCHERY") or 0) + int(
                world.ready("LAIR") or 0
            ) + int(world.ready("HIVE") or 0)
        if (
            th >= 2
            and int(world.larva or 0) > 0
            and int(world.supply_left or 0) >= 2
            and int(world.minerals or 0) >= 800
        ):
            # L44: do not let mineral-dump ling compose beat Hydra AA HAVE.
            steal_aa = (
                bool(getattr(world, "enemy_air", False))
                and int(world.ready("HYDRALISKDEN") or 0) >= 1
                and str(chosen).upper() != "HYDRALISK"
            )
            if not steal_aa:
                priority = min(priority, 5)
        return Gap(
            goal_id=goal.id,
            kind=kind,
            unit=chosen,
            deficit=deficit,
            priority=priority,
            reason=(
                f"compose→{chosen} vs={dict(world.enemy_army_counts or {})}"
                f"{' bank_spend' if priority != int(goal.priority) else ''}"
            ),
        )

    if goal.type == GoalType.RESEARCH:
        assert goal.upgrade is not None
        if world.upgrade_started(goal.upgrade):
            return None
        return Gap(
            goal_id=goal.id,
            kind="RESEARCH",
            unit=None,
            deficit=1,
            priority=goal.priority,
            reason=f"research {goal.upgrade}",
            upgrade=goal.upgrade,
        )

    if goal.type == GoalType.EXPAND_MAP:
        free = int(world.free_expansion_slots)
        if free <= 0:
            return None
        # One hatch at a time — executor / pending already gate double-queues.
        # E5: on 2+ bases, while larva can spend, demote bank expand so
        # compose / queens win. Never demote the first natural (1-base) —
        # queens / compose must not steal the expand-before-warren phase lock.
        priority = int(goal.priority)
        larva = int(world.larva or 0)
        minerals = int(world.minerals or 0)
        th = int(world.townhall_count or 0)
        if th >= 2 and larva > 0 and minerals >= 50:
            # Worse than army compose (14) / drone rebuild (13) / queens (13).
            priority = max(priority, 40)
        return Gap(
            goal_id=goal.id,
            kind="EXPAND",
            unit="HATCHERY",
            deficit=free,
            priority=priority,
            reason=(
                f"expand_map free={free} "
                f"slots={world.expansion_slots} "
                f"enemy={world.enemy_expansion_slots} "
                f"own={world.townhall_count}"
                f"{' larva_spend' if priority != int(goal.priority) else ''}"
            ),
        )

    return None
