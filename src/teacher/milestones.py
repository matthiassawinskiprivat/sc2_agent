"""Milestone pipelines per strategy for the economy planner."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional


@dataclass(frozen=True)
class Milestone:
    """One step in a strategy pipeline."""

    id: str
    kind: str  # HAVE | RESEARCH | EXPAND | COMPOSE | SATURATE | MINERAL_SATURATE
    unit: Optional[str] = None
    upgrade: Optional[str] = None
    count: int = 1
    cost_minerals: int = 0
    cost_vespene: int = 0


def _army_floor(bases: int) -> int:
    return max(6, 2 * max(1, int(bases)))


@dataclass(frozen=True)
class StrategyPipeline:
    name: str
    milestones: List[Milestone]
    army_unit: str = "ROACH"
    max_extractors: int = 2
    army_floor_fn: Callable[[int], int] = _army_floor


# Structure / upgrade costs (Zerg commons).
# AI Arena / current LoTV balance: Roach Warren is minerals-only (150/0).
_COST = {
    "ROACHWARREN": (150, 0),
    "LAIR": (150, 100),
    "BANELINGNEST": (100, 50),
    "EXTRACTOR": (25, 0),
    "HATCHERY": (300, 0),
    "SPAWNINGPOOL": (200, 0),
    "GLIALRECONSTITUTION": (100, 100),
    "BURROW": (100, 100),
    "TUNNELINGCLAWS": (150, 150),
    "CENTRIFICALHOOKS": (150, 150),
    "ROACH": (75, 25),
    "DRONE": (50, 0),
}


def milestone_cost(unit_or_upgrade: str) -> tuple:
    return _COST.get(str(unit_or_upgrade).upper(), (0, 0))


# Pre-natural drone pause while banking 300 for the Hatch.
ROACH_TRANSITION_PRE_EXPAND_DRONES = 12

# Post-expand mineral drone stop for expand→saturate→warren (not full 16/base).
# Lower than 16×2 so larva go to Roaches before the enemy timing arrives.
EXPAND_SATURATE_DRONES = 20

# Strategies that share expand → mineral saturate → warren phase lock.
EXPAND_SATURATE_WARREN_STRATEGIES = frozenset(
    {"roach_transition", "roach_contain"}
)

# Baneling midgame: gas trio + nest → expand → Lair/Hooks (parallel lings) →
# second gas after Hooks → mass Ling/Bane waves.
BANE_TRANSITION_STRATEGIES = frozenset({"bane_transition"})

# Attack / rebuild wave size (Ling + Baneling bodies; each counts as 1).
# Attack gate: ≥60 once Hooks is done (L39). Rebuild when bodies < 10 and
# not superior (L42) — 4 Lings + 12 Banelings stay (total 16).
BANE_ATTACK_ARMY = 60
BANE_RETREAT_ARMY = 10


def uses_expand_saturate_warren(name: str) -> bool:
    return str(name or "") in EXPAND_SATURATE_WARREN_STRATEGIES


def uses_bane_transition_bo(name: str) -> bool:
    return str(name or "") in BANE_TRANSITION_STRATEGIES


def bane_army_count(world) -> int:
    """Combat bodies for bane waves (each Ling / Baneling counts as 1)."""
    return int(world.ready("ZERGLING") or 0) + int(world.ready("BANELING") or 0)


ROACH_TRANSITION_PIPELINE = StrategyPipeline(
    name="roach_transition",
    milestones=[
        # Pause ~12 drones → bank 300 → natural → EXPAND_SATURATE_DRONES →
        # warren (150/0 on AI Arena) → open gas for Roaches → 20 roaches →
        # lair + 2nd gas → full mineral saturate (16/base) → glial / burrow /
        # claws (roach slack). No gas during early mineral saturate.
        Milestone(
            "expand_natural",
            "EXPAND",
            unit="HATCHERY",
            count=2,
            cost_minerals=300,
        ),
        # Stop at EXPAND_SATURATE_DRONES (gas drones start with warren).
        Milestone("saturate", "SATURATE"),
        Milestone(
            "warren",
            "HAVE",
            unit="ROACHWARREN",
            cost_minerals=150,
            cost_vespene=0,
        ),
        # cost_* = one Roach — keeps optimal_gas from pulling off during COMPOSE.
        Milestone(
            "army_20",
            "COMPOSE",
            unit="ROACH",
            count=20,
            cost_minerals=75,
            cost_vespene=25,
        ),
        Milestone(
            "lair",
            "HAVE",
            unit="LAIR",
            cost_minerals=150,
            cost_vespene=100,
        ),
        # After Lair: fill 16 minerals / base (+ gas seats) before upgrades.
        Milestone("saturate_minerals", "MINERAL_SATURATE"),
        # Upgrades PRIMARY when affordable + warren free; while researching
        # (PENDING), spend larva on Roaches until finished, then bank next.
        Milestone(
            "glial",
            "RESEARCH",
            upgrade="GLIALRECONSTITUTION",
            cost_minerals=100,
            cost_vespene=100,
        ),
        Milestone(
            "burrow",
            "RESEARCH",
            upgrade="BURROW",
            cost_minerals=100,
            cost_vespene=100,
        ),
        Milestone(
            "claws",
            "RESEARCH",
            upgrade="TUNNELINGCLAWS",
            cost_minerals=150,
            cost_vespene=150,
        ),
    ],
    army_unit="ROACH",
    # Early cap 2; ``_phase_max_extractors`` scales with bases after Lair/bank.
    max_extractors=2,
    army_floor_fn=_army_floor,
)

ROACH_CONTAIN_PIPELINE = StrategyPipeline(
    name="roach_contain",
    milestones=[
        # Same early order as roach_transition: expand → EXPAND_SATURATE_DRONES →
        # warren → 20 Roaches → lair → full mineral saturate → upgrades.
        # Contain then takes a 3rd and mass Roaches for the push.
        Milestone(
            "expand_natural",
            "EXPAND",
            unit="HATCHERY",
            count=2,
            cost_minerals=300,
        ),
        Milestone("saturate", "SATURATE"),
        Milestone(
            "warren",
            "HAVE",
            unit="ROACHWARREN",
            cost_minerals=150,
            cost_vespene=0,
        ),
        Milestone(
            "army_20",
            "COMPOSE",
            unit="ROACH",
            count=20,
            cost_minerals=75,
            cost_vespene=25,
        ),
        Milestone(
            "lair",
            "HAVE",
            unit="LAIR",
            cost_minerals=150,
            cost_vespene=100,
        ),
        Milestone("saturate_minerals", "MINERAL_SATURATE"),
        # Same research sequencing as roach_transition (finish → then next).
        Milestone(
            "glial",
            "RESEARCH",
            upgrade="GLIALRECONSTITUTION",
            cost_minerals=100,
            cost_vespene=100,
        ),
        Milestone(
            "burrow",
            "RESEARCH",
            upgrade="BURROW",
            cost_minerals=100,
            cost_vespene=100,
        ),
        Milestone(
            "claws",
            "RESEARCH",
            upgrade="TUNNELINGCLAWS",
            cost_minerals=150,
            cost_vespene=150,
        ),
        Milestone("expand_third", "EXPAND", unit="HATCHERY", count=3, cost_minerals=300),
        Milestone(
            "army",
            "COMPOSE",
            unit="ROACH",
            count=60,
            cost_minerals=75,
            cost_vespene=25,
        ),
        # Further bases when banked are driven by MacroPreference.EXPAND_BANK
        # (no hard townhall ceiling after the planned 3rd).
    ],
    army_unit="ROACH",
    # Early/mid cap; ``_phase_max_extractors`` scales with bases after Lair/bank.
    max_extractors=3,
    army_floor_fn=_army_floor,
)

BANE_TRANSITION_PIPELINE = StrategyPipeline(
    name="bane_transition",
    milestones=[
        # Gas trio + **natural first** → Baneling Nest → Lair ASAP (nest ready
        # + 100 gas) while larva keep making Lings → Hooks → second gas →
        # continuous Ling/Bane compose. Attack gate is combat (Hooks + ≥60
        # army bodies). Expand-before-nest: Magannatha Terran switch floated
        # the Hatch while nest-first waited on gas.
        Milestone(
            "extractor",
            "HAVE",
            unit="EXTRACTOR",
            count=1,
            cost_minerals=25,
        ),
        Milestone(
            "expand_natural",
            "EXPAND",
            unit="HATCHERY",
            count=2,
            cost_minerals=300,
        ),
        Milestone(
            "nest",
            "HAVE",
            unit="BANELINGNEST",
            cost_minerals=100,
            cost_vespene=50,
        ),
        Milestone(
            "lair",
            "HAVE",
            unit="LAIR",
            cost_minerals=150,
            cost_vespene=100,
        ),
        Milestone(
            "hooks",
            "RESEARCH",
            upgrade="CENTRIFICALHOOKS",
            cost_minerals=150,
            cost_vespene=150,
        ),
        Milestone(
            "army",
            "COMPOSE",
            unit="ZERGLING",
            count=60,
            cost_minerals=50,
            cost_vespene=0,
        ),
    ],
    army_unit="ZERGLING",
    max_extractors=2,
    army_floor_fn=_army_floor,
)

PIPELINES: Dict[str, StrategyPipeline] = {
    ROACH_TRANSITION_PIPELINE.name: ROACH_TRANSITION_PIPELINE,
    ROACH_CONTAIN_PIPELINE.name: ROACH_CONTAIN_PIPELINE,
    BANE_TRANSITION_PIPELINE.name: BANE_TRANSITION_PIPELINE,
}


def pipeline_for(strategy_name: str) -> Optional[StrategyPipeline]:
    return PIPELINES.get(str(strategy_name))
