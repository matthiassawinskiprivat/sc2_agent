"""Own-economy / army snapshot for the teacher kernel (Drools-style \"facts\")."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional, Set, Tuple

# Unit types whose in-progress eggs/orders should count as pending production.
_PENDING_TRAIN_TYPES = (
    "DRONE",
    "OVERLORD",
    "ZERGLING",
    "QUEEN",
    "ROACH",
    "HYDRALISK",
    "MUTALISK",
    "CORRUPTOR",
    "ULTRALISK",
    "INFESTOR",
    "SWARMHOST",
    "VIPER",
    "OVERSEER",
    "BANELING",
)

# Tech / economy structures — include bot.already_pending so walking drones count.
_PENDING_STRUCTURE_TYPES = (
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
)

_MEETS_RESERVED = frozenset(
    {
        "ready",
        "total",
        "vespene_gte",
        "vespene_lt",
        "minerals_gte",
        "supply_left_lte",
        "supply_left_gte",
        "larva_gte",
        "larva_lt",
        "townhall_gte",
        "townhall_lt",
        "missing_upgrade",
        "upgrade_not_started",
        "upgrade_started",
        "upgrade",
        "upgrades",
        "enemy_expanded",
        "enemy_air",
        "enemy_dark_templar",
        "enemy_cloak",
        "enemy_siege_tanks",
    }
)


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
    # Includes teacher-issued walk-to-build latches (see issued_counts).
    pending_counts: Dict[str, int] = field(default_factory=dict)
    # In-game pending only (incomplete structures / already_pending) — no
    # speculative teacher expand latch. BO gates for warren/gas use this.
    game_pending_counts: Dict[str, int] = field(default_factory=dict)
    # Teacher executor in-flight build orders (drone still walking).
    issued_counts: Dict[str, int] = field(default_factory=dict)
    # Completed / in-progress upgrades by UpgradeId name.
    upgrades: Set[str] = field(default_factory=set)
    pending_upgrades: Set[str] = field(default_factory=set)
    townhall_count: int = 0
    queen_max_energy: float = 0.0
    own_start: Optional[Tuple[float, float]] = None
    enemy_start: Optional[Tuple[float, float]] = None
    # Enemy natural expansion (for contain DEFEND). None if unknown.
    enemy_natural: Optional[Tuple[float, float]] = None
    enemy_third: Optional[Tuple[float, float]] = None
    # Visible enemy combat counts (from scout) for matchup compose.
    enemy_army_counts: Dict[str, int] = field(default_factory=dict)
    # Latched FE / multi-base (from scout) — ling_rush floods lings, no tech switch.
    enemy_expanded: bool = False
    # Latched enemy air / air tech (from scout) — ling_rush opens Hydra AA.
    enemy_air: bool = False
    # Latched Dark Templar / Dark Shrine (from scout) — DT subset of L43.
    enemy_dark_templar: bool = False
    # Latched cloaked / burrowed threat (from scout) — Overseers + OL speed (L43).
    enemy_cloak: bool = False
    # Peak visible cloaked / burrowed count (Overseer scaling: 1 per 5).
    enemy_cloaked_count: int = 0
    # Latched Siege Tank (from scout) — Overlord speed + tank hold/dive (L49–L52).
    enemy_siege_tanks: bool = False
    # Home raid or advancing combat — L40 pre-Hooks Baneling morph; defense macro.
    under_threat: bool = False
    # Latched after a wiped attack wave — E6 rebuild drones/army before RESEARCH.
    army_crushed: bool = False
    # Latched once minerals > 500 — keeps dual-gas unlock when the bank dips
    # briefly while spending (2nd extractor must still start).
    mineral_bank_gas_latched: bool = False
    # E2–E4: surplus / low local mineral line → long-distance bridge + expand.
    needs_long_distance: bool = False
    # E4: any local field < ~100 remaining (or empty line) → replace Hatch.
    needs_base_replace: bool = False
    # Map expansion locations (all races). Enemy bases sitting on those sites
    # count as taken — keep expanding while free slots remain.
    expansion_slots: int = 0
    enemy_expansion_slots: int = 0
    game_loop: int = 0

    def townhalls_started(self) -> int:
        """
        Ready townhalls + Hatcheries morphing **in game**.

        Does not count a speculative teacher expand order (drone walking).
        That latch previously unlocked YAML warren / gas on a still-1-base.
        """
        return int(self.townhall_count or 0) + int(self.game_pending("HATCHERY") or 0)

    def townhalls_committed(self) -> int:
        """Started in game + in-flight expand order (walk-to-build)."""
        return self.townhalls_started() + int(self.issued("HATCHERY") or 0)

    @property
    def free_expansion_slots(self) -> int:
        """Sites not held by us or a visible enemy townhall."""
        claimed = int(self.townhalls_committed())
        taken = claimed + int(self.enemy_expansion_slots)
        return max(0, int(self.expansion_slots) - taken)

    def ready(self, unit_name: str) -> int:
        name = unit_name.upper()
        n = int(self.unit_counts.get(name, 0)) + int(
            self.structure_counts.get(name, 0)
        )
        # Burrowed Roaches still count for army / attack-gate size (L20/L21).
        if name == "ROACH":
            n += int(self.unit_counts.get("ROACHBURROWED", 0))
        return n

    def pending(self, unit_name: str) -> int:
        return int(self.pending_counts.get(unit_name.upper(), 0))

    def game_pending(self, unit_name: str) -> int:
        return int(self.game_pending_counts.get(unit_name.upper(), 0))

    def issued(self, unit_name: str) -> int:
        return int(self.issued_counts.get(unit_name.upper(), 0))

    def total(self, unit_name: str) -> int:
        """Ready + pending — used so we do not double-queue the same building."""
        return self.ready(unit_name) + self.pending(unit_name)

    def has_upgrade(self, upgrade_name: str) -> bool:
        return upgrade_name.upper() in self.upgrades

    def upgrade_started(self, upgrade_name: str) -> bool:
        name = upgrade_name.upper()
        return name in self.upgrades or name in self.pending_upgrades

    def meets(self, requirements: Mapping[str, Any]) -> bool:
        """
        ``requirements`` forms used in strategy YAML:

        - ``{ "DRONE": 16 }`` — ready count >= n
        - ``{ "ready": { "SPAWNINGPOOL": 1 } }`` — same, nested
        - ``{ "total": { "ZERGLING": 12 } }`` — ready + pending
        - ``{ "vespene_gte": 100, "vespene_lt": 100, "larva_gte": 1, "larva_lt": 1 }``
        - ``{ "missing_upgrade": "ZERGLINGMOVEMENTSPEED" }`` — not completed yet
        - ``{ "upgrade_not_started": "…" }`` — not completed and not researching
        - ``{ "upgrade_started": "…" }`` — researching or completed
        - ``{ "upgrade": { "ZERGLINGMOVEMENTSPEED": 1 } }`` — completed
        """
        if not requirements:
            return True

        if "vespene_gte" in requirements and self.vespene < int(requirements["vespene_gte"]):
            return False
        if "vespene_lt" in requirements and self.vespene >= int(requirements["vespene_lt"]):
            return False
        if "minerals_gte" in requirements and self.minerals < int(requirements["minerals_gte"]):
            return False
        if "supply_left_lte" in requirements and self.supply_left > int(
            requirements["supply_left_lte"]
        ):
            return False
        if "supply_left_gte" in requirements and self.supply_left < int(
            requirements["supply_left_gte"]
        ):
            return False
        if "larva_gte" in requirements and self.larva < int(requirements["larva_gte"]):
            return False
        if "larva_lt" in requirements and self.larva >= int(requirements["larva_lt"]):
            return False
        # Count started Hatcheries too — BO must not stall on morph timers.
        th_started = int(self.townhalls_started())
        if "townhall_gte" in requirements and th_started < int(
            requirements["townhall_gte"]
        ):
            return False
        if "townhall_lt" in requirements and th_started >= int(
            requirements["townhall_lt"]
        ):
            return False

        if "missing_upgrade" in requirements:
            if self.has_upgrade(str(requirements["missing_upgrade"])):
                return False
        if "upgrade_not_started" in requirements:
            if self.upgrade_started(str(requirements["upgrade_not_started"])):
                return False
        if "upgrade_started" in requirements:
            if not self.upgrade_started(str(requirements["upgrade_started"])):
                return False
        if "enemy_expanded" in requirements:
            if bool(self.enemy_expanded) != bool(requirements["enemy_expanded"]):
                return False
        if "enemy_air" in requirements:
            if bool(self.enemy_air) != bool(requirements["enemy_air"]):
                return False
        if "enemy_dark_templar" in requirements:
            if bool(self.enemy_dark_templar) != bool(
                requirements["enemy_dark_templar"]
            ):
                return False
        if "enemy_cloak" in requirements:
            if bool(self.enemy_cloak) != bool(requirements["enemy_cloak"]):
                return False
        if "enemy_siege_tanks" in requirements:
            if bool(self.enemy_siege_tanks) != bool(
                requirements["enemy_siege_tanks"]
            ):
                return False

        upgrade_req = requirements.get("upgrade") or requirements.get("upgrades") or {}
        if isinstance(upgrade_req, str):
            upgrade_req = {upgrade_req: 1}
        for name, needed in dict(upgrade_req).items():
            if int(needed) and not self.has_upgrade(str(name)):
                return False

        if "ready" in requirements or "total" in requirements:
            ready_req = requirements.get("ready") or {}
            total_req = requirements.get("total") or {}
            for name, n in ready_req.items():
                if self.ready(str(name)) < int(n):
                    return False
            for name, n in total_req.items():
                if self.total(str(name)) < int(n):
                    return False

        for name, n in requirements.items():
            if name in _MEETS_RESERVED:
                continue
            if self.ready(str(name)) < int(n):
                return False
        return True


def world_state_from_bot(bot: Any) -> WorldState:
    """Build a WorldState from a python-sc2 BotAI (or compatible mock)."""
    from sc2.ids.unit_typeid import UnitTypeId
    from sc2.ids.upgrade_id import UpgradeId

    unit_counts: Dict[str, int] = {}
    structure_counts: Dict[str, int] = {}
    game_pending_counts: Dict[str, int] = {}
    issued_counts: Dict[str, int] = {}

    units = getattr(bot, "units", None)
    if units is not None:
        for u in list(units):
            tid = getattr(u, "type_id", None)
            if tid is None:
                continue
            name = tid.name if hasattr(tid, "name") else str(tid)
            if bool(getattr(u, "is_structure", False)):
                continue  # counted via bot.structures below
            # Morphing cocoons count as pending of the finished unit.
            if name == "BANELINGCOCOON":
                game_pending_counts["BANELING"] = (
                    int(game_pending_counts.get("BANELING", 0)) + 1
                )
                continue
            if name == "OVERLORDCOCOON":
                game_pending_counts["OVERSEER"] = (
                    int(game_pending_counts.get("OVERSEER", 0)) + 1
                )
                continue
            unit_counts[name] = unit_counts.get(name, 0) + 1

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
                game_pending_counts[name] = game_pending_counts.get(name, 0) + 1

    # Egg / train / structure orders via bot.already_pending when available.
    already_pending = getattr(bot, "already_pending", None)
    if callable(already_pending):
        for name in _PENDING_TRAIN_TYPES + _PENDING_STRUCTURE_TYPES:
            try:
                n = int(already_pending(UnitTypeId[name]) or 0)
            except Exception:
                n = 0
            if n > 0:
                game_pending_counts[name] = max(
                    int(game_pending_counts.get(name, 0)), n
                )

    # Teacher executor in-flight builds (drone still walking to the site).
    # Kept separate from game_pending so BO gates do not unlock on a latch.
    issued = getattr(bot, "_teacher_pending_builds", None) or {}
    for name, n in dict(issued).items():
        key = str(name).upper()
        try:
            issued_counts[key] = max(int(issued_counts.get(key, 0)), int(n))
        except (TypeError, ValueError):
            issued_counts[key] = max(int(issued_counts.get(key, 0)), 1)

    # Combined pending for total() / HAVE double-queue (game + issued).
    pending_counts: Dict[str, int] = dict(game_pending_counts)
    for key, n in issued_counts.items():
        pending_counts[key] = max(int(pending_counts.get(key, 0)), int(n))

    upgrades: Set[str] = set()
    pending_upgrades: Set[str] = set()
    state = getattr(bot, "state", None)
    state_upgrades = getattr(state, "upgrades", None) if state is not None else None
    if state_upgrades is not None:
        for up in state_upgrades:
            name = up.name if hasattr(up, "name") else str(up)
            upgrades.add(str(name).upper())

    already_pending_upgrade = getattr(bot, "already_pending_upgrade", None)
    if callable(already_pending_upgrade):
        for up in UpgradeId:
            try:
                progress = float(already_pending_upgrade(up) or 0.0)
            except Exception:
                continue
            if progress >= 1.0:
                upgrades.add(up.name)
            elif progress > 0.0:
                pending_upgrades.add(up.name)

    larva_attr = getattr(bot, "larva", None)
    if larva_attr is not None and hasattr(larva_attr, "__iter__"):
        larva = len(list(larva_attr))
    else:
        larva = int(unit_counts.get("LARVA", 0))

    # Ready townhalls only — incomplete Hatcheries must not open warren/lair
    # gates or mark the expand milestone DONE (roach transition BO).
    townhalls = getattr(bot, "townhalls", None)
    if townhalls is not None:
        townhall_count = sum(
            1
            for th in list(townhalls)
            if bool(getattr(th, "is_ready", True))
        )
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

    enemy_natural = None
    enemy_third = None
    try:
        from src.teacher.scout import enemy_natural_location, enemy_third_location

        nat = enemy_natural_location(bot)
        if nat is not None:
            enemy_natural = (float(nat.x), float(nat.y))
        third = enemy_third_location(bot)
        if third is not None:
            enemy_third = (float(third.x), float(third.y))
    except Exception:
        enemy_natural = None
        enemy_third = None

    supply_left = int(getattr(bot, "supply_left", 0) or 0)
    supply_cap = int(getattr(bot, "supply_cap", 0) or 0)
    supply_used = int(getattr(bot, "supply_used", 0) or 0)
    if supply_cap and supply_left == 0 and supply_used:
        supply_left = max(0, supply_cap - supply_used)

    game_loop = 0
    if state is not None:
        game_loop = int(getattr(state, "game_loop", 0) or 0)

    # Expansion map occupancy (keep claiming free sites until map is full).
    expansion_slots = 0
    enemy_expansion_slots = 0
    try:
        from src.teacher.executor import expansion_map_occupancy

        expansion_slots, enemy_expansion_slots = expansion_map_occupancy(bot)
    except Exception:
        expansion_slots, enemy_expansion_slots = 0, 0

    needs_ld = False
    needs_replace = False
    try:
        from src.runtime.mining_controller import mining_line_status

        needs_ld, needs_replace = mining_line_status(bot)
    except Exception:
        needs_ld, needs_replace = False, False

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
        game_pending_counts=game_pending_counts,
        issued_counts=issued_counts,
        upgrades=upgrades,
        pending_upgrades=pending_upgrades,
        townhall_count=townhall_count,
        queen_max_energy=queen_max_energy,
        own_start=own_start,
        enemy_start=enemy_start,
        enemy_natural=enemy_natural,
        enemy_third=enemy_third,
        needs_long_distance=bool(needs_ld),
        needs_base_replace=bool(needs_replace),
        expansion_slots=expansion_slots,
        enemy_expansion_slots=enemy_expansion_slots,
        game_loop=game_loop,
    )
