from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, List, Optional, Sequence, Set, Tuple
from unittest.mock import Mock

from sc2.position import Point2

if TYPE_CHECKING:
    from sc2.bot_ai import BotAI

# Pull drones off the mineral line when hostiles get this close.
_WORKER_FLEE_RADIUS = 10.0
# Prefer a hatch at least this far from the nearest threat when fleeing.
_WORKER_SAFE_HATCH_MARGIN = 12.0


class MiningController(ABC):
    """Pluggable worker mining — scripted today, learned policy later."""

    @abstractmethod
    async def step(self, bot: "BotAI", worker_tags: Set[int]) -> None:
        """Issue gather/mineral orders for workers in the mining role."""


class NoOpMiningController(MiningController):
    """Workers stay idle except when pulled by build or micro agents."""

    async def step(self, bot: "BotAI", worker_tags: Set[int]) -> None:
        return


def _mineral_targets(bot: "BotAI") -> List:
    if bot.mineral_field:
        return list(bot.mineral_field)
    return [u for u in bot.all_units if getattr(u, "is_mineral_field", False)]


def _gas_targets(bot: "BotAI") -> List:
    if bot.vespene_geyser:
        return list(bot.vespene_geyser)
    return [u for u in bot.all_units if getattr(u, "is_vespene_geyser", False)]


def _gas_worker_quota(bot: "BotAI") -> int:
    """Standing MINE_GAS quota from the build bot (0 => no gas mining)."""
    return max(0, int(getattr(bot, "_gas_worker_quota", 0) or 0))


def _tag_from_order_target(target) -> Optional[int]:
    """Normalize an order target to a unit tag, or None for Point2 / missing."""
    if target is None:
        return None
    if isinstance(target, bool):
        return None
    if isinstance(target, int):
        return int(target)
    tag = getattr(target, "tag", None)
    if isinstance(tag, int):
        return int(tag)
    try:
        return int(target)
    except (TypeError, ValueError):
        return None


def _order_target_tag(worker) -> Optional[int]:
    """Current order unit-tag target, or None when targeting a Point2 / missing."""
    return _tag_from_order_target(getattr(worker, "order_target", None))


def _all_order_target_tags(worker) -> Set[int]:
    """
    Unit tags from the full order queue (current + queued).

    Speed-mining often uses move + queued SMART/gather; looking only at
    ``order_target`` misses a drone that is still committed to an extractor.
    """
    tags: Set[int] = set()
    current = _order_target_tag(worker)
    if current is not None:
        tags.add(current)
    orders = getattr(worker, "orders", None) or []
    for order in orders:
        target = getattr(order, "target", None)
        tag = _tag_from_order_target(target)
        if tag is not None:
            tags.add(tag)
    return tags


def _hatch_anchor(bot: "BotAI") -> Optional["Point2"]:
    """Prefer manager MINE region hatch, then spawn hatch, then first townhall."""
    mine_anchor = getattr(bot, "_mine_anchor_pos", None)
    if mine_anchor is not None:
        return mine_anchor
    townhalls = _iter_townhalls(bot)
    if townhalls:
        pos = getattr(townhalls[0], "position", None)
        if pos is not None:
            return pos
    return getattr(bot, "_spawn_hatchery_pos", None)


def _iter_townhalls(bot: "BotAI") -> List[Any]:
    """
    Ready townhalls as a finite list.

    Avoids ``list(MagicMock())`` (infinite) in unit tests while supporting
    python-sc2 ``Units`` and plain lists.
    """
    ths = getattr(bot, "townhalls", None)
    if ths is None:
        return []
    if getattr(ths, "exists", True) is False:
        return []
    if isinstance(ths, (list, tuple)):
        return [t for t in ths if t is not None]
    if isinstance(ths, Mock):
        first = getattr(ths, "first", None)
        return [first] if first is not None else []
    try:
        return list(ths)
    except TypeError:
        first = getattr(ths, "first", None)
        return [first] if first is not None else []


def _mineral_has_contents(mineral: Any) -> bool:
    """False when the patch is known-empty; True when contents are unknown."""
    raw = getattr(mineral, "mineral_contents", None)
    if raw is None:
        return True
    try:
        return float(raw) > 0.0
    except (TypeError, ValueError):
        return True


def _local_minerals(bot: "BotAI", radius: float = 15.0) -> List:
    """
    Mineral patches near any ready townhall (remaining contents only).

    Multi-base: union of each hatch's local line. Single-base / no townhalls:
    fall back to the mine-anchor hatch, then all fields.
    """
    minerals = [m for m in _mineral_targets(bot) if _mineral_has_contents(m)]
    if not minerals:
        return []
    townhalls = _iter_townhalls(bot)
    if not townhalls:
        anchor = _hatch_anchor(bot)
        if anchor is None:
            return minerals
        local = [m for m in minerals if m.distance_to(anchor) <= radius]
        return local if local else minerals

    local: List = []
    seen: Set[int] = set()
    for th in townhalls:
        pos = getattr(th, "position", None)
        if pos is None:
            continue
        for m in minerals:
            tag = getattr(m, "tag", None)
            try:
                mtag = int(tag) if tag is not None else id(m)
            except (TypeError, ValueError):
                mtag = id(m)
            if mtag in seen:
                continue
            try:
                if float(m.distance_to(pos)) <= radius:
                    seen.add(mtag)
                    local.append(m)
            except (TypeError, ValueError):
                continue
    return local if local else minerals


def _worker_is_building(worker) -> bool:
    """True while a drone is traveling to / executing a structure build order."""
    # Use `is True` so MagicMock auto-attrs do not look like constructing units.
    if getattr(worker, "is_constructing", False) is True:
        return True
    orders = getattr(worker, "orders", None) or []
    for order in orders:
        ability = getattr(order, "ability", None)
        aid = getattr(ability, "id", None) or getattr(order, "ability_id", None)
        name = str(getattr(aid, "name", aid) or "")
        if "BUILD_" in name or name.startswith("ZERGBUILD_"):
            return True
    return False


def _iter_enemy_hostiles(bot: "BotAI") -> List[Any]:
    """Visible enemy mobiles + static defenses that threaten workers."""
    out: List[Any] = []
    seen: Set[int] = set()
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
            if isinstance(tag, int):
                if tag in seen:
                    continue
                seen.add(tag)
            # Skip eggs / larva morphs if flagged.
            type_id = getattr(u, "type_id", None)
            name = str(getattr(type_id, "name", type_id) or "")
            if name in ("EGG", "LARVA"):
                continue
            health = getattr(u, "health", None)
            try:
                if health is not None and float(health) <= 0:
                    continue
            except (TypeError, ValueError):
                pass
            out.append(u)
    return out


def nearest_hostile_to(
    unit: Any,
    hostiles: Sequence[Any],
) -> Tuple[Optional[Any], float]:
    """Closest hostile and distance; ``(None, inf)`` when empty / no position."""
    pos = getattr(unit, "position", None)
    if not isinstance(pos, Point2) or not hostiles:
        return None, float("inf")
    best = None
    best_d = float("inf")
    for e in hostiles:
        epos = getattr(e, "position", None)
        if not isinstance(epos, Point2):
            continue
        try:
            d = float(unit.distance_to(e))
        except (TypeError, ValueError):
            d = float(pos.distance_to(epos))
        if d < best_d:
            best_d = d
            best = e
    return best, best_d


def worker_under_threat(
    worker: Any,
    hostiles: Sequence[Any],
    *,
    radius: float = _WORKER_FLEE_RADIUS,
) -> bool:
    """True when any hostile sits within ``radius`` of the worker."""
    _, dist = nearest_hostile_to(worker, hostiles)
    return dist <= float(radius)


def select_worker_flee_point(
    bot: "BotAI",
    worker: Any,
    hostiles: Sequence[Any],
) -> Optional[Point2]:
    """
    Hatch (or start) farthest from the nearest threat — drones never sit on
    the raid; they mine elsewhere or stack at a safe hatch.
    """
    threat, _ = nearest_hostile_to(worker, hostiles)
    threat_pos = getattr(threat, "position", None) if threat is not None else None
    townhalls = _iter_townhalls(bot)
    candidates: List[Point2] = []
    for th in townhalls:
        pos = getattr(th, "position", None)
        if isinstance(pos, Point2):
            candidates.append(pos)
    start = getattr(bot, "start_location", None)
    if isinstance(start, Point2):
        candidates.append(start)
    if not candidates:
        return None
    if not isinstance(threat_pos, Point2):
        # No geometry on the threat — run to nearest hatch.
        wpos = getattr(worker, "position", None)
        if isinstance(wpos, Point2):
            return min(candidates, key=lambda p: float(wpos.distance_to(p)))
        return candidates[0]

    # Prefer hatches outside the threat bubble; else the farthest hatch.
    safe = [
        p
        for p in candidates
        if float(p.distance_to(threat_pos)) >= _WORKER_SAFE_HATCH_MARGIN
    ]
    pool = safe if safe else candidates
    return max(pool, key=lambda p: float(p.distance_to(threat_pos)))


def evacuate_workers_from_enemies(
    bot: "BotAI",
    workers: Sequence[Any],
    *,
    radius: float = _WORKER_FLEE_RADIUS,
) -> Set[int]:
    """
    Move threatened drones to a safe hatch.

    Returns tags that fled (caller should skip mining / clear sticky assigns).
    Building drones are included — dying on a blocked expand is worse than
    cancelling the walk.
    """
    hostiles = _iter_enemy_hostiles(bot)
    if not hostiles or not workers:
        return set()
    fled: Set[int] = set()
    do = getattr(bot, "do", None)
    if do is None:
        return fled
    for worker in workers:
        tag = getattr(worker, "tag", None)
        if tag is None:
            continue
        if not worker_under_threat(worker, hostiles, radius=radius):
            continue
        dest = select_worker_flee_point(bot, worker, hostiles)
        if dest is None:
            continue
        do(worker.move(dest))
        fled.add(int(tag))
    return fled


def _worker_needs_mining_order(worker) -> bool:
    if _worker_is_building(worker):
        return False
    if worker.is_carrying_minerals or worker.is_carrying_vespene:
        return False
    if worker.is_idle:
        return True
    orders = getattr(worker, "orders", None)
    if orders is not None and len(orders) == 0:
        return True
    if not worker.is_gathering:
        return True
    return False


class ScriptedMiningController(MiningController):
    """
    Simple mineral/gas assignment using burnysc2 (python-sc2) gather orders.

    Orders go through ``bot.do`` so they flush with the build env action path.
    Gas gather targets ready extractors (never raw geysers).
    """

    WORKERS_PER_EXTRACTOR = 3

    async def step(self, bot: "BotAI", worker_tags: Set[int]) -> None:
        if not worker_tags:
            return
        workers = [u for u in bot.workers if u.tag in worker_tags]
        if not workers:
            return

        fled = evacuate_workers_from_enemies(bot, workers)
        workers = [w for w in workers if int(w.tag) not in fled]
        if not workers:
            return

        mineral_targets = _local_minerals(bot)
        from sc2.ids.unit_typeid import UnitTypeId

        extractors = bot.structures(UnitTypeId.EXTRACTOR)
        ready = getattr(extractors, "ready", extractors)
        if ready is None or getattr(ready, "exists", True) is False:
            gas_targets = []
        else:
            try:
                gas_targets = list(ready)
            except TypeError:
                gas_targets = []
        if not mineral_targets and not gas_targets:
            return

        extractor_tags = {int(e.tag) for e in gas_targets}
        gas_assigned = {
            int(w.tag)
            for w in bot.workers
            if (_order_target_tag(w) in extractor_tags)
            or getattr(w, "is_carrying_vespene", False)
        }
        gas_slots = min(_gas_worker_quota(bot), len(gas_targets) * self.WORKERS_PER_EXTRACTOR)

        for worker in workers:
            if worker.is_carrying_minerals or worker.is_carrying_vespene:
                if bot.townhalls:
                    bot.do(worker.return_resource())
                continue
            if not _worker_needs_mining_order(worker):
                continue

            # Fill extractor slots only when the manager set a MINE_GAS quota.
            if gas_targets and gas_slots > 0 and len(gas_assigned) < gas_slots:
                nearest = min(gas_targets, key=lambda g: worker.distance_to(g))
                bot.do(worker.gather(nearest))
                gas_assigned.add(int(worker.tag))
                continue

            if mineral_targets:
                nearest = min(mineral_targets, key=lambda m: worker.distance_to(m))
                bot.do(worker.gather(nearest))


class LearnedMiningController(MiningController):
    """Stub for future RL mining policy replacement."""

    def __init__(self, checkpoint_path: str | None = None) -> None:
        self.checkpoint_path = checkpoint_path

    async def step(self, bot: "BotAI", worker_tags: Set[int]) -> None:
        raise NotImplementedError(
            "LearnedMiningController is not implemented yet; use ScriptedMiningController."
        )
