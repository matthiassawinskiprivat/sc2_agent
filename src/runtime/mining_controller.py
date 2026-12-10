from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Set, Tuple
from unittest.mock import Mock

from sc2.position import Point2

if TYPE_CHECKING:
    from sc2.bot_ai import BotAI

# Pull drones off the mineral line when hostiles get this close.
_WORKER_FLEE_RADIUS = 10.0
# Prefer a hatch at least this far from the nearest threat when fleeing.
_WORKER_SAFE_HATCH_MARGIN = 12.0
# Local saturation (E2): 2 drones per mineral field; surplus → long-distance.
WORKERS_PER_MINERAL_FIELD = 2
# E4: any local field below this remaining → Hatch is due for replacement.
_LOW_MINERAL_FIELD = 100.0
# Local mineral radius around a townhall (same as _local_minerals default).
_LOCAL_MINERAL_RADIUS = 15.0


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
    fields = getattr(bot, "mineral_field", None)
    if fields:
        try:
            return list(fields)
        except TypeError:
            pass
    all_units = getattr(bot, "all_units", None) or []
    try:
        return [u for u in all_units if getattr(u, "is_mineral_field", False) is True]
    except TypeError:
        return []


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
    # MagicMock bots auto-create ``_mine_anchor_pos`` — ignore non-Point2.
    if isinstance(mine_anchor, Point2):
        return mine_anchor
    townhalls = _iter_townhalls(bot)
    if townhalls:
        pos = getattr(townhalls[0], "position", None)
        if isinstance(pos, Point2):
            return pos
    spawn = getattr(bot, "_spawn_hatchery_pos", None)
    return spawn if isinstance(spawn, Point2) else None


def _townhall_is_ready(th: Any) -> bool:
    """
    True for a finished Hatch / CC / Nexus that can accept mineral returns.

    Incomplete expansions must not count as local mining bases — assigning
    drones there while the main still has open 2/field seats parks them until
    the morph finishes (resource-efficiency / E2).
    """
    if th is None:
        return False
    ready = getattr(th, "is_ready", None)
    # ``is True`` / ``is False`` — MagicMock auto-attrs are neither.
    if ready is False:
        return False
    if ready is True:
        return True
    bp = getattr(th, "build_progress", None)
    if isinstance(bp, (int, float)) and not isinstance(bp, bool):
        try:
            return float(bp) >= 1.0 - 1e-6
        except (TypeError, ValueError):
            return True
    # Missing / Mock attrs → treat ready (unit-test fixtures).
    return True


def _iter_townhalls(bot: "BotAI") -> List[Any]:
    """
    Ready townhalls as a finite list.

    Incomplete (still-building) hatches are excluded so their mineral line is
    not treated as local seats. Avoids ``list(MagicMock())`` (infinite) in
    unit tests while supporting python-sc2 ``Units`` and plain lists.
    """
    ths = getattr(bot, "townhalls", None)
    if ths is None:
        return []
    if getattr(ths, "exists", True) is False:
        return []
    if isinstance(ths, (list, tuple)):
        raw = [t for t in ths if t is not None]
    elif isinstance(ths, Mock):
        first = getattr(ths, "first", None)
        raw = [first] if first is not None else []
    else:
        try:
            raw = list(ths)
        except TypeError:
            first = getattr(ths, "first", None)
            raw = [first] if first is not None else []
    return [t for t in raw if _townhall_is_ready(t)]


def _mineral_has_contents(mineral: Any) -> bool:
    """False when the patch is known-empty; True when contents are unknown."""
    raw = getattr(mineral, "mineral_contents", None)
    if raw is None:
        return True
    try:
        return float(raw) > 0.0
    except (TypeError, ValueError):
        return True


def _allow_long_distance_mining(bot: "BotAI") -> bool:
    """
    Distant (non-base) mineral lines are opt-in.

    Teacher sets ``bot._allow_long_distance_mining`` when minerals cannot
    afford a Hatchery **or** when oversat / low local fields require surplus
    long-distance (E2–E4). Expand remains the fix — LD is the bridge.
    """
    return getattr(bot, "_allow_long_distance_mining", False) is True


def _mineral_contents(mineral: Any) -> Optional[float]:
    raw = getattr(mineral, "mineral_contents", None)
    if raw is None:
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def _mineral_tag(mineral: Any) -> int:
    tag = getattr(mineral, "tag", None)
    try:
        return int(tag) if tag is not None else id(mineral)
    except (TypeError, ValueError):
        return id(mineral)


def _distance_le(unit: Any, anchor: Any, radius: float) -> bool:
    """True when ``unit.distance_to(anchor)`` is a real number ≤ ``radius``."""
    if anchor is None or isinstance(anchor, Mock):
        return False
    try:
        d = unit.distance_to(anchor)
    except (TypeError, ValueError):
        return False
    if isinstance(d, Mock) or not isinstance(d, (int, float)):
        return False
    try:
        return float(d) <= float(radius)
    except (TypeError, ValueError):
        return False


def _collect_local_minerals(
    bot: "BotAI", radius: float = _LOCAL_MINERAL_RADIUS
) -> List:
    """Mineral patches near any ready townhall (remaining contents only)."""
    minerals = [m for m in _mineral_targets(bot) if _mineral_has_contents(m)]
    if not minerals:
        return []
    townhalls = _iter_townhalls(bot)
    if not townhalls:
        anchor = _hatch_anchor(bot)
        if anchor is None or isinstance(anchor, Mock):
            return []
        return [m for m in minerals if _distance_le(m, anchor, radius)]

    local: List = []
    seen: Set[int] = set()
    for th in townhalls:
        pos = getattr(th, "position", None)
        if pos is None or isinstance(pos, Mock):
            continue
        for m in minerals:
            mtag = _mineral_tag(m)
            if mtag in seen:
                continue
            if _distance_le(m, pos, radius):
                seen.add(mtag)
                local.append(m)
    return local


def _distant_minerals(
    bot: "BotAI",
    local: Sequence[Any],
    radius: float = _LOCAL_MINERAL_RADIUS,
) -> List:
    """Map minerals outside every townhall's local radius (remaining only)."""
    local_ids = {_mineral_tag(m) for m in local}
    minerals = [m for m in _mineral_targets(bot) if _mineral_has_contents(m)]
    return [m for m in minerals if _mineral_tag(m) not in local_ids]


def _min_distance_to_bases(mineral: Any, townhalls: Sequence[Any]) -> float:
    """
    Shortest distance from a mineral patch to any townhall.

    Long-distance mining should prefer the closest expo line (any base), not
    whichever patch happens to be nearest the surplus drone.
    """
    best = float("inf")
    for th in townhalls:
        pos = getattr(th, "position", None)
        if pos is None or isinstance(pos, Mock):
            continue
        try:
            d = mineral.distance_to(pos)
        except (TypeError, ValueError):
            continue
        if isinstance(d, Mock) or not isinstance(d, (int, float)):
            continue
        try:
            best = min(best, float(d))
        except (TypeError, ValueError):
            continue
    return best


def sort_distant_minerals_by_base_proximity(
    distant: Sequence[Any], townhalls: Sequence[Any]
) -> List:
    """Stable order: closest-to-any-base first, then tag for determinism."""
    keyed: List[Tuple[float, int, Any]] = []
    for m in distant:
        keyed.append(
            (
                _min_distance_to_bases(m, townhalls),
                _mineral_tag(m),
                m,
            )
        )
    keyed.sort(key=lambda row: (row[0], row[1]))
    return [row[2] for row in keyed]


def mining_line_status(
    bot: "BotAI",
    *,
    mineral_workers: Optional[int] = None,
    radius: float = _LOCAL_MINERAL_RADIUS,
) -> Tuple[bool, bool]:
    """
    ``(needs_long_distance, needs_base_replace)`` for E2–E4.

    - **needs_base_replace** (E4): any local field has ``< ~100`` remaining,
      or the local line is empty while a Hatch still stands.
    - **needs_long_distance** (E2): oversaturated vs 2/field, or replace, or
      local seats cannot hold all mineral drones.
    """
    local = _collect_local_minerals(bot, radius=radius)
    townhalls = _iter_townhalls(bot)
    needs_replace = False
    if townhalls and not local:
        needs_replace = True
    for m in local:
        contents = _mineral_contents(m)
        if contents is not None and contents < float(_LOW_MINERAL_FIELD):
            needs_replace = True
            break
        # Empty patches filtered by _mineral_has_contents — also check raw.
        raw = getattr(m, "mineral_contents", None)
        if raw is not None:
            try:
                if float(raw) <= 0.0:
                    needs_replace = True
                    break
            except (TypeError, ValueError):
                pass

    seats = len(local) * int(WORKERS_PER_MINERAL_FIELD)
    if mineral_workers is None:
        # Same seat pressure as assign: skip builders, subtract gas quota.
        mineral_workers = _mineral_worker_count_for_seats(bot)
    needs_ld = bool(needs_replace)
    if seats <= 0 and int(mineral_workers) > 0:
        needs_ld = True
    elif int(mineral_workers) > seats:
        needs_ld = True
    return needs_ld, needs_replace


def _local_minerals(bot: "BotAI", radius: float = _LOCAL_MINERAL_RADIUS) -> List:
    """
    Mineral patches near any ready townhall (remaining contents only).

    Multi-base: union of each hatch's local line. When every local line is
    mined out, fall back to map-wide patches **only** if long-distance mining
    is allowed; otherwise return empty so drones idle / wait for the next
    Hatchery instead of walking across the map as the steady-state plan.
    """
    local = _collect_local_minerals(bot, radius=radius)
    if local:
        return local
    minerals = [m for m in _mineral_targets(bot) if _mineral_has_contents(m)]
    if not minerals:
        return []
    return minerals if _allow_long_distance_mining(bot) else []


def _mineral_worker_count_for_seats(bot: "BotAI") -> int:
    """
    Workers that need mineral seats (non-building workers minus gas quota).

    Building drones must not inflate seat pressure — that used to flip
    ``need_distant`` on while the main still had open 2/field seats, then
    sticky LD left the line underfilled after the morph drained local miners.
    """
    workers = getattr(bot, "workers", None) or []
    try:
        pool = list(workers)
    except TypeError:
        pool = []
    n = 0
    for w in pool:
        if _worker_is_building(w):
            continue
        n += 1
    return max(0, int(n) - int(_gas_worker_quota(bot)))


def mining_assignment_minerals(
    bot: "BotAI", radius: float = _LOCAL_MINERAL_RADIUS
) -> Tuple[List, List]:
    """
    ``(local, distant)`` mineral pools for E2 worker assignment.

    Local = patches near any Hatch. Distant patches are included **only** when
    long-distance mining is allowed **and** local seats are full (or the local
    line is empty). Early-game ``minerals < 300`` must not park gas pull-off
    drones on a future third-base line while the main still has 2/field seats.
    """
    local = _collect_local_minerals(bot, radius=radius)
    if not _allow_long_distance_mining(bot):
        return local, []
    seats = len(local) * int(WORKERS_PER_MINERAL_FIELD)
    need_distant = (not local) or (
        _mineral_worker_count_for_seats(bot) > seats
    )
    if not need_distant:
        return local, []
    distant = _distant_minerals(bot, local, radius=radius)
    if not local and not distant:
        distant = [
            m for m in _mineral_targets(bot) if _mineral_has_contents(m)
        ]
    return local, distant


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

        # Same E2 gate as SpeedMining: distant only when seats are full.
        local_minerals, distant = mining_assignment_minerals(bot)
        allow_ld = _allow_long_distance_mining(bot)
        # Fallback when local is empty: map-wide only under LD gate.
        if not local_minerals and allow_ld and not distant:
            mineral_fallback = [
                m for m in _mineral_targets(bot) if _mineral_has_contents(m)
            ]
        else:
            mineral_fallback = []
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
        if not local_minerals and not distant and not mineral_fallback and not gas_targets:
            return

        extractor_tags = {int(e.tag) for e in gas_targets}
        gas_assigned = {
            int(w.tag)
            for w in bot.workers
            if (_order_target_tag(w) in extractor_tags)
            or getattr(w, "is_carrying_vespene", False)
        }
        gas_slots = min(_gas_worker_quota(bot), len(gas_targets) * self.WORKERS_PER_EXTRACTOR)

        # Count mineral workers already assigned to each local patch (E2).
        local_tags = {_mineral_tag(m): m for m in local_minerals}
        patch_load: Dict[int, int] = {t: 0 for t in local_tags}
        for w in bot.workers:
            for ot in _all_order_target_tags(w):
                if ot in patch_load:
                    patch_load[ot] += 1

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

            # Prefer under-filled local patches (≤2/field).
            underfilled = [
                local_tags[t]
                for t, n in patch_load.items()
                if n < int(WORKERS_PER_MINERAL_FIELD)
            ]
            if underfilled:
                nearest = min(underfilled, key=lambda m: worker.distance_to(m))
                bot.do(worker.gather(nearest))
                patch_load[_mineral_tag(nearest)] = (
                    int(patch_load.get(_mineral_tag(nearest), 0)) + 1
                )
                continue

            # Surplus → long-distance (E2), else any remaining local / fallback.
            # Prefer the expo line closest to any Hatch (shortest haul).
            pool = distant or mineral_fallback or local_minerals
            if pool:
                halls = _iter_townhalls(bot)
                if distant and halls and pool is distant:
                    nearest = min(
                        pool,
                        key=lambda m: (
                            _min_distance_to_bases(m, halls),
                            int(patch_load.get(_mineral_tag(m), 0)),
                            float(worker.distance_to(m)),
                        ),
                    )
                    patch_load[_mineral_tag(nearest)] = (
                        int(patch_load.get(_mineral_tag(nearest), 0)) + 1
                    )
                else:
                    nearest = min(pool, key=lambda m: worker.distance_to(m))
                bot.do(worker.gather(nearest))


class LearnedMiningController(MiningController):
    """Stub for future RL mining policy replacement."""

    def __init__(self, checkpoint_path: str | None = None) -> None:
        self.checkpoint_path = checkpoint_path

    async def step(self, bot: "BotAI", worker_tags: Set[int]) -> None:
        raise NotImplementedError(
            "LearnedMiningController is not implemented yet; use ScriptedMiningController."
        )
