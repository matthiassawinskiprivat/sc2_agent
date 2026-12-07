"""Speed-mining worker control (Ares-style boost, no AresBot dependency).

Ports the competitive move-then-SMART pattern used by Ares-sc2 SpeedMining /
Mining(mineral_boost=True), plus sticky mineral-patch assignment so workers
do not thrash between nearest patches every step.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, List, Optional, Set, Tuple

from sc2.ids.ability_id import AbilityId
from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2

from src.runtime.mining_controller import (
    MiningController,
    _all_order_target_tags,
    _gas_worker_quota,
    _hatch_anchor,
    _iter_townhalls,
    _local_minerals,
    _order_target_tag,
    _worker_is_building,
    evacuate_workers_from_enemies,
)

if TYPE_CHECKING:
    from sc2.bot_ai import BotAI
    from sc2.unit import Unit

TOWNHALL_RADIUS = 2.75
TOWNHALL_RETURN_FACTOR = 1.08
# Squared-distance band for issuing the boost move (Ares uses 0.5625..4.0).
BOOST_DIST_SQ_MIN = 0.5625
BOOST_DIST_SQ_MAX = 4.0
WORKER_RADIUS = 0.375
MAX_WORKERS_PER_PATCH = 2
# Soft mineral saturation per hatch (≈ 8 patches × 2). Gas is separate.
MAX_MINERAL_WORKERS_PER_BASE = 16
BASE_MINERAL_RADIUS = 15.0


def _towards(origin: Point2, target: Point2, distance: float) -> Point2:
    """Point ``distance`` from ``origin`` toward ``target``."""
    return origin.towards(target, distance)


def _dist_sq(a: Point2, b: Point2) -> float:
    dx = a.x - b.x
    dy = a.y - b.y
    return dx * dx + dy * dy


def _mineral_boost_point(mineral: "Unit", hatch: Point2) -> Point2:
    """Stand-off point in front of a mineral patch (toward the hatch)."""
    radius = float(getattr(mineral, "radius", 1.125) or 1.125) + WORKER_RADIUS
    return _towards(mineral.position, hatch, radius)


def _townhall_boost_point(townhall: "Unit", worker_pos: Point2) -> Point2:
    return _towards(
        townhall.position,
        worker_pos,
        TOWNHALL_RADIUS * TOWNHALL_RETURN_FACTOR,
    )


class SpeedMiningController(MiningController):
    """
    Sticky patch assignment + mineral/return speed boost.

    Compatible with ZergBuildBot ``MINE`` tags and ``_mine_anchor_pos``.
    Does not depend on ares-sc2 / cython-extensions-sc2.
    """

    WORKERS_PER_EXTRACTOR = 3
    # Keep sticky gas tags through brief observation gaps (worker inside
    # extractor / not in this frame's mine_tags) so we do not recruit a 4th.
    _GAS_MISSING_GRACE_STEPS = 8

    def __init__(self) -> None:
        # worker_tag -> mineral_tag
        self._worker_to_patch: Dict[int, int] = {}
        # mineral_tag -> set(worker_tag)
        self._patch_to_workers: Dict[int, Set[int]] = {}
        # Workers reserved for ready extractors (must not be reassigned to minerals).
        self._gas_workers: Set[int] = set()
        # Sticky tag -> consecutive steps missing from bot.workers.
        self._gas_missing_steps: Dict[int, int] = {}

    def clear(self) -> None:
        self._worker_to_patch.clear()
        self._patch_to_workers.clear()
        self._gas_workers.clear()
        self._gas_missing_steps.clear()

    async def step(self, bot: "BotAI", worker_tags: Set[int]) -> None:
        # Always include sticky gas drones even if they were filtered out of
        # mine_tags this frame (e.g. false building protection).
        want_tags = set(worker_tags) | set(self._gas_workers)
        if not want_tags:
            return
        workers = [
            u
            for u in bot.workers
            if getattr(u, "tag", None) is not None and int(u.tag) in want_tags
        ]
        if not workers and not self._gas_workers:
            return

        minerals = _local_minerals(bot)
        ready_extractors = self._ready_extractors(bot)
        # Do NOT prune sticky gas tags against mine_tags here — a gas drone can
        # briefly leave the mining role set (or observation) and must keep its
        # slot so we do not recruit a replacement (the classic 4th drone).
        # Drop gas reservation if extractors are gone.
        # When the executor owns gas, keep sticky even if the 20-range hatch
        # filter returns [] — clearing here fought force-gas every frame.
        if not ready_extractors and getattr(bot, "_executor_owns_gas", False) is not True:
            self._gas_workers.clear()
            self._gas_missing_steps.clear()

        if not minerals and not bot.townhalls and not ready_extractors:
            return

        townhalls = _iter_townhalls(bot)
        townhall = self._resolve_townhall(bot)
        if townhall is None and townhalls:
            townhall = townhalls[0]
        if townhall is None:
            return
        if not townhalls:
            townhalls = [townhall]

        patch_to_th = self._map_patches_to_bases(
            minerals, townhalls, radius=BASE_MINERAL_RADIUS
        )

        # Extractor + underlying geyser tags (SC2 often keeps geyser as order_target).
        gas_tags = (
            self._gas_order_tags(bot, ready_extractors) if ready_extractors else set()
        )

        # Drones never sit on a raid — flee before gas/mineral re-orders.
        # When TeacherExecutor owns gas, do not flee sticky / on-gas drones:
        # flee→force_gas gather thrash every frame froze income at ~22g during
        # base fights after nest (iter3–14). Mineral drones still evacuate.
        evac_pool = workers
        if getattr(bot, "_executor_owns_gas", False) is True:
            evac_pool = [
                w
                for w in workers
                if int(w.tag) not in self._gas_workers
                and not bool(getattr(w, "is_carrying_vespene", False))
                and not self._worker_targets_extractor(
                    w, ready_extractors, gas_tags=gas_tags
                )
            ]
        fled = evacuate_workers_from_enemies(bot, evac_pool)
        for wtag in fled:
            self._unassign(wtag)
            self._gas_workers.discard(wtag)
            self._gas_missing_steps.pop(wtag, None)
        mine_tags = set(worker_tags) - fled

        # Fill / trim gas FIRST so pulled drones can receive mineral patches below.
        self._fill_gas(bot, mine_tags, ready_extractors, gas_tags=gas_tags)

        mineral_workers = [
            w
            for w in workers
            if int(w.tag) not in self._gas_workers and int(w.tag) not in fled
        ]
        self._prune_assignments(mineral_workers, minerals)
        self._trim_base_surplus(mineral_workers, patch_to_th)
        self._assign_unassigned(mineral_workers, minerals, patch_to_th=patch_to_th)

        mineral_by_tag = {int(m.tag): m for m in minerals}
        open_townhall = self._townhall_with_open_mineral_slots(
            townhalls, patch_to_th
        )

        executor_owns = getattr(bot, "_executor_owns_gas", False) is True
        for worker in workers:
            wtag = int(worker.tag)
            if wtag in fled:
                continue
            if wtag in self._gas_workers:
                # TeacherExecutor force-gas owns saturation — do not rebalance
                # sticky drones between extractors (stale assigned_harvesters
                # caused 7 drones to thrash geyser↔geyser with 0 income).
                if executor_owns:
                    continue
                self._step_gas_worker(
                    bot, worker, townhall, ready_extractors, gas_tags=gas_tags
                )
            else:
                th = self._townhall_for_worker(
                    worker, mineral_by_tag, patch_to_th, townhalls, fallback=townhall
                )
                self._step_worker(
                    bot,
                    worker,
                    th,
                    mineral_by_tag,
                    ready_extractors,
                    gas_tags=gas_tags,
                    open_townhall=open_townhall,
                )

    @staticmethod
    def _ready_extractors(bot: "BotAI") -> List["Unit"]:
        extractors = bot.structures(UnitTypeId.EXTRACTOR)
        ready = getattr(extractors, "ready", extractors)
        if ready is None:
            return []
        # Explicit False only — MagicMock.exists must not count as ready.
        if getattr(ready, "exists", True) is False:
            return []
        try:
            units = list(ready)
        except TypeError:
            return []
        # Keep extractors at every owned hatch (main + natural). The old
        # spawn-only filter ignored natural gas after expand / transition.
        anchors: List[Point2] = []
        for th in _iter_townhalls(bot):
            pos = getattr(th, "position", None)
            if isinstance(pos, Point2):
                anchors.append(pos)
        if not anchors:
            fallback = _hatch_anchor(bot) or getattr(bot, "_spawn_hatchery_pos", None)
            if isinstance(fallback, Point2):
                anchors.append(fallback)
        if not anchors:
            return units
        local = []
        for ext in units:
            try:
                epos = getattr(ext, "position", None)
                if not isinstance(epos, Point2):
                    local.append(ext)
                    continue
                if any(float(epos.distance_to(a)) <= 20.0 for a in anchors):
                    local.append(ext)
            except (TypeError, ValueError):
                local.append(ext)
        return local

    def _resolve_townhall(self, bot: "BotAI") -> Optional["Unit"]:
        townhalls = _iter_townhalls(bot)
        if not townhalls:
            return None
        anchor = _hatch_anchor(bot)
        if anchor is not None:
            try:
                return min(
                    townhalls,
                    key=lambda t: float(t.position.distance_to(anchor)),
                )
            except (TypeError, ValueError, AttributeError):
                pass
            ths = getattr(bot, "townhalls", None)
            closest = getattr(ths, "closest_to", None) if ths is not None else None
            if callable(closest) and not isinstance(ths, (list, tuple)):
                try:
                    return closest(anchor)
                except (TypeError, ValueError):
                    pass
        return townhalls[0]

    @staticmethod
    def _map_patches_to_bases(
        minerals: List["Unit"],
        townhalls: List["Unit"],
        *,
        radius: float = BASE_MINERAL_RADIUS,
    ) -> Dict[int, "Unit"]:
        """Map each mineral tag to its nearest townhall within ``radius``."""
        mapping: Dict[int, "Unit"] = {}
        for mineral in minerals:
            tag = getattr(mineral, "tag", None)
            if tag is None:
                continue
            best: Optional["Unit"] = None
            best_d = float(radius) + 1.0
            for th in townhalls:
                pos = getattr(th, "position", None)
                if pos is None:
                    continue
                try:
                    d = float(mineral.distance_to(pos))
                except (TypeError, ValueError):
                    continue
                if d <= radius and d < best_d:
                    best = th
                    best_d = d
            if best is not None:
                mapping[int(tag)] = best
        return mapping

    def _base_mineral_loads(
        self, patch_to_th: Dict[int, "Unit"]
    ) -> Dict[int, int]:
        """Townhall tag → number of sticky mineral workers on its patches."""
        loads: Dict[int, int] = {}
        for wtag, mtag in self._worker_to_patch.items():
            th = patch_to_th.get(int(mtag))
            if th is None:
                continue
            th_tag = int(th.tag)
            loads[th_tag] = loads.get(th_tag, 0) + 1
        return loads

    def _trim_base_surplus(
        self,
        workers: List["Unit"],
        patch_to_th: Dict[int, "Unit"],
    ) -> None:
        """Unassign farthest workers when a base exceeds the mineral cap."""
        if not patch_to_th:
            return
        worker_by_tag = {
            int(w.tag): w for w in workers if getattr(w, "tag", None) is not None
        }
        loads = self._base_mineral_loads(patch_to_th)
        for th_tag, count in list(loads.items()):
            overflow = count - MAX_MINERAL_WORKERS_PER_BASE
            if overflow <= 0:
                continue
            assigned: List[Tuple[int, int, "Unit"]] = []
            for wtag, mtag in self._worker_to_patch.items():
                th = patch_to_th.get(int(mtag))
                if th is None or int(th.tag) != th_tag:
                    continue
                worker = worker_by_tag.get(wtag)
                if worker is None:
                    continue
                assigned.append((wtag, int(mtag), th))
            assigned.sort(
                key=lambda row: -float(
                    worker_by_tag[row[0]].distance_to(row[2].position)
                )
            )
            for wtag, _mtag, _th in assigned[:overflow]:
                self._unassign(wtag)

    def _townhall_for_worker(
        self,
        worker: "Unit",
        mineral_by_tag: Dict[int, "Unit"],
        patch_to_th: Dict[int, "Unit"],
        townhalls: List["Unit"],
        *,
        fallback: "Unit",
    ) -> "Unit":
        """Townhall for boost/return: assigned base, else nearest hatch."""
        mtag = self._worker_to_patch.get(int(worker.tag))
        if mtag is not None:
            th = patch_to_th.get(int(mtag))
            if th is not None:
                return th
        if not townhalls:
            return fallback
        try:
            return min(townhalls, key=lambda t: worker.distance_to(t.position))
        except (TypeError, ValueError):
            return fallback

    def _townhall_with_open_mineral_slots(
        self,
        townhalls: List["Unit"],
        patch_to_th: Dict[int, "Unit"],
    ) -> Optional["Unit"]:
        """Nearest hatch (by list order) that still has mineral-drone capacity."""
        loads = self._base_mineral_loads(patch_to_th)
        for th in townhalls:
            tag = getattr(th, "tag", None)
            if tag is None:
                continue
            if loads.get(int(tag), 0) < MAX_MINERAL_WORKERS_PER_BASE:
                return th
        return None

    def _prune_assignments(self, workers: List["Unit"], minerals: List["Unit"]) -> None:
        live_workers = {int(w.tag) for w in workers}
        live_minerals = {int(m.tag) for m in minerals}
        for wtag in list(self._worker_to_patch.keys()):
            mtag = self._worker_to_patch[wtag]
            if wtag not in live_workers or mtag not in live_minerals:
                self._unassign(wtag)

    def _unassign(self, worker_tag: int) -> None:
        mtag = self._worker_to_patch.pop(worker_tag, None)
        if mtag is None:
            return
        bucket = self._patch_to_workers.get(mtag)
        if bucket is not None:
            bucket.discard(worker_tag)
            if not bucket:
                self._patch_to_workers.pop(mtag, None)

    def _assign_unassigned(
        self,
        workers: List["Unit"],
        minerals: List["Unit"],
        *,
        patch_to_th: Optional[Dict[int, "Unit"]] = None,
    ) -> None:
        if not minerals:
            return
        mapping = patch_to_th or {}
        for worker in workers:
            wtag = int(worker.tag)
            if wtag in self._worker_to_patch or wtag in self._gas_workers:
                continue
            patch = self._pick_patch_for_worker(
                worker, minerals, patch_to_th=mapping
            )
            if patch is None:
                continue
            mtag = int(patch.tag)
            self._worker_to_patch[wtag] = mtag
            self._patch_to_workers.setdefault(mtag, set()).add(wtag)

    def _pick_patch_for_worker(
        self,
        worker: "Unit",
        minerals: List["Unit"],
        *,
        patch_to_th: Optional[Dict[int, "Unit"]] = None,
    ) -> Optional["Unit"]:
        """
        Prefer under-saturated patches on bases below the 16-drone mineral cap.

        Never overfill a base when another hatch still has open patch slots —
        that was stacking everyone on the main.
        """
        mapping = patch_to_th or {}
        base_loads = self._base_mineral_loads(mapping) if mapping else {}

        def load(m: "Unit") -> int:
            return len(self._patch_to_workers.get(int(m.tag), ()))

        def base_open(m: "Unit") -> bool:
            th = mapping.get(int(m.tag))
            if th is None:
                # Unmapped patch (no nearby hatch): only use as last resort.
                return not mapping
            return base_loads.get(int(th.tag), 0) < MAX_MINERAL_WORKERS_PER_BASE

        under = [
            m
            for m in minerals
            if load(m) < MAX_WORKERS_PER_PATCH and base_open(m)
        ]
        if not under:
            return None
        empties = [m for m in under if load(m) == 0]
        pool = empties if empties else under
        return min(pool, key=lambda m: worker.distance_to(m.position))

    def _step_worker(
        self,
        bot: "BotAI",
        worker: "Unit",
        townhall: "Unit",
        mineral_by_tag: Dict[int, "Unit"],
        extractors: Optional[List["Unit"]] = None,
        gas_tags: Optional[Set[int]] = None,
        open_townhall: Optional["Unit"] = None,
    ) -> None:
        # Never cancel an in-flight structure build with gather/boost orders.
        if _worker_is_building(worker):
            return

        orders = getattr(worker, "orders", None) or []
        n_orders = len(orders)

        wtag = int(worker.tag)
        mtag = self._worker_to_patch.get(wtag)
        mineral = mineral_by_tag.get(mtag) if mtag is not None else None

        carrying = bool(
            getattr(worker, "is_carrying_minerals", False)
            or getattr(worker, "is_carrying_vespene", False)
        )
        returning = bool(getattr(worker, "is_returning", False)) or carrying

        # Finish delivery first — never interrupt a gas pull with mineral gather
        # (that oscillates hatch ↔ minerals until cargo drops).
        if returning and n_orders < 2:
            self._boost_return(bot, worker, townhall)
            return

        # Steal non-reserved drones off extractors even if they still show a
        # multi-order queue from a previous frame (obs not updated yet).
        # When TeacherExecutor owns gas: sticky workers are skipped above.
        # Non-sticky on gas are only pulled off when SC2 already shows *over*
        # quota (the classic 4th). Under-cap non-sticky stays put so force-gas
        # can sticky-sync without mineral↔gas thrash (iter3–14 flat 22g).
        extractors = extractors or []
        if extractors and self._worker_targets_extractor(
            worker, extractors, gas_tags=gas_tags
        ):
            if getattr(bot, "_executor_owns_gas", False) is True:
                quota = _gas_worker_quota(bot)
                assigned = self._assigned_harvester_count(extractors)
                if assigned <= max(0, int(quota)):
                    return
            minerals = list(mineral_by_tag.values()) or _local_minerals(bot)
            self._redirect_off_gas(bot, worker, minerals, townhall)
            return

        if mineral is None:
            # No sticky patch under the soft 16/base cap. Never spam move(hatch)
            # every frame — that looked like drones "running around doing
            # nothing" (user observation). Soft-overfill the nearest patch
            # instead so surplus workers still mine.
            if returning:
                return
            minerals = list(mineral_by_tag.values()) or _local_minerals(bot)
            if minerals:
                dest = min(minerals, key=lambda m: worker.distance_to(m))
                bot.do(worker.gather(dest))
            elif open_townhall is not None:
                # No patches visible — only walk if far from the hatch.
                try:
                    if float(worker.distance_to(open_townhall)) > 4.0:
                        bot.do(worker.move(open_townhall.position))
                except (TypeError, ValueError):
                    pass
            return

        # Already speed-mining the *correct* sticky patch — leave the queue.
        # If sticky was remapped to another base, fall through and re-issue
        # (otherwise surplus drones keep chewing the main forever).
        if n_orders >= 2:
            targets = _all_order_target_tags(worker)
            if int(mineral.tag) in targets:
                return

        if not returning:
            self._boost_gather(bot, worker, mineral, townhall)
            return

        if worker.is_idle:
            bot.do(worker.gather(mineral))

    @staticmethod
    def _extractor_tags(extractors: List["Unit"]) -> Set[int]:
        return {int(e.tag) for e in extractors}

    @classmethod
    def _gas_order_tags(
        cls, bot: "BotAI", extractors: List["Unit"]
    ) -> Set[int]:
        """
        Tags that mean \"this worker is on gas\": extractor buildings and the
        underlying vespene geyser (SC2 often keeps the geyser as order_target).
        """
        tags = cls._extractor_tags(extractors)
        raw_geysers = getattr(bot, "vespene_geyser", None)
        if raw_geysers is None:
            return tags
        try:
            geysers = list(raw_geysers)
        except TypeError:
            return tags
        for geyser in geysers:
            gtag = getattr(geyser, "tag", None)
            if not isinstance(gtag, int):
                continue
            try:
                for ext in extractors:
                    if float(geyser.distance_to(ext)) <= 1.5:
                        tags.add(int(gtag))
                        break
            except (TypeError, ValueError):
                continue
        return tags

    @classmethod
    def _worker_targets_extractor(
        cls,
        worker: "Unit",
        extractors: List["Unit"],
        gas_tags: Optional[Set[int]] = None,
    ) -> bool:
        if not extractors:
            return False
        tags = gas_tags if gas_tags is not None else cls._extractor_tags(extractors)
        # Full queue: move + queued gather still counts as "on gas".
        if _all_order_target_tags(worker) & tags:
            return True
        # Fallback: gathering while standing on the extractor footprint.
        # Covers frames where order_target is a Point2 / lagging after boost.
        if getattr(worker, "is_gathering", False) is True:
            for ext in extractors:
                try:
                    if float(worker.distance_to(ext)) <= 2.5:
                        return True
                except (TypeError, ValueError):
                    continue
        return False

    @staticmethod
    def _worker_has_cargo(worker: "Unit") -> bool:
        return bool(
            getattr(worker, "is_carrying_minerals", False)
            or getattr(worker, "is_carrying_vespene", False)
            or getattr(worker, "is_returning", False)
        )

    @staticmethod
    def _pull_worker_to_minerals(bot: "BotAI", worker: "Unit", minerals: List["Unit"]) -> None:
        """Hard-clear gas orders (stop) then send to minerals — kills queued gather."""
        if not minerals:
            return
        stop = getattr(worker, "stop", None)
        if callable(stop):
            try:
                bot.do(stop())
            except Exception:
                pass
        nearest = min(minerals, key=lambda m: worker.distance_to(m))
        bot.do(worker.gather(nearest))

    def _redirect_off_gas(
        self,
        bot: "BotAI",
        worker: "Unit",
        minerals: List["Unit"],
        townhall: "Unit",
    ) -> None:
        """
        Leave the gas cycle without thrashing.

        Cargo must be delivered first — stop+mineral-gather on a full drone
        fights the return boost every frame (hatch ↔ minerals zigzag).
        """
        if self._worker_has_cargo(worker):
            orders = getattr(worker, "orders", None) or []
            if len(orders) < 2:
                self._boost_return(bot, worker, townhall)
            return
        self._pull_worker_to_minerals(bot, worker, minerals)

    @staticmethod
    def _assigned_harvester_count(extractors: List["Unit"]) -> int:
        total = 0
        for ext in extractors:
            try:
                total += int(getattr(ext, "assigned_harvesters", 0) or 0)
            except (TypeError, ValueError):
                continue
        return total

    @staticmethod
    def _extractor_assigned(ext: "Unit") -> int:
        try:
            return int(getattr(ext, "assigned_harvesters", 0) or 0)
        except (TypeError, ValueError):
            return 0

    def _pick_gas_extractor(
        self,
        worker: "Unit",
        extractors: List["Unit"],
    ) -> Optional["Unit"]:
        """
        Prefer the emptiest extractor under the 3-worker hard cap.

        Avoids dumping the whole 6-worker dual-gas quota onto the nearest
        geyser while the second sits idle.
        """
        if not extractors:
            return None
        under = [
            e
            for e in extractors
            if self._extractor_assigned(e) < self.WORKERS_PER_EXTRACTOR
        ]
        pool = under or extractors
        return min(
            pool,
            key=lambda e: (self._extractor_assigned(e), worker.distance_to(e)),
        )

    def _step_gas_worker(
        self,
        bot: "BotAI",
        worker: "Unit",
        townhall: "Unit",
        extractors: List["Unit"],
        gas_tags: Optional[Set[int]] = None,
    ) -> None:
        """Keep sticky gas workers on extractors / returning vespene."""
        if _worker_is_building(worker):
            return
        if not extractors:
            self._gas_workers.discard(int(worker.tag))
            return

        tags = gas_tags if gas_tags is not None else self._gas_order_tags(bot, extractors)
        carrying = bool(getattr(worker, "is_carrying_vespene", False))
        orders = getattr(worker, "orders", None) or []
        if carrying or getattr(worker, "is_returning", False):
            if len(orders) < 2:
                self._boost_return(bot, worker, townhall)
            return

        if self._worker_targets_extractor(worker, extractors, gas_tags=tags):
            # Already on an extractor — yank if that one is over-full and
            # another has a vacancy (6-into-1 thrash).
            target_tag = _order_target_tag(worker)
            overfull = None
            for ext in extractors:
                if int(getattr(ext, "tag", -1)) == target_tag:
                    if self._extractor_assigned(ext) > self.WORKERS_PER_EXTRACTOR:
                        overfull = ext
                    break
            if overfull is None:
                return
            alt = self._pick_gas_extractor(worker, extractors)
            if alt is None or int(getattr(alt, "tag", -1)) == int(
                getattr(overfull, "tag", -2)
            ):
                return
            if self._extractor_assigned(alt) >= self.WORKERS_PER_EXTRACTOR:
                return
            bot.do(worker.gather(alt))
            return

        # Sticky set is the only authority — never gather if this tag is not
        # reserved. Stale assigned_harvesters must not strand sticky drones on
        # minerals (iter4: flat 22g with nest up). Cap by visible peers on the
        # chosen extractor instead of trusting SC2's assigned count alone.
        if int(worker.tag) not in self._gas_workers:
            return
        quota = _gas_worker_quota(bot)
        per_ext_cap = self.WORKERS_PER_EXTRACTOR * max(1, len(extractors))
        cap = min(quota, per_ext_cap) if quota > 0 else 0
        if cap <= 0:
            return

        target = self._pick_gas_extractor(worker, extractors)
        if target is None:
            return
        peers_on_target = 0
        try:
            others = list(bot.workers or [])
        except TypeError:
            others = []
        for other in others:
            ot = getattr(other, "tag", None)
            if ot is None or int(ot) == int(worker.tag):
                continue
            if int(ot) not in self._gas_workers:
                continue
            if self._worker_targets_extractor(other, [target], gas_tags=tags):
                peers_on_target += 1
        if peers_on_target >= self.WORKERS_PER_EXTRACTOR:
            return
        bot.do(worker.gather(target))

    def _boost_return(self, bot: "BotAI", worker: "Unit", townhall: "Unit") -> None:
        target = _townhall_boost_point(townhall, worker.position)
        dist_sq = _dist_sq(worker.position, target)
        if BOOST_DIST_SQ_MIN < dist_sq < BOOST_DIST_SQ_MAX:
            bot.do(worker.move(target))
            bot.do(worker(AbilityId.SMART, townhall, queue=True))
        elif not getattr(worker, "is_returning", False):
            bot.do(worker(AbilityId.SMART, townhall))

    def _boost_gather(
        self,
        bot: "BotAI",
        worker: "Unit",
        mineral: "Unit",
        townhall: "Unit",
    ) -> None:
        boost_pos = _mineral_boost_point(mineral, townhall.position)
        dist_sq = _dist_sq(worker.position, boost_pos)
        if worker.is_idle or (BOOST_DIST_SQ_MIN < dist_sq < BOOST_DIST_SQ_MAX):
            bot.do(worker.move(boost_pos))
            bot.do(worker(AbilityId.SMART, mineral, queue=True))
        elif dist_sq > BOOST_DIST_SQ_MAX and getattr(worker, "is_gathering", False):
            bot.do(worker.move(boost_pos))
        elif worker.order_target != mineral.tag and not getattr(
            worker, "is_carrying_resource", False
        ):
            bot.do(worker.gather(mineral))

    def _fill_gas(
        self,
        bot: "BotAI",
        worker_tags: Set[int],
        extractors: List["Unit"],
        gas_tags: Optional[Set[int]] = None,
    ) -> None:
        """
        Sticky gas slots: at most ``min(quota, 3 * ready_extractors)``.

        Sticky tags survive brief observation gaps (drone inside extractor).
        New recruits are blocked while any sticky slot is missing — that gap
        was recruiting a 4th while the original drone was still on gas.
        """
        quota = _gas_worker_quota(bot)
        # TeacherExecutor force-fills gas every frame (GAS_SCENARIOS.md — sole
        # recruiter while _executor_owns_gas). Intervening here causes
        # sticky/assigned thrash that froze income at 14–30g (iter3–7).
        # ``is True`` — MagicMock bots must not trip this branch in unit tests.
        if getattr(bot, "_executor_owns_gas", False) is True:
            if quota <= 0:
                # Still honor explicit pull-off (Metabolic Boost bank).
                tags = gas_tags if gas_tags is not None else self._gas_order_tags(
                    bot, extractors
                )
                minerals = _local_minerals(bot)
                townhalls = _iter_townhalls(bot)
                townhall = townhalls[0] if townhalls else None
                live = {
                    int(w.tag): w
                    for w in bot.workers
                    if getattr(w, "tag", None) is not None
                    and not _worker_is_building(w)
                }

                def in_gas_cycle(worker: "Unit") -> bool:
                    return self._worker_targets_extractor(
                        worker, extractors, gas_tags=tags
                    ) or bool(getattr(worker, "is_carrying_vespene", False))

                for w in list(live.values()):
                    if in_gas_cycle(w):
                        if townhall is not None:
                            self._redirect_off_gas(bot, w, minerals, townhall)
                self._gas_workers.clear()
                self._gas_missing_steps.clear()
            return

        tags = gas_tags if gas_tags is not None else self._gas_order_tags(bot, extractors)
        minerals = _local_minerals(bot)
        townhalls = _iter_townhalls(bot)
        townhall = townhalls[0] if townhalls else None
        live = {
            int(w.tag): w
            for w in bot.workers
            if getattr(w, "tag", None) is not None and not _worker_is_building(w)
        }

        def on_gas(worker: "Unit") -> bool:
            return self._worker_targets_extractor(worker, extractors, gas_tags=tags)

        def in_gas_cycle(worker: "Unit") -> bool:
            return on_gas(worker) or bool(getattr(worker, "is_carrying_vespene", False))

        def dist_key(wtag: int) -> float:
            w = live.get(wtag)
            if w is None or not extractors:
                return 0.0
            return min(w.distance_to(e) for e in extractors)

        def release(worker: "Unit") -> None:
            if townhall is not None:
                self._redirect_off_gas(bot, worker, minerals, townhall)
            elif not self._worker_has_cargo(worker):
                self._pull_worker_to_minerals(bot, worker, minerals)

        if quota <= 0 or not extractors:
            for w in list(live.values()):
                if in_gas_cycle(w):
                    release(w)
            self._gas_workers.clear()
            self._gas_missing_steps.clear()
            return

        # Cap sticky slots at 3 per ready extractor (quota may request 6 later).
        per_ext_cap = self.WORKERS_PER_EXTRACTOR * max(1, len(extractors))
        target = max(0, min(int(quota), per_ext_cap))
        assigned = self._assigned_harvester_count(extractors)
        # Visible workers actually in the gas cycle right now. After a quota-0
        # pull / raid flee, SC2 can keep a stale ``assigned_harvesters`` count
        # while nobody is mining — that used to block recruit forever and
        # freeze the vespene bank (teacher-matrix: flat 22g/76g for minutes).
        actual_on_gas = sum(1 for w in live.values() if in_gas_cycle(w))

        # Update missing-step counters. A drone inside an extractor disappears
        # from bot.workers for many frames while SC2 still counts it in
        # assigned_harvesters — never drop that sticky tag while the extractor
        # is still full, or we recruit a 4th and yank the original to minerals.
        # Exception: if NO visible worker is in the gas cycle, the assigned
        # count is stale — drop ghosts after grace so recruit can restart
        # (iter4: sticky ghosts + assigned=3 blocked gas at 22 forever).
        for wtag in list(self._gas_workers):
            if wtag in live:
                self._gas_missing_steps.pop(wtag, None)
                continue
            missing = int(self._gas_missing_steps.get(wtag, 0)) + 1
            self._gas_missing_steps[wtag] = missing
            assigned_ok = assigned < target or actual_on_gas == 0
            if missing >= self._GAS_MISSING_GRACE_STEPS and assigned_ok:
                self._gas_workers.discard(wtag)
                self._gas_missing_steps.pop(wtag, None)

        missing_slots = {
            t for t in self._gas_workers if t not in live
        }
        # All sticky tags are ghosts and nobody is mining → hard reset.
        if (
            self._gas_workers
            and missing_slots == set(self._gas_workers)
            and actual_on_gas == 0
        ):
            self._gas_workers.clear()
            self._gas_missing_steps.clear()
            missing_slots = set()

        gas_stalled = (
            len(self._gas_workers) == 0
            and actual_on_gas == 0
            and target > 0
        )
        effective_assigned = 0 if gas_stalled else assigned

        # Shrink sticky set first if over quota.
        # Prefer dropping empty drones (cargo finishes delivery off-gas without
        # thrashing); keep missing slots until grace.
        if len(self._gas_workers) > target:
            ordered = sorted(
                self._gas_workers,
                key=lambda t: (
                    0 if t in missing_slots else 1,
                    0
                    if (live.get(t) is not None and self._worker_has_cargo(live[t]))
                    else 1,
                    -dist_key(t),
                    t,
                ),
            )
            for wtag in ordered[target:]:
                self._gas_workers.discard(wtag)
                self._gas_missing_steps.pop(wtag, None)
                w = live.get(wtag)
                if w is not None:
                    release(w)

        # Adopt / recruit only when sticky is short, no missing grace tags, and
        # SC2 itself reports a vacancy (blocks the classic 4th-drone thrash).
        # ``gas_stalled`` ignores stale assigned counts so income can restart.
        can_recruit = (
            len(self._gas_workers) < target
            and not missing_slots
            and effective_assigned < target
        )

        if can_recruit:
            on_gas_tags = sorted(
                (
                    int(w.tag)
                    for w in live.values()
                    if in_gas_cycle(w) and int(w.tag) not in self._gas_workers
                ),
                key=lambda t: (dist_key(t), t),
            )
            for wtag in on_gas_tags:
                if len(self._gas_workers) >= target:
                    break
                self._gas_workers.add(wtag)
                self._gas_missing_steps.pop(wtag, None)

        if can_recruit and len(self._gas_workers) < target:
            # Prefer empty drones; fall back to mineral carriers so a fully
            # saturated mineral line cannot starve gas forever.
            def candidacy(w: "Unit") -> Optional[tuple]:
                if int(w.tag) not in worker_tags:
                    return None
                if int(w.tag) in self._gas_workers or in_gas_cycle(w):
                    return None
                carrying = bool(getattr(w, "is_carrying_minerals", False))
                mtag = self._worker_to_patch.get(int(w.tag))
                load = (
                    len(self._patch_to_workers.get(mtag, ()))
                    if mtag is not None
                    else 0
                )
                return (1 if carrying else 0, -load, w.distance_to(extractors[0]), int(w.tag))

            ranked = sorted(
                ((key, w) for w in live.values() if (key := candidacy(w)) is not None),
                key=lambda pair: pair[0],
            )
            for _, w in ranked:
                if len(self._gas_workers) >= target:
                    break
                self._gas_workers.add(int(w.tag))
                self._gas_missing_steps.pop(int(w.tag), None)

        for wtag in self._gas_workers:
            if wtag in live:
                self._unassign(wtag)

        # Rogues: anyone in the gas cycle outside sticky set.
        for w in list(live.values()):
            wtag = int(w.tag)
            if wtag in self._gas_workers:
                continue
            if in_gas_cycle(w):
                release(w)

        # Issue gather for sticky workers not yet on gas. Count only workers
        # that are actually in the gas cycle (or missing inside the extractor)
        # — never trust stale assigned_harvesters as "reserved" or gathers
        # never fire (iter4: sticky live on minerals + assigned=3 → 22g forever).
        reserved_slots = actual_on_gas + len(missing_slots)
        for wtag in list(self._gas_workers):
            w = live.get(wtag)
            if w is None:
                continue
            if getattr(w, "is_carrying_vespene", False):
                continue
            if on_gas(w):
                continue
            if reserved_slots >= target:
                break
            dest = self._pick_gas_extractor(w, extractors)
            if dest is None:
                break
            peers = sum(
                1
                for ow in live.values()
                if int(ow.tag) in self._gas_workers
                and int(ow.tag) != wtag
                and self._worker_targets_extractor(ow, [dest], gas_tags=tags)
            )
            if peers >= self.WORKERS_PER_EXTRACTOR:
                continue
            bot.do(w.gather(dest))
            reserved_slots += 1
