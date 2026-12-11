"""Apply teacher Commands on a python-sc2 BotAI (heuristic placement / train)."""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from loguru import logger
from sc2.ids.ability_id import AbilityId
from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2
from sc2.unit_command import UnitCommand

from src.agent.commands import INJECT_ENERGY_COST, Command, CommandType
from src.runtime.mining_controller import (
    MiningController,
    _iter_enemy_hostiles,
    _worker_is_building,
    evacuate_workers_from_enemies,
    worker_under_threat,
)
from src.runtime.speed_mining_controller import SpeedMiningController
from src.runtime.stub_combat_controller import (
    StubCombatController,
    _centroid,
    list_enemy_siege_tanks,
    tank_army_centroid,
    tank_vision_ol_posts,
)
from src.teacher.gas_policy import WORKERS_PER_EXTRACTOR, gas_worker_cap
from src.teacher.scout import (
    NATURAL_CHECK_INTERVAL_LOOPS,
    NATURAL_PERCH_MIN_DIST,
    natural_perch_or_fallback,
    overlord_evade_ground_aa,
    overseer_army_follow_point,
    plan_overlord_scouting,
)

# Extractors within this of an owned hatch (main or natural).
_LOCAL_GEYSER_MAX_DIST = 15.0
# Up to 2 geysers × 4 bases — depleted main gas must not freeze Roach production.
_MAX_EXTRACTORS = 8
# 3 workers × max extractors.
_MAX_GAS_WORKERS = 24
# Bleed unused gas bank: pull drones to minerals until the bank drains.
# 1000 was too late — Roach mid-game idled past 1k gas on minerals-starved mains.
_GAS_BLEED_START = 500
_GAS_BLEED_STOP = 200
# Pool / tech: ring around the hatch, clear of mineral AND gas drone paths.
# (Older "pool between hatch and gas" placement choked gas income.)
_POOL_PERIMETER_RADIUS = 6.0
_PERIMETER_RADIUS = 8.0
_PERIMETER_MIN_HATCH_DIST = 5.5
# Half-width of hatch↔mineral / hatch↔gas corridors buildings must not occupy.
# 3×3 footprints (~1.5 radius) plus drone pathing — keep income lines open.
_MINERAL_PATH_CLEARANCE = 3.0
_GAS_PATH_CLEARANCE = 3.0
# Creep-ring offsets for nest/warren/echamber (around pool + hatch).
# Every candidate is filtered by ``blocks_base_worker_paths`` — never between
# Hatch↔minerals or Hatch↔gas. Wider ring so a crowded main still finds a cell
# (season-2 `chat_nest_placement_fail` after path filter tightened).
_NEST_WARREN_POOL_OFFSETS: Tuple[Tuple[int, int], ...] = (
    (4, 0),
    (-4, 0),
    (0, 4),
    (0, -4),
    (4, 4),
    (4, -4),
    (-4, 4),
    (-4, -4),
    (5, 2),
    (-5, 2),
    (5, -2),
    (-5, -2),
    (2, 5),
    (2, -5),
    (-2, 5),
    (-2, -5),
    (6, 0),
    (-6, 0),
    (0, 6),
    (0, -6),
    (6, 3),
    (-6, 3),
    (6, -3),
    (-6, -3),
    (3, 6),
    (-3, 6),
    (3, -6),
    (-3, -6),
    (7, 0),
    (-7, 0),
    (0, 7),
    (0, -7),
    (5, 5),
    (5, -5),
    (-5, 5),
    (-5, -5),
)
# Retry if a build order never produced a pending structure (cancelled).
# 32 (~1.4s) was too short — nest drones still walking lost the lock, a second
# order thrashed, and BANELINGNEST never finished (iter21–22: 2k gas, 0 nest).
_BUILD_ORDER_GRACE_LOOPS = 112  # ~5s @ Faster
# Skip expand sites with hostiles this close (blocked / contested natural).
_EXPAND_THREAT_RADIUS = 12.0
# Enemy townhall within this of an expansion site → site is taken (stop trying).
_EXPAND_OCCUPIED_RADIUS = 12.0
# Remember a failed / army-contested expand site briefly, then retry.
_EXPAND_BLACKLIST_LOOPS = 224  # ~10s @ Faster — keep trying other / same sites

# Built at most once (until destroyed). Extractors / hatcheries may repeat.
_ONCE_STRUCTURES: Set[UnitTypeId] = {
    UnitTypeId.SPAWNINGPOOL,
    UnitTypeId.ROACHWARREN,
    UnitTypeId.LAIR,
    UnitTypeId.EVOLUTIONCHAMBER,
    UnitTypeId.HYDRALISKDEN,
    UnitTypeId.SPIRE,
    UnitTypeId.GREATERSPIRE,
    UnitTypeId.ULTRALISKCAVERN,
    UnitTypeId.BANELINGNEST,
    UnitTypeId.INFESTATIONPIT,
    UnitTypeId.NYDUSNETWORK,
    UnitTypeId.LURKERDENMP,
}

# Move/attack baseline — anything else on a Zergling with a ready nest is morph.
_BASIC_ABILITY_IDS: Set[int] = {0, 1, 4, 16, 17, 18, 23}
# ~20s Baneling morph @ Faster (22.4 loops/s).
_BANELING_MORPH_LATCH_LOOPS = 448
_BANELING_MORPH_ABILITY_FALLBACKS: Set[int] = {
    int(AbilityId.MORPHTOBANELING_BANELING.value),
    int(AbilityId.MORPHZERGLINGTOBANELING_BANELING.value),
}


class _RawAbilityId:
    """Duck-typed AbilityId so UnitCommand can carry live patch ids (e.g. 4119)."""

    __slots__ = ("value", "name")

    def __init__(self, value: int, name: str = "MORPH_BANELING") -> None:
        self.value = int(value)
        self.name = str(name)

    def __hash__(self) -> int:
        return hash(self.value)

    def __eq__(self, other: object) -> bool:
        try:
            return int(getattr(other, "value", other)) == self.value
        except (TypeError, ValueError):
            return False

    def __repr__(self) -> str:
        return f"RawAbilityId({self.value})"


class TeacherExecutor:
    """Stateful standing directives + one-shot macro actuation."""

    def __init__(self, mining: Optional[MiningController] = None) -> None:
        # SpeedMining for minerals; gas saturation owned by force_gas
        # (``bot._executor_owns_gas``).
        self.mining: MiningController = (
            mining if mining is not None else SpeedMiningController()
        )
        self.combat = StubCombatController()
        self._standing_combat: Optional[Command] = None
        # Last ATTACK the strategy issued — kept alive during an all-in.
        self._last_attack_cmd: Optional[Command] = None
        self._gas_worker_quota: int = 0
        self._mine_anchor: Optional[Point2] = None
        # structure type name -> game_loop when we last issued a build order
        self._build_issued_at: Dict[str, int] = {}
        # Workers that must not receive mining orders (same-frame + in-flight builders).
        self._protected_worker_tags: Set[int] = set()
        # Overlord scout roles (sticky tags by spawn order / lowest tags first).
        self._ol_natural_tag: Optional[int] = None
        self._ol_proxy_tag: Optional[int] = None
        self._ol_flank_tags: List[Optional[int]] = [None, None]
        # Natural peek state when perch has no high-ground vision.
        self._natural_checking: bool = False
        self._natural_check_next_loop: int = 0
        self._natural_peek_start_loop: int = -1
        self._proxy_wp_idx: int = 0
        # Backward-compat alias used by older tests.
        self._scout_overlord_tag: Optional[int] = None
        # Contested / unreachable expand sites → try another hatch location.
        self._expand_blacklist: Dict[Tuple[int, int], int] = {}
        # Throttle "No placement for NEST/WARREN" warnings (per structure name).
        self._last_placement_warn_loop: Dict[str, int] = {}
        # Debounce BO-block / stall lines mirrored to intent chat (no console flood).
        self._intent_warn_last_loop: Dict[str, int] = {}
        # Do not run can_place/find_placement every frame — 12 awaits/step
        # soft-locked games to ~30min (iter28).
        self._last_placement_try_loop: Dict[str, int] = {}
        # Gas bank bleed: quota forced to 0 while vespene is huge.
        self._gas_bleed_active: bool = False
        # Baneling morph: live SC2 ability ids drift from burnysc2 enums
        # (Power replay: available raw 4119, enum MORPHTOBANELING=4121 stale).
        self._baneling_morph_ability_id: Optional[int] = None
        # tag -> game_loop when combat may order the ling again (~morph time).
        self._baneling_morph_until: Dict[int, int] = {}

    # Arrive / abort thresholds for the natural peek (game loops @ Faster ≈ 22.4/s).
    _NATURAL_PEEK_ARRIVE_DIST = 5.5
    # Perch → peek radius is up to ~13 tiles at ~0.9 tiles / 16 loops.
    _NATURAL_PEEK_MAX_LOOPS = 320  # ~14s — leave even if never "arrived"
    _NATURAL_STUCK_ON_EXPAND_DIST = NATURAL_PERCH_MIN_DIST - 1.0

    async def apply(
        self,
        bot: Any,
        macro: Optional[Command],
        standing: list,
    ) -> None:
        # Reset each frame so a missing MINE_GAS standing directive clears gas
        # (sticky quota previously left 3 drones on extractors forever).
        # Same for ATTACK/DEFEND: after ling → roach transition the attack goal
        # drops until 8 Roaches + Glial — leftover Lings must not keep diving
        # on a stale ATTACK standing order.
        #
        # Exception — a committed all-in. The attack goal is gated on a unit
        # count (``ready: ROACH: 8``); the first Roaches lost at the enemy
        # base used to drop the goal, clear ATTACK and walk the whole army
        # home mid-siege. While the combat controller reports an active
        # all-in the last ATTACK stays latched; it ends only when the army is
        # dead / truly hopeless (controller) or the strategy issues DEFEND.
        self._gas_worker_quota = 0
        self._standing_combat = None
        standing_inject = False
        for cmd in standing:
            if cmd.command_type in (CommandType.ATTACK, CommandType.DEFEND):
                self._standing_combat = cmd
                if cmd.command_type == CommandType.ATTACK:
                    self._last_attack_cmd = cmd
            elif cmd.command_type == CommandType.MINE:
                self._mine_anchor = cmd.target_pos
            elif cmd.command_type == CommandType.MINE_GAS:
                # Cap at 3 × ready extractors (strategy may request 6/12 early).
                n = int(cmd.worker_count or 0)
                n_ext = self._ready_extractor_count(bot)
                per_ext_cap = 3 * max(1, n_ext) if n_ext > 0 else 3
                self._gas_worker_quota = (
                    max(0, min(n, per_ext_cap, _MAX_GAS_WORKERS)) if n > 0 else 0
                )
            elif cmd.command_type == CommandType.INJECT:
                standing_inject = True

        if (
            self._standing_combat is None
            and self._last_attack_cmd is not None
            and getattr(self.combat, "all_in_active", False) is True
        ):
            self._standing_combat = self._last_attack_cmd

        # Unused gas bank: pull gas drones to minerals until ≤200 — but never
        # while minerals are stranded (>500). Bleeding then starves Roach
        # spends and leaves a 1k+ mineral bank with empty extractors.
        vespene = int(getattr(bot, "vespene", 0) or 0)
        minerals = int(getattr(bot, "minerals", 0) or 0)
        from src.teacher.economy_planner import _DUAL_GAS_MINERALS, _HATCHERY_MINERALS

        # Bane rush: never bleed gas until Centrifugal Hooks is done — the
        # bank funds Lair → Hooks (L40). Roach paths still bleed at >500.
        strategy = str(getattr(bot, "_teacher_strategy", "") or "")
        hooks_done = False
        try:
            from sc2.ids.upgrade_id import UpgradeId

            ups = getattr(getattr(bot, "state", None), "upgrades", None) or set()
            hooks_done = UpgradeId.CENTRIFICALHOOKS in ups
        except Exception:
            hooks_done = False
        bane_save_gas = strategy == "bane_transition" and not hooks_done
        if bane_save_gas:
            self._gas_bleed_active = False
        elif minerals > int(_DUAL_GAS_MINERALS):
            self._gas_bleed_active = False
        elif vespene > _GAS_BLEED_START:
            self._gas_bleed_active = True
        elif vespene <= _GAS_BLEED_STOP:
            self._gas_bleed_active = False
        if self._gas_bleed_active:
            self._gas_worker_quota = 0

        # Long-distance (E2–E4): only when the local line is oversat / empty /
        # fading — never solely because minerals < Hatch cost (that used to
        # open the distant assign pool while the main still had free seats).
        # Expand remains #1 via planner once bank ≥ Hatch (E3); LD is the bridge.
        from src.runtime.mining_controller import mining_line_status

        needs_ld, needs_replace = mining_line_status(bot)
        bot._needs_long_distance = bool(needs_ld)
        bot._needs_base_replace = bool(needs_replace)
        bot._allow_long_distance_mining = bool(needs_ld or needs_replace)

        # Hard gate: recompute from live townhalls (ignore speculative flags).
        # Planner standing can be correct while sticky speed-mining still fills.
        from src.teacher.bo_phase import (
            executor_blocks_tech_pre_expand,
            executor_blocks_warren_pre_saturate,
        )

        if executor_blocks_tech_pre_expand(bot):
            self._gas_worker_quota = 0
        elif executor_blocks_warren_pre_saturate(bot):
            # Saturate may keep ≤3 on the opening extractor — never more.
            self._gas_worker_quota = min(int(self._gas_worker_quota or 0), 3)

        bot._gas_worker_quota = self._gas_worker_quota
        # Executor owns gas saturation — speed-mining must not yank/recruit.
        bot._executor_owns_gas = True
        if self._mine_anchor is not None:
            bot._mine_anchor_pos = self._mine_anchor

        self._sync_build_issued(bot)
        # Preserve in-flight builders before macro; add newly issued tags after.
        self._protected_worker_tags = {
            int(w.tag)
            for w in (bot.workers or [])
            if _worker_is_building(w)
        }

        # Abort expand / tech walks into a raid — drones must never suicide.
        self._evacuate_builders(bot)

        if macro is not None:
            await self._apply_macro(bot, macro)
        # E5/E7: RESEARCH / EXPAND / BUILD use the macro slot but larva is free
        # — dump a floating bank into army so 10k minerals never sit unused.
        await self._maybe_dump_bank_into_army(bot, macro)
        if standing_inject:
            await self._inject(bot)
        worker_tags = {int(w.tag) for w in bot.workers} if getattr(bot, "workers", None) else set()
        # Critical: mining must not overwrite a build order issued this frame
        # (orders are not visible as BUILD_ until the next observation).
        # Threatened protected builders were cleared by ``_evacuate_builders``.
        # L53 drone militia: while a 2-base raid has no fighting army, reserve
        # drones for form-up / all-in. Only ≤20% HP remine tags keep mining.
        from src.runtime.stub_combat_controller import (
            _is_army_unit,
            drone_militia_eligible_on_bot,
        )

        militia_fight = set(getattr(self.combat, "militia_fight_tags", set()) or ())
        militia_remine = set(getattr(self.combat, "militia_remine_tags", set()) or ())
        live_army = [
            u
            for u in list(getattr(bot, "units", None) or [])
            if _is_army_unit(u)
        ]
        militia_raid, _, _ = drone_militia_eligible_on_bot(bot, army=live_army)
        if militia_raid or bool(getattr(self.combat, "militia_active", False)):
            mine_tags = (
                worker_tags - self._protected_worker_tags
            ) & militia_remine
        else:
            mine_tags = worker_tags - self._protected_worker_tags - militia_fight
        await self.mining.step(bot, mine_tags)
        # Also yank any leftover mining drones sitting on the raid (mining
        # controllers do this too; keep a belt-and-suspenders pass for
        # NoOpMiningController / tests). Skip drones already on gas — a
        # flee+gather thrash every frame froze vespene after nest (iter3–14).
        # Skip L53 militia fighters (combat owns them).
        if bot.workers:
            gas_tags = self._gas_order_tags(bot, self._ready_extractors(bot))

            def _on_gas_evac(w: Any) -> bool:
                if bool(getattr(w, "is_carrying_vespene", False)):
                    return True
                if not bool(getattr(w, "is_gathering", False)):
                    return False
                target = getattr(w, "order_target", None)
                if target is None:
                    return False
                try:
                    return int(target) in gas_tags
                except (TypeError, ValueError):
                    return False

            evacuate_workers_from_enemies(
                bot,
                [
                    w
                    for w in bot.workers
                    if int(w.tag) in mine_tags
                    and int(w.tag) not in militia_fight
                    and not _on_gas_evac(w)
                ],
            )
        # Hammer AFTER evacuate: speed-mining sticky/assigned bugs + raid flee
        # left gas frozen at 14–30 after nest (iter3–7). Re-assign every frame
        # so gather is the last worker order this step.
        self._force_gas_saturation(bot, mine_tags)
        # Baneling morph BEFORE combat. Combat skips tags already in
        # unit_tags_received_action so attack/rally cannot overwrite the morph
        # same frame (iter16–21: nest + huge gas bank, zero Banelings). Morph
        # after combat failed too: Unit.__call__ KeyErrors when game_data
        # lacks ability 4121, and pending combat actions raced the batch.
        under_threat = bool(
            getattr(getattr(bot, "kernel", None), "under_threat", False)
        )
        await self._maybe_morph_banelings(bot, under_threat=under_threat)
        self.combat.apply(bot, self._standing_combat)
        self._direct_scout_overlords(bot)
        self._keep_overlords_on_tank_army(bot)
        self._keep_overseers_with_army(bot)

    async def _apply_macro(self, bot: Any, cmd: Command) -> None:
        if cmd.command_type == CommandType.BUILD and cmd.unit_type_id is not None:
            await self._build(bot, cmd.unit_type_id)
        elif cmd.command_type == CommandType.TRAIN and cmd.unit_type_id is not None:
            await self._train(
                bot, cmd.unit_type_id, count=max(1, int(cmd.count or 1))
            )
        elif cmd.command_type == CommandType.INJECT:
            await self._inject(bot)
        elif cmd.command_type == CommandType.EXPAND:
            await self._build(bot, UnitTypeId.HATCHERY)
        elif cmd.command_type == CommandType.RESEARCH and cmd.upgrade_id is not None:
            await self._research(bot, cmd.upgrade_id)

    async def _maybe_dump_bank_into_army(
        self, bot: Any, macro: Optional[Command]
    ) -> None:
        """
        E7: if the macro slot was tech/expand/queen, still spend larva on army.

        Planner can only issue one macro command per frame. Glial / Hatch /
        Hydra Den / Overlord speed / Queens used to leave multi-k minerals +
        idle larva (esp. ``ling_rush``, which has no economy pipeline). Skip
        only when the macro already trained the strategy army unit.
        """
        from src.teacher.composition import unit_producible
        from src.teacher.economy_planner import (
            _ARMY_SPEND_BUFFER,
            can_spend_larva_on_army,
        )
        from src.teacher.milestones import pipeline_for
        from src.teacher.world_state import world_state_from_bot

        if int(getattr(bot, "minerals", 0) or 0) < int(_ARMY_SPEND_BUFFER):
            return
        if int(getattr(bot, "supply_left", 0) or 0) < 2:
            return
        try:
            larva = list(getattr(bot, "larva", None) or [])
        except TypeError:
            larva = []
        if not larva:
            return

        strategy = str(getattr(bot, "_teacher_strategy", "") or "")
        pipe = pipeline_for(strategy) if strategy else None
        # ling_rush has no pipeline — still dump Lings (ZvT 4k bank bug).
        _ARMY_BY_STRATEGY = {
            "ling_rush": "ZERGLING",
            "bane_transition": "ZERGLING",
            "roach_transition": "ROACH",
            "roach_contain": "ROACH",
        }
        unit_name = (
            str(pipe.army_unit or "ROACH").upper()
            if pipe is not None
            else _ARMY_BY_STRATEGY.get(strategy, "ZERGLING")
        )
        try:
            unit_type = UnitTypeId[unit_name]
        except KeyError:
            return
        if (
            macro is not None
            and macro.command_type == CommandType.TRAIN
            and macro.unit_type_id == unit_type
        ):
            # Macro already spent larva on the army unit this frame.
            return

        # Pre-expand / saturate phase locks: do not dump Roaches on 1-base.
        try:
            from src.teacher.bo_phase import (
                executor_blocks_tech_pre_expand,
                executor_blocks_warren_pre_saturate,
            )

            if executor_blocks_tech_pre_expand(bot):
                return
            if (
                unit_name == "ROACH"
                and executor_blocks_warren_pre_saturate(bot)
            ):
                return
        except Exception:
            pass

        try:
            world = world_state_from_bot(bot)
        except Exception:
            return
        if not can_spend_larva_on_army(world):
            return
        from src.teacher.economy_planner import (
            roach_defense_needs_emergency_lings,
        )

        if roach_defense_needs_emergency_lings(world, strategy):
            unit_name = "ZERGLING"
            unit_type = UnitTypeId.ZERGLING
        if not unit_producible(world, unit_name):
            return

        from src.teacher.composition import compose_deficit
        from src.teacher.economy_planner import (
            active_primary_lookahead,
            minerals_for_army_spend,
        )

        n = int(compose_deficit(world, unit_name))
        if pipe is not None:
            primary, _ = active_primary_lookahead(world, pipe)
            spendable = int(minerals_for_army_spend(world, primary))
            if unit_name == "ZERGLING":
                n = min(n, max(0, (spendable // 50) * 2))
            elif unit_name == "ROACH":
                n = min(n, max(0, spendable // 75))
            elif unit_name == "HYDRALISK":
                n = min(n, max(0, spendable // 100))
        if n <= 0:
            return
        await self._train(bot, unit_type, count=n)

    def _do(self, bot: Any, action) -> None:
        do = getattr(bot, "do", None)
        if do is not None and action is not None:
            do(action)

    def _game_loop(self, bot: Any) -> int:
        state = getattr(bot, "state", None)
        if state is not None:
            return int(getattr(state, "game_loop", 0) or 0)
        return 0

    def _structure_count(self, bot: Any, structure_type: UnitTypeId) -> int:
        """Ready + incomplete + already_pending (walking drone / morph)."""
        n = 0
        structures = getattr(bot, "structures", None)
        if structures is not None:
            try:
                n = int(structures(structure_type).amount)
            except Exception:
                n = sum(
                    1
                    for s in list(structures)
                    if getattr(s, "type_id", None) == structure_type
                )
        already = getattr(bot, "already_pending", None)
        if callable(already):
            try:
                n = max(n, int(already(structure_type) or 0))
            except Exception:
                pass
        return n

    def _sync_build_issued(self, bot: Any) -> None:
        """Drop stale once-build locks (destroyed / failed) after a grace window."""
        loop = self._game_loop(bot)
        for name in list(self._build_issued_at):
            try:
                tid = UnitTypeId[name]
            except KeyError:
                self._build_issued_at.pop(name, None)
                continue
            # Main hatchery always exists — never treat "count >= 1" as expand
            # success. Clear only after grace; `_build_expand` also skips while
            # ``already_pending(HATCHERY) > 0``.
            if tid == UnitTypeId.HATCHERY:
                if loop - self._build_issued_at[name] >= _BUILD_ORDER_GRACE_LOOPS:
                    self._build_issued_at.pop(name, None)
                continue
            # Extractors: never clear the in-flight lock while still under the
            # strategy cap and no extractor is visible yet — that raced a second
            # gas on the other geyser during the first morph (roach_transition
            # max_extractors=1).
            if tid == UnitTypeId.EXTRACTOR:
                max_ext = _max_extractors_for(bot)
                have = self._structure_count(bot, tid)
                if have >= max_ext:
                    self._build_issued_at.pop(name, None)
                elif have >= 1 and loop - self._build_issued_at[name] >= _BUILD_ORDER_GRACE_LOOPS:
                    # At least one exists and under cap — allow the next gas.
                    self._build_issued_at.pop(name, None)
                elif loop - self._build_issued_at[name] >= _BUILD_ORDER_GRACE_LOOPS * 5:
                    # Stuck order (cancelled) — give up the lock.
                    self._build_issued_at.pop(name, None)
                continue
            # Building exists → drop the once-lock. Keeping it forever made
            # ``pending_builds`` invent a fake in-flight after the structure
            # was destroyed (HAVE stayed "done", E8 rebuild never opened).
            if self._structure_count(bot, tid) >= 1:
                self._build_issued_at.pop(name, None)
                continue
            issued_at = self._build_issued_at[name]
            if loop - issued_at >= _BUILD_ORDER_GRACE_LOOPS:
                self._build_issued_at.pop(name, None)

    def _should_skip_once_structure(self, bot: Any, structure_type: UnitTypeId) -> bool:
        if structure_type not in _ONCE_STRUCTURES:
            return False
        if self._structure_count(bot, structure_type) >= 1:
            return True
        name = structure_type.name
        if name in self._build_issued_at:
            return True
        return False

    def _pick_builder(self, bot: Any, near: Point2):
        """Prefer an idle mineral drone — never a protected / gas-reserved worker."""
        gas_reserved = set(getattr(self.mining, "_gas_workers", set()) or set())
        protected = set(self._protected_worker_tags)
        candidates = [
            w
            for w in bot.workers
            if int(w.tag) not in gas_reserved
            and int(w.tag) not in protected
            and not _worker_is_building(w)
            and not bool(getattr(w, "is_carrying_vespene", False))
        ]
        if not candidates:
            candidates = [w for w in bot.workers if not _worker_is_building(w)]
        if not candidates:
            return None
        idle = [w for w in candidates if bool(getattr(w, "is_idle", False))]
        pool = idle or candidates
        return min(pool, key=lambda w: w.distance_to(near))

    # ~20s between identical intent-warn chat lines (Faster ≈ 22.4 loops/s).
    _INTENT_WARN_COOLDOWN_LOOPS = 448

    async def _intent_warn(self, bot: Any, message: str) -> None:
        """
        Durable BO / tech stall for replay analysis (team chat).

        Debounced per message — never flood console or chat every frame when
        the planner re-requests a blocked action (e.g. 3rd Hatch pre-Lair).
        """
        msg = str(message or "").strip()
        if not msg:
            return
        loop = self._game_loop(bot)
        last = int(self._intent_warn_last_loop.get(msg, -10**9))
        if loop - last < int(self._INTENT_WARN_COOLDOWN_LOOPS):
            return
        self._intent_warn_last_loop[msg] = loop
        logger.debug(msg)
        chat = getattr(bot, "_intent_chat", None)
        if not callable(chat):
            return
        try:
            await chat(msg)
        except Exception as exc:
            logger.debug(f"intent warn chat failed: {exc}")

    async def _build(self, bot: Any, structure_type: UnitTypeId) -> None:
        if structure_type == UnitTypeId.EXTRACTOR:
            await self._build_extractor(bot)
            return
        if structure_type == UnitTypeId.HATCHERY:
            await self._build_expand(bot)
            return
        # Hard gate: never warren/lair before natural is morphing/ready in game,
        # never before EXPAND_SATURATE_DRONES, and never Lair before 20 Roaches.
        if structure_type in (UnitTypeId.ROACHWARREN, UnitTypeId.LAIR):
            from src.teacher.bo_phase import (
                executor_blocks_lair_pre_roach_ball,
                executor_blocks_tech_pre_expand,
                executor_blocks_warren_pre_saturate,
            )

            if executor_blocks_tech_pre_expand(bot):
                await self._intent_warn(
                    bot,
                    f"block {structure_type.name} pre-natural — expanding instead",
                )
                await self._build_expand(bot)
                return
            if executor_blocks_warren_pre_saturate(bot):
                await self._intent_warn(
                    bot,
                    f"block {structure_type.name} pre-saturate — drones first",
                )
                return
            if (
                structure_type == UnitTypeId.LAIR
                and executor_blocks_lair_pre_roach_ball(bot)
            ):
                await self._intent_warn(
                    bot, "block LAIR pre-20-Roaches — army first"
                )
                return
        if structure_type == UnitTypeId.LAIR:
            await self._morph_lair(bot)
            return
        if self._should_skip_once_structure(bot, structure_type):
            logger.debug(f"Skip duplicate build for {structure_type.name}")
            return
        if not bot.workers:
            return
        # Placement queries return false everywhere if the tech tree isn't ready
        # (e.g. Baneling Nest before Spawning Pool finishes) — don't spam warn.
        tech_prog = getattr(bot, "tech_requirement_progress", None)
        if callable(tech_prog):
            try:
                if float(tech_prog(structure_type)) < 1.0:
                    return
            except Exception:
                pass
        # After a failed nest/warren place, wait ~1s before probing again.
        if structure_type in (
            UnitTypeId.BANELINGNEST,
            UnitTypeId.ROACHWARREN,
        ):
            loop = self._game_loop(bot)
            last_try = int(
                self._last_placement_try_loop.get(structure_type.name, -9999)
            )
            if loop - last_try < 24:
                return
        hatch = bot.townhalls.first.position if bot.townhalls else bot.start_location
        if not isinstance(hatch, Point2):
            hatch = Point2((float(hatch.x), float(hatch.y)))

        near = self._placement_near_point(bot, hatch, structure_type)
        if not isinstance(near, Point2):
            near = Point2((float(near.x), float(near.y)))
        minerals = _local_minerals(bot, hatch)
        gas = self._home_gas_target(bot, hatch)

        pos = None
        # Nest/warren: perimeter first, then creep ring around the pool.
        # All hatch-local buildings reject mineral AND gas worker corridors.
        if structure_type in (
            UnitTypeId.BANELINGNEST,
            UnitTypeId.ROACHWARREN,
            UnitTypeId.EVOLUTIONCHAMBER,
            UnitTypeId.HYDRALISKDEN,
        ):
            pos = await self._find_nest_warren_placement(
                bot,
                structure_type,
                hatch=hatch,
                near=near,
                minerals=minerals,
                gas=gas,
            )
        else:
            for anchor in (near, hatch):
                for attempt in range(3):
                    try:
                        pos = await bot.find_placement(
                            structure_type,
                            near=anchor,
                            placement_step=1,
                            max_distance=20,
                            random_alternative=attempt > 0,
                        )
                    except Exception as exc:
                        logger.debug(
                            f"find_placement failed for {structure_type} "
                            f"near {anchor}: {exc}"
                        )
                        pos = None
                    if pos is not None and blocks_base_worker_paths(
                        pos, hatch=hatch, minerals=minerals, gas=gas
                    ):
                        logger.debug(
                            f"Reject {structure_type.name} at {pos} — "
                            "blocks mineral/gas worker path"
                        )
                        pos = None
                        continue
                    if pos is not None:
                        break
                if pos is not None:
                    break
        if pos is None:
            if structure_type in (
                UnitTypeId.BANELINGNEST,
                UnitTypeId.ROACHWARREN,
            ):
                # Throttle placement probes — do NOT set `_build_issued_at`.
                # A fake once-lock closed the HAVE gap via pending_builds while
                # no drone was walking, so nest/warren never retried and army
                # spent the bank (iter29–30).
                loop = self._game_loop(bot)
                self._last_placement_try_loop[structure_type.name] = loop
                last = self._last_placement_warn_loop
                if loop - int(last.get(structure_type.name, -9999)) >= 224:
                    last[structure_type.name] = loop
                    await self._intent_warn(
                        bot, f"no placement → {structure_type.name}"
                    )
            else:
                logger.debug(f"No placement for {structure_type}")
            return
        if not bot.can_afford(structure_type):
            return
        worker = self._pick_builder(bot, pos)
        if worker is None:
            if structure_type in (
                UnitTypeId.BANELINGNEST,
                UnitTypeId.ROACHWARREN,
            ):
                loop = self._game_loop(bot)
                warn_key = f"builder:{structure_type.name}"
                last = self._last_placement_warn_loop
                if loop - int(last.get(warn_key, -9999)) >= 224:
                    last[warn_key] = loop
                    await self._intent_warn(
                        bot, f"no builder → {structure_type.name}"
                    )
            return
        self._do(bot, worker.build(structure_type, pos))
        self._protected_worker_tags.add(int(worker.tag))
        if structure_type in _ONCE_STRUCTURES:
            self._build_issued_at[structure_type.name] = self._game_loop(bot)

    async def _find_nest_warren_placement(
        self,
        bot: Any,
        structure_type: UnitTypeId,
        *,
        hatch: Point2,
        near: Point2,
        minerals: Sequence[Any],
        gas: Any = None,
    ) -> Optional[Point2]:
        """
        Place Baneling Nest / Roach Warren / Evo Chamber off income paths.

        Prefer the hatch perimeter (already scored away from minerals / gas),
        then creep rings around the pool **and** hatch. Every candidate is
        rejected if it sits between Hatch↔minerals or Hatch↔gas — never choke
        the mineral line for a Baneling Nest.
        """
        pool_pos: Optional[Point2] = None
        try:
            pools = bot.structures(UnitTypeId.SPAWNINGPOOL)
            ready = getattr(pools, "ready", pools)
            for pool in list(ready or [])[:1]:
                pool_pos = _pos(pool)
                if pool_pos is not None:
                    break
        except Exception:
            pool_pos = None
        # Nest/warren need a finished pool (creep + tech). Keep probing later.
        if pool_pos is None:
            return None

        mineral_pts = [p for p in (_pos(m) for m in minerals) if p is not None]
        mineral_c = _mineral_centroid(mineral_pts)

        def _ok(cand: Point2) -> bool:
            return not blocks_base_worker_paths(
                cand, hatch=hatch, minerals=minerals, gas=gas
            )

        def _score(cand: Point2) -> float:
            """Higher = better: off corridors, away from mineral line."""
            score = 0.0
            if mineral_c is not None:
                score += float(cand.distance_to(mineral_c))
                # Prefer the side of the hatch opposite the minerals.
                if float(cand.distance_to(mineral_c)) < float(
                    hatch.distance_to(mineral_c)
                ):
                    score -= 20.0
            score += float(cand.distance_to(hatch)) * 0.25
            if gas is not None:
                gp = _pos(gas)
                if gp is not None:
                    score += 2.0 * _dist_point_to_segment(cand, hatch, gp)
            return score

        candidates: List[Point2] = []
        seen: Set[Tuple[int, int]] = set()

        def _add(p: Optional[Point2]) -> None:
            pt = _pos(p)
            if pt is None:
                return
            key = (int(round(float(pt.x))), int(round(float(pt.y))))
            if key in seen:
                return
            seen.add(key)
            candidates.append(pt)

        # 1) Perimeter anchor + small ring (scored off mineral/gas paths).
        _add(near)
        for dx, dy in (
            (2, 0),
            (-2, 0),
            (0, 2),
            (0, -2),
            (3, 3),
            (3, -3),
            (-3, 3),
            (-3, -3),
            (4, 0),
            (-4, 0),
            (0, 4),
            (0, -4),
        ):
            _add(Point2((float(near.x) + dx, float(near.y) + dy)))
        # 2) Pool + hatch creep rings — nest needs creep; filter corridors.
        for origin in (pool_pos, hatch):
            for dx, dy in _NEST_WARREN_POOL_OFFSETS:
                _add(
                    Point2((float(origin.x) + dx, float(origin.y) + dy))
                )

        # Clear-of-path cells first, best score first (away from mineral line).
        can_one = getattr(bot, "can_place_single", None)
        if callable(can_one):
            ordered = sorted(
                (c for c in candidates if _ok(c)),
                key=_score,
                reverse=True,
            )
            for cand in ordered:
                try:
                    if await can_one(structure_type, cand):
                        return cand
                except Exception:
                    continue

        # Engine search — keep rejecting mineral/gas corridor hits.
        anchors = [near, pool_pos, hatch]
        for anchor in anchors:
            for attempt in range(5):
                try:
                    pos = await bot.find_placement(
                        structure_type,
                        near=anchor,
                        placement_step=1,
                        max_distance=20,
                        random_alternative=attempt > 0,
                    )
                except Exception:
                    pos = None
                if pos is not None and _ok(pos):
                    return pos
        return None

    async def _morph_lair(self, bot: Any) -> None:
        """Morph a ready Hatchery into a Lair (needed for Glial / Roach speed)."""
        if self._structure_count(bot, UnitTypeId.LAIR) >= 1:
            return
        if self._structure_count(bot, UnitTypeId.HIVE) >= 1:
            return
        if self._should_skip_once_structure(bot, UnitTypeId.LAIR):
            logger.debug("Skip LAIR — already pending / just issued")
            return
        can_afford = getattr(bot, "can_afford", None)
        if callable(can_afford) and not can_afford(UnitTypeId.LAIR):
            return

        hatch = None
        townhalls = getattr(bot, "townhalls", None)
        ready = getattr(townhalls, "ready", None) if townhalls is not None else None
        candidates = []
        try:
            candidates = list(ready) if ready is not None else list(townhalls or [])
        except TypeError:
            candidates = []
        for th in candidates:
            if getattr(th, "type_id", None) == UnitTypeId.HATCHERY:
                hatch = th
                break
        if hatch is None:
            logger.debug("No ready Hatchery to morph into LAIR")
            return

        self._do(bot, hatch(AbilityId.UPGRADETOLAIR_LAIR))
        self._build_issued_at[UnitTypeId.LAIR.name] = self._game_loop(bot)

    def _evacuate_builders(self, bot: Any) -> None:
        """
        Cancel in-flight build walks when the drone is under fire.

        Expanding into a blocked natural used to re-send the same drone until
        it died; blacklist that site and flee instead.
        """
        workers = list(bot.workers) if getattr(bot, "workers", None) else []
        if not workers:
            return
        hostiles = _iter_enemy_hostiles(bot)
        if not hostiles:
            return
        loop = self._game_loop(bot)
        fled = evacuate_workers_from_enemies(
            bot, [w for w in workers if int(w.tag) in self._protected_worker_tags]
        )
        if not fled:
            # Also catch builders not yet tagged protected (order lag).
            fled = evacuate_workers_from_enemies(
                bot, [w for w in workers if _worker_is_building(w)]
            )
        for wtag in fled:
            self._protected_worker_tags.discard(wtag)
            # If this was the hatch expand drone, blacklist its order target.
            for w in workers:
                if getattr(w, "tag", None) is None or int(w.tag) != wtag:
                    continue
                target = getattr(w, "order_target", None)
                tpos = _pos(target)
                if tpos is not None and UnitTypeId.HATCHERY.name in self._build_issued_at:
                    self._blacklist_expand(tpos, loop)
                break
            self._build_issued_at.pop(UnitTypeId.HATCHERY.name, None)

    def _blacklist_expand(self, pos: Point2, loop: int) -> None:
        key = (int(round(float(pos.x))), int(round(float(pos.y))))
        self._expand_blacklist[key] = int(loop) + _EXPAND_BLACKLIST_LOOPS

    def _expand_blacklisted(self, pos: Point2, loop: int) -> bool:
        key = (int(round(float(pos.x))), int(round(float(pos.y))))
        until = self._expand_blacklist.get(key)
        if until is None:
            return False
        if int(loop) >= int(until):
            self._expand_blacklist.pop(key, None)
            return False
        return True

    def _expand_site_contested(self, bot: Any, pos: Point2) -> bool:
        """True when hostiles sit on / block the expand site."""
        hostiles = _iter_enemy_hostiles(bot)
        for e in hostiles:
            epos = _pos(e)
            if epos is None:
                continue
            if float(pos.distance_to(epos)) <= _EXPAND_THREAT_RADIUS:
                return True
        return False

    async def _build_expand(self, bot: Any) -> None:
        """Place the next Hatchery; try alternate sites when one is blocked."""
        if not bot.workers:
            return
        # Contain/transition: no 3rd until warren + 20 Roaches + Lair.
        from src.teacher.bo_phase import executor_blocks_third_pre_army_tech

        if executor_blocks_third_pre_army_tech(bot):
            await self._intent_warn(
                bot,
                "block HATCHERY 3rd — finish warren/Roach ball/Lair first",
            )
            return
        # Avoid double-queuing while a hatch drone is already walking.
        pending = getattr(bot, "already_pending", None)
        if callable(pending):
            try:
                if int(pending(UnitTypeId.HATCHERY) or 0) > 0:
                    logger.debug("Skip HATCHERY expand — already pending")
                    return
            except Exception:
                pass
        if UnitTypeId.HATCHERY.name in self._build_issued_at:
            logger.debug("Skip HATCHERY expand — build just issued")
            return
        if not bot.can_afford(UnitTypeId.HATCHERY):
            return

        loop = self._game_loop(bot)
        candidates = await self._expand_candidate_sites(bot)
        if not candidates:
            logger.debug("No free expansion location for HATCHERY")
            return

        # Prefer non-blacklisted sites; if every free site is blacklisted,
        # clear the list and keep trying (never permanently stop expanding).
        usable = [t for t in candidates if not self._expand_blacklisted(t, loop)]
        if not usable and candidates:
            self._expand_blacklist.clear()
            usable = list(candidates)

        for target in usable:
            if expansion_site_enemy_occupied(bot, target):
                continue
            if self._expand_site_contested(bot, target):
                self._blacklist_expand(target, loop)
                logger.debug(f"Skip contested expand at {target}")
                continue
            try:
                pos = await bot.find_placement(
                    UnitTypeId.HATCHERY,
                    near=target,
                    placement_step=1,
                    max_distance=8,
                    random_alternative=False,
                )
            except Exception as exc:
                logger.debug(f"find_placement failed for expand near {target}: {exc}")
                pos = None
            if pos is None:
                # Placement blocked — try the next expansion.
                self._blacklist_expand(target, loop)
                continue
            pos = _pos(pos) or target
            if expansion_site_enemy_occupied(bot, pos):
                continue
            if self._expand_site_contested(bot, pos):
                self._blacklist_expand(pos, loop)
                continue
            worker = self._pick_builder(bot, pos)
            if worker is None:
                return
            # Never send a drone that is already under fire.
            if worker_under_threat(worker, _iter_enemy_hostiles(bot)):
                logger.debug("Skip expand — builder under threat")
                return
            self._do(bot, worker.build(UnitTypeId.HATCHERY, pos))
            self._protected_worker_tags.add(int(worker.tag))
            self._build_issued_at[UnitTypeId.HATCHERY.name] = loop
            return

        logger.debug("All expand candidates contested or unplaceable — will retry")

    async def _expand_candidate_sites(self, bot: Any) -> List[Point2]:
        """
        Ranked free hatch sites: preferred natural first, then alternates.

        When the natural path is blocked we walk the full free list so a 3rd
        base / opposite pocket can still go down.
        """
        owned_n = 0
        ths = getattr(bot, "townhalls", None)
        if ths:
            try:
                owned_n = len(list(ths))
            except TypeError:
                owned_n = 0

        ordered: List[Point2] = []
        seen: Set[Tuple[int, int]] = set()

        def _add(p: Optional[Point2]) -> None:
            pt = _pos(p)
            if pt is None:
                return
            key = (int(round(float(pt.x))), int(round(float(pt.y))))
            if key in seen:
                return
            seen.add(key)
            ordered.append(pt)

        if owned_n < 2:
            get_next = getattr(bot, "get_next_expansion", None)
            if callable(get_next):
                try:
                    _add(await get_next())
                except Exception as exc:
                    logger.debug(f"get_next_expansion failed: {exc}")

        for site in ranked_expand_locations(bot):
            _add(site)
        return ordered

    def _placement_near_point(
        self, bot: Any, hatch: Point2, structure_type: UnitTypeId
    ) -> Point2:
        gas = self._home_gas_target(bot, hatch)
        minerals = _local_minerals(bot, hatch)
        if structure_type == UnitTypeId.SPAWNINGPOOL:
            return spawning_pool_anchor(
                hatch=hatch,
                gas=gas,
                minerals=minerals,
            )
        # Later tech: ring around the hatch, clear of drone paths.
        existing = _iter_structures(bot)
        return perimeter_building_anchor(
            hatch=hatch,
            gas=gas,
            minerals=minerals,
            existing=existing,
            radius=_PERIMETER_RADIUS,
        )

    def _home_gas_target(self, bot: Any, hatch: Point2) -> Optional[Any]:
        """Prefer an existing home extractor, else the chosen home geyser."""
        gas_buildings = list(bot.gas_buildings) if bot.gas_buildings else []
        local_gas = [
            g for g in gas_buildings if _distance(g, hatch) <= _LOCAL_GEYSER_MAX_DIST
        ]
        if local_gas:
            entrance = _base_entrance_point(bot, hatch)
            return max(local_gas, key=lambda g: _distance(g, entrance))

        if not bot.vespene_geyser:
            return None
        entrance = _base_entrance_point(bot, hatch)
        return select_home_extractor_geyser(
            list(bot.vespene_geyser),
            hatch=hatch,
            entrance=entrance,
            gas_buildings=gas_buildings,
            max_dist=_LOCAL_GEYSER_MAX_DIST,
        )

    def _ready_extractor_count(self, bot: Any) -> int:
        """Ready EXTRACTOR count for gas-worker caps (not pending morphs)."""
        return len(self._ready_extractors(bot))

    @staticmethod
    def _gas_order_tags(bot: Any, extractors: list) -> set:
        """
        Extractor tags plus nearby geyser tags.

        SC2 often keeps the geyser as ``order_target`` while a drone mines gas;
        ignoring geysers made force-gas thrash stop()+gather every frame.
        """
        tags = {
            int(e.tag)
            for e in extractors
            if getattr(e, "tag", None) is not None
        }
        raw = getattr(bot, "vespene_geyser", None)
        if raw is None or not extractors:
            return tags
        try:
            geysers = list(raw)
        except TypeError:
            return tags
        for geyser in geysers:
            gtag = getattr(geyser, "tag", None)
            if gtag is None:
                continue
            try:
                for ext in extractors:
                    # 3.0 — geyser centers sit ~1–2 tiles from the extractor
                    # footprint; 1.5 missed some ladder geysers and dropped
                    # them from gas_tags → force-gas thrash (iter18 flat 22g).
                    if float(geyser.distance_to(ext)) <= 3.0:
                        tags.add(int(gtag))
                        break
            except (TypeError, ValueError):
                continue
        return tags

    def _ready_extractors(self, bot: Any) -> list:
        units: list = []
        for getter in (
            lambda: bot.structures(UnitTypeId.EXTRACTOR),
            lambda: getattr(bot, "gas_buildings", None),
        ):
            try:
                group = getter()
            except Exception:
                continue
            if group is None:
                continue
            ready = group
            ready_attr = getattr(group, "ready", None)
            if ready_attr is not None and getattr(ready_attr, "exists", None) is not None:
                ready = ready_attr
            if getattr(ready, "exists", True) is False:
                continue
            try:
                units = list(ready)
            except TypeError:
                continue
            if units:
                break
        # Only finished extractors (exclude morphing drones counted as gas_buildings).
        out = []
        for u in units:
            if bool(getattr(u, "is_ready", True)) is False:
                continue
            tid = getattr(u, "type_id", None)
            name = str(getattr(tid, "name", tid) or "")
            if name and "EXTRACTOR" not in name.upper() and "ASSIMILATOR" not in name.upper():
                # gas_buildings may include enemy; keep extractor/assimilator/refinery names
                if "REFINERY" not in name.upper():
                    continue
            out.append(u)
        return out

    def _townhall_for_gas_return(self, bot: Any) -> Any:
        raw = getattr(bot, "townhalls", None)
        if raw is None:
            return None
        try:
            townhalls = list(raw)
        except TypeError:
            return None
        return townhalls[0] if townhalls else None

    def _pull_worker_off_gas(
        self,
        bot: Any,
        worker: Any,
        minerals: List[Any],
        townhall: Any,
    ) -> None:
        """
        Leave gas without thrashing.

        Vespene carriers must deliver to the hatch first — stop()+mineral
        gather on a full drone freezes them beside the mineral line holding
        gas (Metabolic Boost pull-off after 100 banked).
        """
        # Use ``is True`` — MagicMock attrs are truthy and would skip mineral
        # pull-off in tests / latch carriers incorrectly.
        carrying = (
            getattr(worker, "is_carrying_vespene", False) is True
            or getattr(worker, "is_returning", False) is True
        )
        if carrying:
            if townhall is None:
                return
            if getattr(worker, "is_returning", False) is True:
                return
            try:
                self._do(bot, worker(AbilityId.SMART, townhall))
            except Exception:
                try:
                    self._do(bot, worker.return_resource())
                except Exception:
                    pass
            return
        if not minerals:
            return
        nearest = min(minerals, key=lambda m: worker.distance_to(m))
        try:
            self._do(bot, worker.stop())
        except Exception:
            pass
        self._do(bot, worker.gather(nearest))

    def _force_gas_saturation(self, bot: Any, mine_tags: set) -> None:
        """
        Ensure ``_gas_worker_quota`` drones are gathering from ready extractors.

        Sole recruiter/trimmer while ``bot._executor_owns_gas`` (see
        ``GAS_SCENARIOS.md``). Quota 0 pulls gas drones off (expand /
        Metabolic Boost bank): carriers return cargo first, empty drones go
        to minerals. Occupancy = visible gas *cycle* (G2–G4); sticky ghosts
        are not kept.
        """
        quota = int(self._gas_worker_quota or 0)
        extractors = self._ready_extractors(bot)
        if not extractors:
            # No extractors → clear sticky so quota-0 really means off gas.
            sticky = getattr(self.mining, "_gas_workers", None)
            if isinstance(sticky, set):
                sticky.clear()
            # Debug: why income dies with EXTRACTOR:2 on the curve.
            try:
                from pathlib import Path

                Path("artifacts/teacher_matrix/loop/gas_debug.log").open(
                    "a", encoding="utf-8"
                ).write(
                    f"loop={getattr(bot, 'state', None) and getattr(bot.state, 'game_loop', '?')} "
                    f"quota={quota} extractors=0 "
                    f"structs={getattr(bot, 'structures', None)} "
                    f"gas_b={list(getattr(bot, 'gas_buildings', []) or [])}\n"
                )
            except Exception:
                pass
            return
        try:
            workers = [
                w
                for w in (bot.workers or [])
                if getattr(w, "tag", None) is not None
                and int(w.tag) in mine_tags
                and not _worker_is_building(w)
            ]
        except TypeError:
            return
        if not workers:
            return

        # SC2 often keeps the *geyser* as order_target while gathering from an
        # extractor. Matching only extractor tags made on_gas False → stop()+
        # re-gather every frame → flat 22g after nest (iter3–15).
        gas_tags = self._gas_order_tags(bot, extractors)
        # Local mineral line only — never nearest-of-map (that sent Metabolic
        # Boost pull-off drones to a future third expo to jitter).
        from src.runtime.mining_controller import (
            _LOCAL_MINERAL_RADIUS,
            _collect_local_minerals,
            mining_assignment_minerals,
        )

        local_m, distant_m = mining_assignment_minerals(bot)
        minerals = list(local_m) + list(distant_m)
        if not minerals:
            minerals = list(_collect_local_minerals(bot))
        townhall = self._townhall_for_gas_return(bot)
        if not minerals:
            # Unit-test fixtures often lack real distance_to / contents.
            raw = list(getattr(bot, "mineral_field", None) or [])
            tpos = getattr(townhall, "position", None) if townhall is not None else None
            near: list = []
            if isinstance(tpos, Point2) and raw:
                for m in raw:
                    try:
                        d = m.distance_to(tpos)
                        if isinstance(d, (int, float)) and float(d) <= float(
                            _LOCAL_MINERAL_RADIUS
                        ):
                            near.append(m)
                    except (TypeError, ValueError):
                        continue
            minerals = near if near else raw

        # Quota 0: leave gas. Carriers deliver first (never stop→minerals while
        # holding vespene — that stuck drones after the 100-gas ling-speed bank).
        if quota <= 0:
            sticky = getattr(self.mining, "_gas_workers", None)
            for w in workers:
                on = False
                if getattr(w, "is_carrying_vespene", False) is True:
                    on = True
                else:
                    target = getattr(w, "order_target", None)
                    if target is not None:
                        try:
                            on = int(target) in gas_tags
                        except (TypeError, ValueError):
                            on = False
                    if not on:
                        for ext in extractors:
                            try:
                                if float(w.distance_to(ext)) <= 2.5:
                                    on = True
                                    break
                            except (TypeError, ValueError):
                                continue
                if not on:
                    continue
                self._pull_worker_off_gas(bot, w, minerals, townhall)
                if isinstance(sticky, set):
                    sticky.discard(int(w.tag))
            if isinstance(sticky, set):
                sticky.clear()
            return

        def on_extractor(w: Any) -> bool:
            # Gathering from gas — not merely returning with cargo.
            if getattr(w, "is_carrying_vespene", False) is True:
                return False
            if getattr(w, "is_idle", False) is True:
                return False
            if getattr(w, "is_gathering", False) is not True:
                return False
            target = getattr(w, "order_target", None)
            if target is not None:
                try:
                    if int(target) in gas_tags:
                        return True
                except (TypeError, ValueError):
                    target = None
            if target is not None:
                return False
            for ext in extractors:
                try:
                    if float(w.distance_to(ext)) <= 2.5:
                        return True
                except (TypeError, ValueError):
                    continue
            return False

        def in_gas_cycle(w: Any) -> bool:
            if getattr(w, "is_carrying_vespene", False) is True:
                return True
            return on_extractor(w)

        # G3/G4/G10 — never more than WORKERS_PER_EXTRACTOR per ready extractor.
        cap = gas_worker_cap(quota, len(extractors))
        on_ext = [w for w in workers if on_extractor(w)]
        in_cycle = [w for w in workers if in_gas_cycle(w)]
        sticky = getattr(self.mining, "_gas_workers", None)
        if not isinstance(sticky, set):
            sticky = None

        def _target_ext_tag(w: Any) -> Optional[int]:
            target = getattr(w, "order_target", None)
            if target is None:
                return None
            try:
                t = int(target)
            except (TypeError, ValueError):
                return None
            if t in {int(e.tag) for e in extractors if getattr(e, "tag", None)}:
                return t
            # Geyser tag → nearest extractor.
            for ext in extractors:
                try:
                    if float(w.distance_to(ext)) <= 3.0:
                        return int(ext.tag)
                except (TypeError, ValueError):
                    continue
            return None

        def visible_load(ext: Any) -> int:
            """Count drones actually on this extractor (not distant returners)."""
            et = int(ext.tag)
            n = 0
            for w in on_ext:
                if _target_ext_tag(w) == et:
                    n += 1
            return n

        def _assigned_load(ext: Any) -> int:
            try:
                return min(
                    WORKERS_PER_EXTRACTOR,
                    max(0, int(getattr(ext, "assigned_harvesters", 0) or 0)),
                )
            except (TypeError, ValueError):
                return 0

        def slot_load(ext: Any) -> int:
            """
            Occupancy for recruit (G3): visible gatherers, or SC2 assigned when
            anyone is visible (covers the drone inside the extractor).

            When visible==0, ignore assigned — that is the stale-after-pull-off
            case (G1) that must still refill.
            """
            vis = visible_load(ext)
            if vis <= 0:
                return 0
            return max(vis, _assigned_load(ext))

        # Trim surplus: total cycle over cap, OR any single extractor over 3
        # visible gatherers (dual-gas quota must not park 4 on one geyser).
        over_total = len(in_cycle) > cap
        over_ext = any(visible_load(e) > WORKERS_PER_EXTRACTOR for e in extractors)
        if over_total or over_ext:
            surplus = sorted(
                in_cycle,
                key=lambda w: (
                    0
                    if getattr(w, "is_carrying_vespene", False) is True
                    else 1,
                    -min((w.distance_to(e) for e in extractors), default=0.0),
                    int(w.tag),
                ),
            )
            # Pull until total <= cap and no extractor has >3 visible.
            keep = surplus[:cap] if over_total else list(in_cycle)
            if over_ext:
                # Re-trim keep so each extractor has ≤3 visible gatherers.
                loads_vis: Dict[int, int] = {int(e.tag): 0 for e in extractors}
                trimmed_keep: List[Any] = []
                for w in keep:
                    if getattr(w, "is_carrying_vespene", False) is True:
                        trimmed_keep.append(w)
                        continue
                    et = _target_ext_tag(w)
                    if et is None:
                        trimmed_keep.append(w)
                        continue
                    if loads_vis.get(et, 0) >= WORKERS_PER_EXTRACTOR:
                        continue
                    loads_vis[et] = loads_vis.get(et, 0) + 1
                    trimmed_keep.append(w)
                keep = trimmed_keep
            keep_tags = {int(w.tag) for w in keep}
            for w in in_cycle:
                if int(w.tag) in keep_tags:
                    continue
                self._pull_worker_off_gas(bot, w, minerals, townhall)
                if sticky is not None:
                    sticky.discard(int(w.tag))
            if sticky is not None:
                sticky.clear()
                sticky.update(keep_tags)
            return

        cycle_tags = {int(w.tag) for w in in_cycle}

        # Sticky = visible gas cycle only (no ghosts). G3: never recruit into
        # an extractor SC2 already reports as full while someone is visible —
        # that was the persistent 4th (2 visible + 1 inside + 1 recruit).
        if sticky is not None:
            sticky.clear()
            sticky.update(cycle_tags)
            while len(sticky) > cap:
                sticky.pop()

        loads = {int(e.tag): slot_load(e) for e in extractors}
        free_slots = sum(
            max(0, WORKERS_PER_EXTRACTOR - loads.get(int(e.tag), 0))
            for e in extractors
        )
        need = max(0, min(cap - len(in_cycle), free_slots))

        if need <= 0:
            return

        candidates = sorted(
            (w for w in workers if not in_gas_cycle(w)),
            key=lambda w: (
                1 if bool(getattr(w, "is_carrying_minerals", False)) else 0,
                min(w.distance_to(e) for e in extractors),
                int(w.tag),
            ),
        )
        for w in candidates:
            if need <= 0:
                break
            under = [
                e
                for e in extractors
                if loads.get(int(e.tag), 0) < WORKERS_PER_EXTRACTOR
            ]
            if not under:
                break
            dest = min(
                under,
                key=lambda e: (loads.get(int(e.tag), 0), w.distance_to(e)),
            )
            # Never stop()/re-gather a drone already on gas — and never move an
            # on-gas drone to another extractor (that was the inter-geyser thrash).
            if bool(getattr(w, "is_gathering", False)):
                try:
                    self._do(bot, w.stop())
                except Exception:
                    pass
            self._do(bot, w.gather(dest))
            if sticky is not None:
                sticky.add(int(w.tag))
            loads[int(dest.tag)] = loads.get(int(dest.tag), 0) + 1
            need -= 1

    async def _build_extractor(self, bot: Any) -> None:
        if not bot.workers or not bot.vespene_geyser:
            return
        max_ext = _max_extractors_for(bot)
        have = self._structure_count(bot, UnitTypeId.EXTRACTOR)
        if have >= max_ext:
            return
        # One in-flight order at a time (walking drone / morph).
        if UnitTypeId.EXTRACTOR.name in self._build_issued_at:
            logger.debug("Skip EXTRACTOR — previous order still in flight")
            return

        gas_buildings = list(bot.gas_buildings) if bot.gas_buildings else []
        geysers = list(bot.vespene_geyser)
        geyser = select_next_extractor_geyser(
            bot,
            geysers,
            gas_buildings=gas_buildings,
            max_dist=_LOCAL_GEYSER_MAX_DIST,
        )
        if geyser is None:
            logger.debug("No free non-depleted geyser at an owned hatch for EXTRACTOR")
            return
        hatch_pos = _pos(geyser) or getattr(bot, "start_location", None)
        worker = self._pick_builder(bot, hatch_pos)
        if worker is None:
            worker = bot.workers.closest_to(geyser)
        if bot.can_afford(UnitTypeId.EXTRACTOR):
            self._do(bot, worker.build_gas(geyser))
            self._protected_worker_tags.add(int(worker.tag))
            self._build_issued_at[UnitTypeId.EXTRACTOR.name] = self._game_loop(bot)

    async def _train(
        self, bot: Any, unit_type: UnitTypeId, count: int = 1
    ) -> None:
        """
        Spend as many production slots as we can this step.

        ``count`` is the unit deficit from the gap. Zerglings morph 2-per-larva,
        so larva orders are ``ceil(count / 2)``. Caps by larva, minerals, and
        supply so a 1000-mineral bank clears instead of trickling one egg/tick.
        """
        n_orders = max(1, int(count))
        if unit_type == UnitTypeId.ZERGLING:
            n_orders = max(1, (n_orders + 1) // 2)

        minerals = int(getattr(bot, "minerals", 0) or 0)
        vespene = int(getattr(bot, "vespene", 0) or 0)
        supply_left = int(getattr(bot, "supply_left", 0) or 0)
        cost_m, cost_v, cost_supply = _train_cost(unit_type)

        if unit_type == UnitTypeId.BANELING:
            under_threat = bool(
                getattr(getattr(bot, "kernel", None), "under_threat", False)
            )
            if self._baneling_morph_allowed(bot, under_threat=under_threat):
                await self._morph_banelings(bot, n_orders)
            return

        if unit_type == UnitTypeId.OVERSEER:
            await self._morph_overseers(bot, n_orders)
            return

        if unit_type == UnitTypeId.QUEEN:
            for _ in range(n_orders):
                if minerals < cost_m or vespene < cost_v:
                    break
                if supply_left < cost_supply:
                    break
                hatch = select_queen_train_hatch(bot)
                if hatch is None:
                    break
                self._do(bot, hatch.train(unit_type))
                minerals -= cost_m
                vespene -= cost_v
                supply_left -= cost_supply
            return

        # SC2 hard ceiling: further Overlords do not raise supply_cap past 200.
        # Planner clamps via ``overlord_cap_headroom``; this is the last gate.
        if unit_type == UnitTypeId.OVERLORD:
            if int(getattr(bot, "supply_cap", 0) or 0) >= 200:
                return

        larva = getattr(bot, "larva", None)
        try:
            larva_list = list(larva) if larva is not None else []
        except TypeError:
            larva_list = []
        for egg in larva_list[:n_orders]:
            if minerals < cost_m or vespene < cost_v:
                break
            if unit_type != UnitTypeId.OVERLORD and supply_left < cost_supply:
                break
            self._do(bot, egg.train(unit_type))
            minerals -= cost_m
            vespene -= cost_v
            if unit_type != UnitTypeId.OVERLORD:
                supply_left -= cost_supply

    def _centrifical_hooks_done(self, bot: Any) -> bool:
        """True when Centrifugal Hooks (Baneling speed) is researched."""
        from sc2.ids.upgrade_id import UpgradeId

        state = getattr(bot, "state", None)
        ups = getattr(state, "upgrades", None) if state is not None else None
        if ups is None:
            return False
        try:
            if UpgradeId.CENTRIFICALHOOKS in ups:
                return True
        except Exception:
            pass
        # String / name fallbacks for test doubles.
        for item in ups:
            name = getattr(item, "name", None) or str(item)
            if str(name).upper() in ("CENTRIFICALHOOKS", "CENTRIFUGALHOOKS"):
                return True
        return False

    def _baneling_morph_allowed(
        self, bot: Any, *, under_threat: bool = False
    ) -> bool:
        """L40: pre-Hooks morph only when an attack is incoming."""
        if self._centrifical_hooks_done(bot):
            return True
        return bool(under_threat)

    async def _maybe_morph_banelings(
        self, bot: Any, *, under_threat: bool = False
    ) -> None:
        """Morph Banelings when nest+gas are up (gated by L40 before Hooks)."""
        self._sync_baneling_morph_latches(bot)
        try:
            nests = bot.structures(UnitTypeId.BANELINGNEST)
            ready = getattr(nests, "ready", nests)
            if ready is None or getattr(ready, "exists", True) is False:
                return
            if len(list(ready)) < 1:
                return
        except Exception:
            return
        if not self._baneling_morph_allowed(bot, under_threat=under_threat):
            return
        minerals = int(getattr(bot, "minerals", 0) or 0)
        vespene = int(getattr(bot, "vespene", 0) or 0)
        if minerals < 25 or vespene < 25:
            return
        # Morph as many as the bank allows this frame (cap 8).
        n = min(8, vespene // 25, minerals // 25)
        await self._morph_banelings(bot, n)

    def _strip_pending_actions_for_tags(self, bot: Any, tags: Set[int]) -> None:
        """Drop same-frame combat/move orders so morph is the only command."""
        if not tags:
            return
        actions = getattr(bot, "actions", None)
        if isinstance(actions, list):
            kept: List[Any] = []
            for action in actions:
                unit = getattr(action, "unit", None)
                try:
                    tag = int(getattr(unit, "tag", -1))
                except (TypeError, ValueError):
                    kept.append(action)
                    continue
                if tag not in tags:
                    kept.append(action)
            bot.actions = kept
        received = getattr(bot, "unit_tags_received_action", None)
        if isinstance(received, set):
            for tag in tags:
                received.discard(tag)

    def _sync_baneling_morph_latches(self, bot: Any) -> None:
        """Drop expired morph latches; push live tags to combat for skip."""
        loop = self._game_loop(bot)
        live_tags: Set[int] = set()
        units = getattr(bot, "units", None)
        if units is not None:
            try:
                for u in list(units):
                    try:
                        live_tags.add(int(u.tag))
                    except (TypeError, ValueError):
                        continue
            except TypeError:
                pass
        for tag in list(self._baneling_morph_until):
            if tag not in live_tags:
                self._baneling_morph_until.pop(tag, None)
                continue
            if loop >= int(self._baneling_morph_until[tag]):
                self._baneling_morph_until.pop(tag, None)
        # Combat skips these until cocoon finishes / timeout.
        try:
            self.combat.baneling_morph_tags = set(self._baneling_morph_until)
        except Exception:
            pass

    async def _resolve_baneling_morph_ability_id(
        self, bot: Any, sample_ling: Any
    ) -> int:
        """Live patch ability id for Zergling → Baneling morph.

        burnysc2 enums lag SC2 patches: ``MORPHTOBANELING_BANELING`` is 4121
        in the package, but a ready nest exposes raw id **4119** on lings
        (Power 2026-12-07 replay). Issuing 4121 is silently rejected → nest
        + fat gas bank + zero Banelings. Prefer the query id, then game_data
        creation ability, then enum fallbacks.
        """
        if self._baneling_morph_ability_id is not None:
            return int(self._baneling_morph_ability_id)

        basic = _BASIC_ABILITY_IDS
        client = getattr(bot, "client", None)
        if client is not None and sample_ling is not None:
            try:
                from s2clientprotocol import query_pb2 as query_pb

                result = await client._execute(
                    query=query_pb.RequestQuery(
                        abilities=(
                            query_pb.RequestQueryAvailableAbilities(
                                unit_tag=int(sample_ling.tag)
                            ),
                        ),
                        ignore_resource_requirements=True,
                    )
                )
                for block in result.query.abilities:
                    for ab in block.abilities:
                        aid = int(ab.ability_id)
                        if aid not in basic:
                            self._baneling_morph_ability_id = aid
                            return aid
            except Exception as exc:
                logger.debug(f"baneling morph ability query failed: {exc}")

        try:
            ut = bot.game_data.units[UnitTypeId.BANELING.value]
            raw = int(getattr(ut._proto, "ability_id", 0) or 0)
            if raw > 0:
                self._baneling_morph_ability_id = raw
                return raw
        except Exception:
            pass

        # Enum fallbacks (stale on current ladder / AI Arena builds).
        for ab in (
            AbilityId.MORPHTOBANELING_BANELING,
            AbilityId.MORPHZERGLINGTOBANELING_BANELING,
        ):
            try:
                return int(ab.value)
            except Exception:
                continue
        return 4121

    def _issue_baneling_morph(
        self, bot: Any, ling: Any, ability_id: int
    ) -> bool:
        """Issue Baneling morph with a patch-accurate raw ability id.

        ``UnitCommand`` asserts ``ability in AbilityId``; unknown live ids
        (4119) map to ``NULL_NULL`` via ``AbilityId._missing_``. Build the
        command without ``__init__`` and duck-type ``.value`` for
        ``combine_actions``.
        """
        do = getattr(bot, "do", None)
        if do is None:
            return False
        cmd = object.__new__(UnitCommand)
        cmd.ability = _RawAbilityId(int(ability_id))
        cmd.unit = ling
        cmd.target = None
        cmd.queue = False
        try:
            result = do(cmd)
        except Exception:
            # Last resort: enum 4121 / 80 for older data builds.
            try:
                result = do(
                    UnitCommand(AbilityId.MORPHTOBANELING_BANELING, ling)
                )
            except Exception:
                return False
        return result is not False

    @staticmethod
    def _baneling_morph_candidates(
        lings: List[Any],
        bot: Any,
        *,
        reserve: int,
        latched: Set[int],
    ) -> List[Any]:
        """
        L46: morph home / near-base Lings only — never tip bodies in the
        enemy base (those must stay as Zerglings on the objective).
        """
        if len(lings) <= int(reserve):
            return []
        from src.runtime.mining_controller import _iter_townhalls

        halls = _iter_townhalls(bot)
        enemy = _enemy_start_point(bot)
        # Soft keep-out: do not morph Lings already deep in their base.
        enemy_keep = 35.0

        def _home_dist(ling: Any) -> float:
            pos = getattr(ling, "position", None)
            if not isinstance(pos, Point2):
                return 0.0
            best = float("inf")
            for th in halls:
                th_pos = getattr(th, "position", None)
                if not isinstance(th_pos, Point2):
                    continue
                try:
                    best = min(best, float(pos.distance_to(th_pos)))
                except (TypeError, ValueError):
                    continue
            return 0.0 if best == float("inf") else best

        def _near_enemy(ling: Any) -> bool:
            if not isinstance(enemy, Point2):
                return False
            pos = getattr(ling, "position", None)
            if not isinstance(pos, Point2):
                return False
            try:
                return float(pos.distance_to(enemy)) <= enemy_keep
            except (TypeError, ValueError):
                return False

        pool = [
            ling
            for ling in lings
            if int(getattr(ling, "tag", -1)) not in latched
            and not _near_enemy(ling)
        ]
        # Closest-to-Hatch first; reserve is vs total ready Lings (tip may be
        # the ones we refused to morph near the enemy).
        pool.sort(key=_home_dist)
        can_take = max(0, len(lings) - int(reserve))
        return pool[:can_take]

    async def _morph_banelings(self, bot: Any, count: int = 1) -> None:
        """Morph up to ``count`` Zerglings into Banelings (25/25 each)."""
        n = max(1, int(count))
        minerals = int(getattr(bot, "minerals", 0) or 0)
        vespene = int(getattr(bot, "vespene", 0) or 0)
        cost_m, cost_v, _ = _train_cost(UnitTypeId.BANELING)

        units = getattr(bot, "units", None)
        if units is None:
            return
        try:
            lings = list(units(UnitTypeId.ZERGLING).ready)
        except Exception:
            try:
                lings = [
                    u
                    for u in list(units)
                    if getattr(u, "type_id", None) == UnitTypeId.ZERGLING
                    and bool(getattr(u, "is_ready", True))
                ]
            except TypeError:
                return
        # Leave a thin ling screen; never morph the last few. With a fat gas
        # bank after crush, reserve 2 so morph can start (iter31: 0 Banelings).
        reserve = 2 if vespene >= 100 else 4
        latched = set(self._baneling_morph_until)
        available = self._baneling_morph_candidates(
            lings, bot, reserve=reserve, latched=latched
        )
        if not available:
            return
        ability_id = await self._resolve_baneling_morph_ability_id(
            bot, available[0]
        )
        to_morph = []
        for ling in available:
            if len(to_morph) >= n:
                break
            if minerals < cost_m or vespene < cost_v:
                break
            to_morph.append(ling)
            minerals -= cost_m
            vespene -= cost_v
        if not to_morph:
            return
        morph_tags: Set[int] = set()
        for ling in to_morph:
            try:
                morph_tags.add(int(ling.tag))
            except (TypeError, ValueError):
                continue
        self._strip_pending_actions_for_tags(bot, morph_tags)
        issued = 0
        loop = self._game_loop(bot)
        for ling in to_morph:
            if self._issue_baneling_morph(bot, ling, ability_id):
                issued += 1
                try:
                    tag = int(ling.tag)
                except (TypeError, ValueError):
                    continue
                # Baneling morph ~20s game time; keep combat off the body.
                self._baneling_morph_until[tag] = loop + _BANELING_MORPH_LATCH_LOOPS
            else:
                pass
        try:
            self.combat.baneling_morph_tags = set(self._baneling_morph_until)
            ids = set(getattr(self.combat, "baneling_morph_ability_ids", set()) or set())
            ids.add(int(ability_id))
            ids.update(_BANELING_MORPH_ABILITY_FALLBACKS)
            self.combat.baneling_morph_ability_ids = ids
        except Exception:
            pass
        if issued == 0 and to_morph:
            # Force re-resolve next frame (cached id may be wrong).
            self._baneling_morph_ability_id = None
            await self._intent_warn(
                bot,
                f"baneling morph issued 0/{len(to_morph)} "
                f"(nest up, bank ok, ability_id={ability_id})",
            )

    async def _inject(self, bot: Any) -> None:
        queens = bot.units(UnitTypeId.QUEEN).ready
        if not queens or not bot.townhalls:
            return
        # Inject every queen that has energy (one step can cover main + natural).
        for queen in queens:
            if queen.energy < INJECT_ENERGY_COST:
                continue
            hatch = bot.townhalls.closest_to(queen)
            self._do(bot, queen(AbilityId.EFFECT_INJECTLARVA, hatch))

    def _iter_overlords(self, bot: Any) -> List[Any]:
        units = getattr(bot, "units", None)
        if units is None:
            return []
        try:
            return list(units(UnitTypeId.OVERLORD))
        except Exception:
            try:
                return [
                    u
                    for u in list(units)
                    if getattr(u, "type_id", None) == UnitTypeId.OVERLORD
                ]
            except TypeError:
                return []

    def _iter_overseers(self, bot: Any) -> List[Any]:
        units = getattr(bot, "units", None)
        if units is None:
            return []
        try:
            return list(units(UnitTypeId.OVERSEER))
        except Exception:
            try:
                return [
                    u
                    for u in list(units)
                    if getattr(u, "type_id", None) == UnitTypeId.OVERSEER
                ]
            except TypeError:
                return []

    async def _morph_overseers(self, bot: Any, count: int = 1) -> None:
        """Morph Overlords → Overseers (L43 detection vs cloak / burrow)."""
        n = max(1, int(count))
        cost_m, cost_v, _ = _train_cost(UnitTypeId.OVERSEER)
        minerals = int(getattr(bot, "minerals", 0) or 0)
        vespene = int(getattr(bot, "vespene", 0) or 0)
        # Need Lair (or Hive) tech.
        structures = getattr(bot, "structures", None)
        lair_ready = False
        if structures is not None:
            try:
                for s in list(structures):
                    tid = getattr(s, "type_id", None)
                    name = str(getattr(tid, "name", tid) or "").upper()
                    if name in ("LAIR", "HIVE") and bool(
                        getattr(s, "is_ready", True)
                    ):
                        lair_ready = True
                        break
            except TypeError:
                lair_ready = False
        if not lair_ready:
            return
        ols = self._iter_overlords(bot)
        # Prefer non-scout OLs so the natural perch survives when possible.
        scout_tag = self._scout_overlord_tag or self._ol_natural_tag
        ordered = sorted(
            ols,
            key=lambda u: (
                0
                if int(getattr(u, "tag", -1)) != int(scout_tag or -2)
                else 1,
                int(getattr(u, "tag", 0)),
            ),
        )
        morphed = 0
        for ol in ordered:
            if morphed >= n:
                break
            if minerals < cost_m or vespene < cost_v:
                break
            # Skip already morphing / cocoons.
            tid = getattr(ol, "type_id", None)
            if tid == UnitTypeId.OVERLORDCOCOON:
                continue
            try:
                self._do(bot, ol(AbilityId.MORPH_OVERSEER))
            except Exception:
                try:
                    morph = getattr(ol, "morph", None)
                    if callable(morph):
                        self._do(bot, morph(UnitTypeId.OVERSEER))
                    else:
                        continue
                except Exception:
                    continue
            minerals -= cost_m
            vespene -= cost_v
            morphed += 1

    def _keep_overlords_on_tank_army(self, bot: Any) -> None:
        """
        L50: park spare Overlords around a visible Siege Tank ball for vision.

        Natural perch stays on expo watch; flanks / proxy / extras take the
        standoff ring. Ground-AA evade in ``_direct_scout_overlords`` still
        peels first when a Marine / Turret reaches them.
        """
        scout = getattr(getattr(bot, "kernel", None), "scout", None)
        if scout is None or not bool(getattr(scout, "enemy_siege_tanks", False)):
            return
        hostiles: List[Any] = []
        for group_name in ("enemy_units", "enemy_structures"):
            group = getattr(bot, group_name, None)
            if group is None:
                continue
            try:
                hostiles.extend(list(group))
            except TypeError:
                continue
        tanks = list_enemy_siege_tanks(hostiles)
        if not tanks:
            return
        center = tank_army_centroid(hostiles)
        if center is None:
            return
        own = _centroid(
            [
                u
                for u in (list(getattr(bot, "units", []) or []))
                if getattr(u, "type_id", None)
                in (
                    UnitTypeId.ZERGLING,
                    UnitTypeId.BANELING,
                    UnitTypeId.ROACH,
                )
            ]
        ) or _pos(getattr(bot, "start_location", None))
        posts = tank_vision_ol_posts(center, facing_from=own)
        if not posts:
            return
        ols = self._iter_overlords(bot)
        if not ols:
            return
        nat_tag = self._ol_natural_tag
        # Prefer non-natural OLs so the expo perch survives.
        candidates = [
            ol
            for ol in ols
            if nat_tag is None or int(getattr(ol, "tag", -1)) != int(nat_tag)
        ]
        if not candidates:
            candidates = list(ols)
        for i, ol in enumerate(candidates):
            dest = posts[i % len(posts)]
            evade = overlord_evade_ground_aa(bot, ol)
            if evade is not None:
                self._move_ol_if_far(bot, ol, evade, thresh=1.0)
                continue
            self._move_ol_if_far(bot, ol, dest, thresh=3.0)

    def _keep_overseers_with_army(self, bot: Any) -> None:
        """
        L43: keep Overseers with the army, outside enemy anti-air range.

        Follow the army centroid (slightly behind toward home). Never sit in
        Marine / Stalker / Hydra / turret AA — detection stays useful only if
        the Overseer lives. Emergency ground-AA evade still peels first.
        """
        overs = self._iter_overseers(bot)
        if not overs:
            return
        from src.runtime.stub_combat_controller import (
            _centroid,
            _is_army_unit,
            _is_morphing_baneling,
            own_army_park_point,
        )

        army: List[Any] = []
        units = getattr(bot, "units", None)
        if units is not None:
            try:
                for u in list(units):
                    if _is_army_unit(u) and not _is_morphing_baneling(u):
                        army.append(u)
            except TypeError:
                army = []
        army_cen = _centroid(army) if army else None
        if army_cen is None:
            army_cen = own_army_park_point(bot) or _pos(
                getattr(bot, "start_location", None)
            )
        if army_cen is None:
            return
        home = _pos(getattr(bot, "start_location", None))
        hostiles: List[Any] = []
        for group_name in ("enemy_units", "enemy_structures"):
            group = getattr(bot, group_name, None)
            if group is None:
                continue
            try:
                hostiles.extend(list(group))
            except TypeError:
                continue
        dest = overseer_army_follow_point(
            army_cen,
            home=home if isinstance(home, Point2) else None,
            hostiles=hostiles,
        )
        for ov in overs:
            evade = overlord_evade_ground_aa(bot, ov)
            if evade is not None:
                self._move_ol_if_far(bot, ov, evade, thresh=1.0)
                continue
            self._move_ol_if_far(bot, ov, dest, thresh=3.0)

    def _ol_by_tag(self, ols: Sequence[Any], tag: Optional[int]) -> Optional[Any]:
        if tag is None:
            return None
        for ol in ols:
            if int(getattr(ol, "tag", -1)) == int(tag):
                return ol
        return None

    def _assign_overlord_roles(self, ols: List[Any]) -> Dict[str, Any]:
        """
        Sticky role → Overlord mapping.

        Order by tag (opening OL first): natural → proxy → flank0 → flank1.
        """
        by_tag = sorted(ols, key=lambda u: int(getattr(u, "tag", 0)))
        assigned_tags: Set[int] = set()
        roles: Dict[str, Any] = {
            "natural": None,
            "proxy": None,
            "flank0": None,
            "flank1": None,
        }

        def _claim(role: str, sticky: Optional[int]) -> Optional[Any]:
            ol = self._ol_by_tag(by_tag, sticky)
            if ol is not None:
                assigned_tags.add(int(ol.tag))
                roles[role] = ol
                return ol
            for cand in by_tag:
                t = int(getattr(cand, "tag", 0))
                if t in assigned_tags:
                    continue
                assigned_tags.add(t)
                roles[role] = cand
                return cand
            return None

        nat = _claim("natural", self._ol_natural_tag)
        self._ol_natural_tag = int(nat.tag) if nat is not None else None
        self._scout_overlord_tag = self._ol_natural_tag

        proxy = _claim("proxy", self._ol_proxy_tag)
        self._ol_proxy_tag = int(proxy.tag) if proxy is not None else None

        new_flanks: List[Optional[int]] = []
        for i, role in enumerate(("flank0", "flank1")):
            sticky = self._ol_flank_tags[i] if i < len(self._ol_flank_tags) else None
            fl = _claim(role, sticky)
            new_flanks.append(int(fl.tag) if fl is not None else None)
        self._ol_flank_tags = new_flanks
        return roles

    def _ol_distance(self, ol: Any, dest: Any) -> float:
        try:
            return float(ol.distance_to(dest))
        except Exception:
            pos = _pos(ol)
            return float(pos.distance_to(dest)) if pos is not None else 999.0

    def _move_ol_if_far(self, bot: Any, ol: Any, dest: Any, *, thresh: float = 2.5) -> None:
        if ol is None or dest is None:
            return
        if self._ol_distance(ol, dest) > thresh:
            self._do(bot, ol.move(dest))

    def _leave_natural_for_perch(
        self, bot: Any, ol: Any, perch: Any, *, loop: int
    ) -> None:
        """End the peek and always re-issue a move onto the safe perch."""
        self._natural_checking = False
        self._natural_peek_start_loop = -1
        self._natural_check_next_loop = loop + NATURAL_CHECK_INTERVAL_LOOPS
        if perch is not None:
            # Force the order — if_far would no-op when perch ≈ natural.
            self._do(bot, ol.move(perch))

    def _direct_natural_overlord(
        self, bot: Any, ol: Any, plan_natural: Any, loop: int
    ) -> None:
        """
        Scout the enemy expansion, then park on unpathable / cliff nearby.

        Periodic peeks fly to the natural, then **must** return to the perch —
        never idle permanently above the expansion (that gets OLs sniped).
        """
        if ol is None or plan_natural is None:
            return
        natural = plan_natural.natural
        perch = natural_perch_or_fallback(bot, natural, plan_natural.perch)
        if not plan_natural.needs_periodic_check:
            self._move_ol_if_far(bot, ol, perch, thresh=1.0)
            return

        dist_nat = self._ol_distance(ol, natural) if natural is not None else 999.0
        dist_perch = self._ol_distance(ol, perch) if perch is not None else 999.0

        if self._natural_checking:
            if self._natural_peek_start_loop < 0:
                self._natural_peek_start_loop = loop
            peeked_long_enough = (
                loop - int(self._natural_peek_start_loop)
                >= self._NATURAL_PEEK_MAX_LOOPS
            )
            arrived = dist_nat <= self._NATURAL_PEEK_ARRIVE_DIST
            if arrived or peeked_long_enough:
                self._leave_natural_for_perch(bot, ol, perch, loop=loop)
            else:
                self._move_ol_if_far(bot, ol, natural, thresh=1.5)
            return

        if loop >= int(self._natural_check_next_loop):
            self._natural_checking = True
            self._natural_peek_start_loop = loop
            self._move_ol_if_far(bot, ol, natural, thresh=1.5)
            return

        # Between peeks: if we are still floating on/near the expand, yank
        # toward the unpathable perch every frame (do not trust if_far alone).
        stuck_on_expand = dist_nat <= self._NATURAL_STUCK_ON_EXPAND_DIST
        if stuck_on_expand or dist_perch > 1.5:
            if perch is not None:
                self._do(bot, ol.move(perch))
            return
        self._move_ol_if_far(bot, ol, perch, thresh=1.0)

    def _direct_proxy_overlord(
        self, bot: Any, ol: Any, waypoints: Sequence[Any]
    ) -> None:
        if ol is None or not waypoints:
            return
        idx = int(self._proxy_wp_idx) % len(waypoints)
        dest = waypoints[idx]
        if self._ol_distance(ol, dest) <= 3.0:
            self._proxy_wp_idx = (idx + 1) % len(waypoints)
            dest = waypoints[self._proxy_wp_idx]
        self._move_ol_if_far(bot, ol, dest)

    def _direct_scout_overlords(self, bot: Any) -> None:
        """Assign Overlord roles and keep them on scout posts / retreat home."""
        ols = self._iter_overlords(bot)
        if not ols:
            self._ol_natural_tag = None
            self._ol_proxy_tag = None
            self._ol_flank_tags = [None, None]
            self._scout_overlord_tag = None
            return

        main_cleared = bool(
            getattr(self.combat, "enemy_main_cleared", False)
        )
        checked = getattr(self.combat, "_search_checked", None)
        plan = plan_overlord_scouting(
            bot,
            enemy_main_cleared=main_cleared,
            checked_expansions=checked if isinstance(checked, set) else None,
        )
        roles = self._assign_overlord_roles(ols)
        loop = self._game_loop(bot)

        if plan.retreat:
            for ol in ols:
                self._move_ol_if_far(bot, ol, plan.home_retreat)
            return

        # Ground AA (Stalker / Queen / Marine / spore…): peel to nearest
        # unpathable / high ground outside weapon range before scout orders.
        evading: Set[int] = set()
        for ol in ols:
            evade = overlord_evade_ground_aa(bot, ol)
            if evade is None:
                continue
            self._move_ol_if_far(bot, ol, evade, thresh=1.0)
            evading.add(int(getattr(ol, "tag", -1)))

        def _busy(ol: Any) -> bool:
            return ol is None or int(getattr(ol, "tag", -1)) in evading

        # After enemy main falls: free Overlords peek expansion sites for
        # hidden bases (army sweeps the same queue). Keep one on proxy.
        search_wps = list(plan.expansion_search or [])
        if search_wps and main_cleared:
            searchers = [
                roles.get(r)
                for r in ("natural", "flank0", "flank1")
                if roles.get(r) is not None
            ]
            for i, ol in enumerate(searchers):
                if _busy(ol):
                    continue
                if i < len(search_wps):
                    self._move_ol_if_far(bot, ol, search_wps[i])
            proxy = roles.get("proxy")
            if not _busy(proxy):
                self._direct_proxy_overlord(
                    bot, proxy, plan.proxy_patrol_waypoints
                )
            return

        nat = roles.get("natural")
        if nat is not None and _busy(nat) and self._natural_checking:
            # Resuming the peek after the dodge would fly straight back into
            # the same AA over the expansion (evade ↔ peek ping-pong).
            self._natural_checking = False
            self._natural_peek_start_loop = -1
            self._natural_check_next_loop = loop + NATURAL_CHECK_INTERVAL_LOOPS
        if not _busy(nat):
            self._direct_natural_overlord(bot, nat, plan.natural, loop)

        proxy = roles.get("proxy")
        if not _busy(proxy):
            self._direct_proxy_overlord(bot, proxy, plan.proxy_patrol_waypoints)

        if plan.enemy_race == "Zerg":
            # Choke posts are already filtered away from main/natural; assign
            # in order (mid-map first). Never reuse the natural perch.
            posts = list(plan.zerg_posts)
            nat_perch = (
                getattr(plan.natural, "perch", None)
                if plan.natural is not None
                else None
            )
            extra: List[Any] = []
            for p in posts:
                if nat_perch is not None:
                    try:
                        if float(p.distance_to(nat_perch)) < 12.0:
                            continue
                    except Exception:
                        pass
                extra.append(p)
            for i, role in enumerate(("flank0", "flank1")):
                ol = roles.get(role)
                if _busy(ol):
                    continue
                if i < len(extra):
                    self._move_ol_if_far(bot, ol, extra[i])
        else:
            for i, role in enumerate(("flank0", "flank1")):
                ol = roles.get(role)
                if _busy(ol):
                    continue
                if i < len(plan.flank_perches):
                    self._move_ol_if_far(bot, ol, plan.flank_perches[i])

    async def _research(self, bot: Any, upgrade_id) -> None:
        """Research via BotAI.research when affordable and not already started."""
        already = getattr(bot, "already_pending_upgrade", None)
        if callable(already):
            try:
                if float(already(upgrade_id) or 0.0) > 0.0:
                    return
            except Exception:
                pass
        can_afford = getattr(bot, "can_afford", None)
        if callable(can_afford) and not can_afford(upgrade_id):
            return
        research = getattr(bot, "research", None)
        if callable(research):
            try:
                research(upgrade_id)
            except Exception as exc:
                logger.debug(f"research({upgrade_id}) failed: {exc}")


def _train_cost(unit_type: UnitTypeId) -> tuple:
    """(minerals, vespene, supply) for one production order (one larva / queen)."""
    # Hardcoded Zerg commons — avoids relying on live GameData in unit tests.
    table = {
        UnitTypeId.DRONE: (50, 0, 1),
        UnitTypeId.OVERLORD: (100, 0, 0),
        UnitTypeId.ZERGLING: (50, 0, 2),  # one larva → two lings
        UnitTypeId.QUEEN: (150, 0, 2),
        UnitTypeId.ROACH: (75, 25, 2),
        UnitTypeId.HYDRALISK: (100, 50, 2),
        UnitTypeId.BANELING: (25, 25, 0),  # morph from zergling; supply already paid
        UnitTypeId.OVERSEER: (50, 50, 0),  # morph from Overlord; supply already paid
    }
    return table.get(unit_type, (50, 0, 1))


def _pos(obj: Any) -> Optional[Point2]:
    if obj is None:
        return None
    if isinstance(obj, Point2):
        return obj
    pos = getattr(obj, "position", None)
    if isinstance(pos, Point2):
        return pos
    if hasattr(obj, "x") and hasattr(obj, "y"):
        return Point2((float(obj.x), float(obj.y)))
    return None


def _max_extractors_for(bot: Any) -> int:
    """Strategy pipeline cap (``bot._max_extractors``), else global max."""
    try:
        n = int(getattr(bot, "_max_extractors", _MAX_EXTRACTORS) or _MAX_EXTRACTORS)
    except (TypeError, ValueError):
        n = _MAX_EXTRACTORS
    return max(1, min(n, _MAX_EXTRACTORS))


def _distance(a: Any, b: Any) -> float:
    pa, pb = _pos(a), _pos(b)
    if pa is None or pb is None:
        return float("inf")
    return float(pa.distance_to(pb))


def _dist_point_to_segment(p: Point2, a: Point2, b: Point2) -> float:
    """Distance from point ``p`` to segment ``a``–``b``."""
    abx, aby = b.x - a.x, b.y - a.y
    apx, apy = p.x - a.x, p.y - a.y
    denom = abx * abx + aby * aby
    if denom <= 1e-9:
        return float(p.distance_to(a))
    t = max(0.0, min(1.0, (apx * abx + apy * aby) / denom))
    proj = Point2((a.x + t * abx, a.y + t * aby))
    return float(p.distance_to(proj))


def _mineral_centroid(minerals: Sequence[Any]) -> Optional[Point2]:
    pts = [p for p in (_pos(m) for m in minerals) if p is not None]
    if not pts:
        return None
    return Point2(
        (
            sum(p.x for p in pts) / len(pts),
            sum(p.y for p in pts) / len(pts),
        )
    )


def _blocks_hatch_resource_corridor(
    pos_p: Point2,
    hatch_p: Point2,
    resource_p: Point2,
    *,
    clearance: float,
    extra_near: Sequence[Point2] = (),
) -> bool:
    """True if ``pos_p`` sits on the hatch→resource drone corridor."""
    if hatch_p.distance_to(resource_p) <= 1e-3:
        return False
    abx = resource_p.x - hatch_p.x
    aby = resource_p.y - hatch_p.y
    denom = abx * abx + aby * aby
    t = ((pos_p.x - hatch_p.x) * abx + (pos_p.y - hatch_p.y) * aby) / denom
    # Between hatch and resource (not behind hatch, not deep past it).
    if 0.08 <= t <= 1.05:
        if _dist_point_to_segment(pos_p, hatch_p, resource_p) <= clearance:
            return True
    for ep in extra_near:
        if float(pos_p.distance_to(ep)) < clearance:
            return True
    return False


def blocks_mineral_worker_path(
    pos: Any,
    *,
    hatch: Any,
    minerals: Sequence[Any],
    clearance: float = _MINERAL_PATH_CLEARANCE,
) -> bool:
    """
    True if a structure at ``pos`` would sit on the hatch↔mineral drone path.

    Buildings between the Hatchery and the mineral line choke income. Pool /
    nest / warren / evo placement must reject these cells. Extractors (on
    geysers) and Hatchery expands use other code paths.
    """
    pos_p = _pos(pos)
    hatch_p = _pos(hatch)
    if pos_p is None or hatch_p is None:
        return False
    mineral_pts = [p for p in (_pos(m) for m in minerals) if p is not None]
    if not mineral_pts:
        return False
    mineral_c = _mineral_centroid(mineral_pts)
    if mineral_c is None:
        return False
    return _blocks_hatch_resource_corridor(
        pos_p,
        hatch_p,
        mineral_c,
        clearance=clearance,
        extra_near=mineral_pts,
    )


def blocks_gas_worker_path(
    pos: Any,
    *,
    hatch: Any,
    gas: Any,
    clearance: float = _GAS_PATH_CLEARANCE,
) -> bool:
    """
    True if a structure at ``pos`` would sit on the hatch↔geyser drone path.

    Same income rule as minerals: never wall the gas corridor with pool /
    nest / warren / evo. Extractors themselves sit on the geyser (other path).
    """
    pos_p = _pos(pos)
    hatch_p = _pos(hatch)
    gas_p = _pos(gas)
    if pos_p is None or hatch_p is None or gas_p is None:
        return False
    return _blocks_hatch_resource_corridor(
        pos_p,
        hatch_p,
        gas_p,
        clearance=clearance,
        extra_near=(gas_p,),
    )


def blocks_base_worker_paths(
    pos: Any,
    *,
    hatch: Any,
    minerals: Sequence[Any] = (),
    gas: Any = None,
    mineral_clearance: float = _MINERAL_PATH_CLEARANCE,
    gas_clearance: float = _GAS_PATH_CLEARANCE,
) -> bool:
    """True if ``pos`` blocks the mineral line and/or the gas corridor."""
    if blocks_mineral_worker_path(
        pos, hatch=hatch, minerals=minerals, clearance=mineral_clearance
    ):
        return True
    if gas is not None and blocks_gas_worker_path(
        pos, hatch=hatch, gas=gas, clearance=gas_clearance
    ):
        return True
    return False


def _base_entrance_point(bot: Any, hatch: Point2) -> Point2:
    """Approximate the main-base entrance (ramp), else direction toward the enemy."""
    ramp = getattr(bot, "main_base_ramp", None)
    if ramp is not None:
        for attr in ("bottom_center", "top_center", "barracks_in_mid"):
            pt = getattr(ramp, attr, None)
            if pt is not None:
                return Point2((float(pt.x), float(pt.y)))
    enemy = getattr(bot, "enemy_start_locations", None) or []
    if enemy:
        return Point2((float(enemy[0].x), float(enemy[0].y)))
    return hatch


def _local_minerals(bot: Any, hatch: Point2, max_dist: float = 15.0) -> List[Any]:
    fields = getattr(bot, "mineral_field", None)
    if not fields:
        return []
    return [m for m in list(fields) if _distance(m, hatch) <= max_dist]


def _iter_structures(bot: Any) -> List[Any]:
    structs = getattr(bot, "structures", None)
    if not structs:
        return []
    try:
        return list(structs)
    except TypeError:
        return []


def geyser_has_vespene(geyser: Any, *, min_contents: float = 1.0) -> bool:
    """False when the geyser is exhausted (or reports empty contents)."""
    raw = getattr(geyser, "vespene_contents", None)
    if raw is None:
        # Missing attribute → assume still mineable (tests / fog).
        return True
    try:
        return float(raw) >= float(min_contents)
    except (TypeError, ValueError):
        return True


def select_home_extractor_geyser(
    geysers: Sequence[Any],
    *,
    hatch: Any,
    entrance: Any,
    gas_buildings: Iterable[Any] = (),
    max_dist: float = _LOCAL_GEYSER_MAX_DIST,
    require_vespene: bool = True,
) -> Optional[Any]:
    """
    Pick a free geyser at one hatch.

    Only considers geysers within ``max_dist`` of the hatch. Prefers the geyser
    furthest from the base entrance (back geyser first). Skips depleted geysers
    when ``require_vespene`` is set.
    """
    occupied = list(gas_buildings)
    local = []
    for geyser in geysers:
        if _distance(geyser, hatch) > max_dist:
            continue
        if require_vespene and not geyser_has_vespene(geyser):
            continue
        if any(_distance(geyser, gas) <= 1.0 for gas in occupied):
            continue
        local.append(geyser)
    if not local:
        return None
    return max(local, key=lambda g: _distance(g, entrance))


def select_next_extractor_geyser(
    bot: Any,
    geysers: Sequence[Any],
    *,
    gas_buildings: Iterable[Any] = (),
    max_dist: float = _LOCAL_GEYSER_MAX_DIST,
) -> Optional[Any]:
    """
    Next free non-depleted geyser at any owned townhall.

    Prefers bases that currently have fewer gas buildings (take the natural's
    pair after the main is saturated / dry).
    """
    townhalls = list(getattr(bot, "townhalls", None) or [])
    if not townhalls:
        start = getattr(bot, "start_location", None)
        if start is None:
            return None
        entrance = _base_entrance_point(bot, start)
        return select_home_extractor_geyser(
            geysers,
            hatch=start,
            entrance=entrance,
            gas_buildings=gas_buildings,
            max_dist=max_dist,
        )

    occupied = list(gas_buildings)

    def _gas_at(hatch: Any) -> int:
        hp = _pos(hatch) or getattr(hatch, "position", None)
        if hp is None:
            return 0
        return sum(1 for g in occupied if _distance(g, hp) <= max_dist)

    # Fewer existing extractors first; stable by distance to start.
    start = getattr(bot, "start_location", None)

    def _key(th: Any) -> Tuple[int, float]:
        hp = _pos(th) or getattr(th, "position", None)
        d = float(hp.distance_to(start)) if hp is not None and start is not None else 0.0
        return (_gas_at(th), d)

    for th in sorted(townhalls, key=_key):
        hatch = _pos(th) or getattr(th, "position", None)
        if hatch is None:
            continue
        entrance = _base_entrance_point(bot, hatch)
        picked = select_home_extractor_geyser(
            geysers,
            hatch=hatch,
            entrance=entrance,
            gas_buildings=occupied,
            max_dist=max_dist,
        )
        if picked is not None:
            return picked
    return None


def _main_ramp_bottom(bot: Any) -> Optional[Point2]:
    """Outside foot of the main-base ramp — naturals sit just past this."""
    ramp = getattr(bot, "main_base_ramp", None)
    if ramp is None:
        return None
    for attr in ("bottom_center", "top_center"):
        pt = _pos(getattr(ramp, attr, None))
        if pt is not None:
            return pt
    return None


def _expansion_candidates(bot: Any) -> List[Point2]:
    candidates: List[Point2] = []
    raw = getattr(bot, "expansion_locations_list", None)
    if raw:
        try:
            for loc in list(raw):
                p = _pos(loc)
                if p is not None:
                    candidates.append(p)
        except TypeError:
            pass
    if candidates:
        return candidates
    raw_dict = getattr(bot, "expansion_locations", None)
    if isinstance(raw_dict, dict):
        for loc in raw_dict.keys():
            p = _pos(loc)
            if p is not None:
                candidates.append(p)
    return candidates


_ENEMY_TOWNHALL_TYPES = {
    UnitTypeId.HATCHERY,
    UnitTypeId.LAIR,
    UnitTypeId.HIVE,
    UnitTypeId.NEXUS,
    UnitTypeId.COMMANDCENTER,
    UnitTypeId.ORBITALCOMMAND,
    UnitTypeId.PLANETARYFORTRESS,
    UnitTypeId.COMMANDCENTERFLYING,
    UnitTypeId.ORBITALCOMMANDFLYING,
}


def _iter_enemy_townhalls(bot: Any) -> List[Any]:
    out: List[Any] = []
    for attr in ("enemy_structures", "enemy_units"):
        group = getattr(bot, attr, None)
        if group is None:
            continue
        try:
            items = list(group)
        except TypeError:
            continue
        for u in items:
            if getattr(u, "type_id", None) in _ENEMY_TOWNHALL_TYPES:
                out.append(u)
            elif bool(getattr(u, "is_townhall", False)) is True:
                out.append(u)
    return out


def expansion_site_enemy_occupied(
    bot: Any, pos: Point2, *, radius: float = _EXPAND_OCCUPIED_RADIUS
) -> bool:
    """True when a visible enemy townhall sits on this expansion site."""
    for th in _iter_enemy_townhalls(bot):
        tp = _pos(th)
        if tp is not None and float(pos.distance_to(tp)) <= float(radius):
            return True
    return False


def expansion_map_occupancy(bot: Any) -> Tuple[int, int]:
    """
    ``(total_expansion_slots, enemy_occupied_slots)``.

    Own bases are counted via ``townhall_count`` in WorldState — not here.
    """
    slots = _expansion_candidates(bot)
    if not slots:
        return 0, 0
    enemy_n = 0
    for site in slots:
        if expansion_site_enemy_occupied(bot, site):
            enemy_n += 1
    return len(slots), enemy_n


_QUEEN_ASSIGN_RADIUS = 18.0


def select_queen_train_hatch(bot: Any) -> Optional[Any]:
    """
    Idle hatchery with the fewest nearby Queens — one Queen per base.

    Avoids always training on ``townhalls.first`` (main), which stacked both
    Queens at home while the natural stayed uncovered.
    """
    ths = getattr(bot, "townhalls", None)
    if ths is None:
        return None
    try:
        ready = list(getattr(ths, "ready", ths) or [])
    except TypeError:
        return None
    if not ready:
        return None

    queens = []
    units = getattr(bot, "units", None)
    if units is not None:
        try:
            queens = list(units(UnitTypeId.QUEEN))
        except Exception:
            try:
                queens = [
                    u
                    for u in list(units)
                    if getattr(u, "type_id", None) == UnitTypeId.QUEEN
                ]
            except TypeError:
                queens = []

    def _queen_load(hatch: Any) -> int:
        hp = _pos(hatch)
        if hp is None:
            return 0
        n = 0
        for q in queens:
            qp = _pos(q)
            if qp is not None and float(qp.distance_to(hp)) <= _QUEEN_ASSIGN_RADIUS:
                n += 1
        return n

    idle = [h for h in ready if bool(getattr(h, "is_idle", True))]
    pool = idle if idle else list(ready)
    return min(pool, key=lambda h: (_queen_load(h), _distance(h, bot.start_location or h)))


def _enemy_start_point(bot: Any) -> Optional[Point2]:
    locs = getattr(bot, "enemy_start_locations", None) or []
    if locs:
        return _pos(locs[0])
    return None


def _natural_anchor(owned: Sequence[Point2], start: Point2, ramp_bottom: Optional[Point2]) -> Point2:
    """Owned expansion used as the hub for 3rd+ base siting (usually the natural)."""
    if len(owned) == 1:
        return owned[0]
    if ramp_bottom is not None:
        # Prefer the owned hatch closest to the ramp exit that is not the main.
        non_main = [p for p in owned if float(p.distance_to(start)) >= 10.0]
        pool = non_main or list(owned)
        return min(pool, key=lambda p: float(p.distance_to(ramp_bottom)))
    return max(owned, key=lambda p: float(p.distance_to(start)))


def ranked_expand_locations(
    bot: Any, *, min_dist_from_owned: float = 15.0
) -> List[Point2]:
    """
    All free expansion sites, best first.

    - 0–1 owned bases: natural past the main ramp, then other free spots.
    - 2+ owned bases: close to the natural hub, then far from the enemy start.
    """
    start = None
    owned: List[Point2] = []
    ths = getattr(bot, "townhalls", None)
    if ths is not None:
        try:
            for th in list(ths):
                p = _pos(th)
                if p is not None:
                    owned.append(p)
        except TypeError:
            try:
                p = _pos(getattr(ths, "first", None))
                if p is not None:
                    owned.append(p)
            except Exception:
                pass
    if owned:
        start = owned[0]
    if start is None:
        start = _pos(getattr(bot, "start_location", None))
    if start is None:
        return []

    free: List[Point2] = []
    for cand in _expansion_candidates(bot):
        if any(_distance(cand, o) < min_dist_from_owned for o in owned):
            continue
        # Enemy already took this site — never keep sending drones there.
        if expansion_site_enemy_occupied(bot, cand):
            continue
        free.append(cand)
    if not free:
        return []

    ramp_bottom = _main_ramp_bottom(bot)

    if len(owned) >= 2:
        hub = _natural_anchor(owned, start, ramp_bottom)
        enemy = _enemy_start_point(bot)

        def _third_key(p: Point2) -> Tuple[float, float]:
            return (
                float(p.distance_to(hub)),
                -float(p.distance_to(enemy)) if enemy is not None else 0.0,
            )

        return sorted(free, key=_third_key)

    if ramp_bottom is not None:

        def _nat_key(p: Point2) -> Tuple[int, float, float]:
            return (
                0
                if p.distance_to(start) >= ramp_bottom.distance_to(start) - 1.0
                else 1,
                float(p.distance_to(ramp_bottom)),
                float(p.distance_to(start)),
            )

        return sorted(free, key=_nat_key)
    return sorted(free, key=lambda p: float(p.distance_to(start)))


def select_expand_location(bot: Any, *, min_dist_from_owned: float = 15.0) -> Optional[Point2]:
    """
    Next free expansion (best of :func:`ranked_expand_locations`).

    - 0–1 owned bases: natural past the main ramp (closest to ramp bottom).
    - 2+ owned bases: close to the natural hub, then as far from the enemy
      start as possible (safe third/fourth).
    """
    ranked = ranked_expand_locations(bot, min_dist_from_owned=min_dist_from_owned)
    return ranked[0] if ranked else None


def spawning_pool_anchor(
    *,
    hatch: Any,
    gas: Any = None,
    minerals: Sequence[Any] = (),
    radius: float = _POOL_PERIMETER_RADIUS,
    samples: int = 16,
    # Legacy kwargs kept so old call sites / tests do not break on rename.
    along_gas_dist: float = 0.0,  # unused — pool no longer sits on gas path
    away_from_minerals: float = 0.0,  # unused — handled by corridor reject
) -> Point2:
    """
    Ideal pool spot: near the hatch, clear of mineral AND gas drone paths.

    Must not sit between Hatch↔minerals or Hatch↔geyser (both choke income).
    """
    del along_gas_dist, away_from_minerals
    return perimeter_building_anchor(
        hatch=hatch,
        gas=gas,
        minerals=minerals,
        existing=(),
        radius=radius,
        samples=samples,
        min_hatch_dist=min(radius, _PERIMETER_MIN_HATCH_DIST),
    )


def perimeter_building_anchor(
    *,
    hatch: Any,
    gas: Any = None,
    minerals: Sequence[Any] = (),
    existing: Sequence[Any] = (),
    radius: float = _PERIMETER_RADIUS,
    samples: int = 16,
    min_hatch_dist: float = _PERIMETER_MIN_HATCH_DIST,
) -> Point2:
    """
    Ideal spot for hatch-local tech: around the hatch, off mineral/gas paths.
    """
    hatch_p = _pos(hatch)
    assert hatch_p is not None
    gas_p = _pos(gas)
    mineral_pts = [p for p in (_pos(m) for m in minerals) if p is not None]
    mineral_c = _mineral_centroid(mineral_pts)
    existing_pts = [p for p in (_pos(e) for e in existing) if p is not None]

    best_score = float("-inf")
    best = hatch_p.offset((radius, 0.0)) if hasattr(hatch_p, "offset") else Point2(
        (hatch_p.x + radius, hatch_p.y)
    )
    found_clear = False

    for i in range(samples):
        ang = (2.0 * math.pi * i) / samples
        cand = Point2(
            (hatch_p.x + radius * math.cos(ang), hatch_p.y + radius * math.sin(ang))
        )
        if cand.distance_to(hatch_p) < min_hatch_dist:
            continue
        # Hard-reject income corridors when possible.
        blocked = blocks_base_worker_paths(
            cand, hatch=hatch_p, minerals=minerals, gas=gas
        )
        if blocked and found_clear:
            continue
        score = 0.0
        if blocked:
            score -= 100.0
        if mineral_c is not None:
            score += cand.distance_to(mineral_c)
            # Extra penalty if on the mineral side of the hatch.
            if cand.distance_to(mineral_c) < hatch_p.distance_to(mineral_c):
                score -= 8.0
        if gas_p is not None:
            score += 2.0 * _dist_point_to_segment(cand, hatch_p, gas_p)
            if cand.distance_to(gas_p) < hatch_p.distance_to(gas_p):
                score -= 8.0
        for ep in existing_pts:
            d = cand.distance_to(ep)
            if d < 3.0:
                score -= 15.0
            else:
                score += min(d, 8.0) * 0.25
        if (not blocked and not found_clear) or score > best_score:
            best_score = score
            best = cand
            if not blocked:
                found_clear = True
    return best
