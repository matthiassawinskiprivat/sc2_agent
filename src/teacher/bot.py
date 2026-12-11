"""python-sc2 BotAI host for the teacher kernel."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from loguru import logger
from sc2.bot_ai import BotAI
from sc2.data import Race
from sc2.ids.unit_typeid import UnitTypeId

from src.agent.commands import CommandType
from src.teacher.executor import TeacherExecutor
from src.teacher.kernel import TeacherKernel, TeacherStepResult
from src.teacher.scout import ScoutBlackboard, update_scout_from_bot
from src.teacher.strategy import make_switcher
from src.teacher.world_state import world_state_from_bot


_COMBAT_REASON_LABELS = {
    "ling_worker_pressure": "diving main for workers",
    "ling_flood_expanded": "flooding natural (enemy expanded)",
    "ling_flood_continue_main": "flooding main after FE cleared",
    "ling_runby_split": "run-by (2 scout + off-path pack)",
    "home_under_attack": "defending home",
    "drone_militia_defend": "drone militia all-in",
    "bane_tip_scout": "tip scout + home defense",
    "bane_wave_rebuild": "rebuilding wave at natural",
    "enemy_main_cleared": "mopping up",
    "known_enemy_building": "razing known buildings",
    "unprotected_expo": "harassing expo",
    "ling_flood_expo": "ling flood expo",
    "superior_push_main": "pushing main",
    "timing_push_main": "timing push main",
    "attack_gated_not_superior": "holding (not superior)",
    "defend_gate_hold_ramp": "holding home park",
    "no_combat_gate": "no combat gate",
}


def format_combat_status_chat(result: TeacherStepResult) -> Optional[str]:
    """Short combat status line for in-game chat (or None if no combat standing)."""
    combat = [
        c
        for c in (result.standing or [])
        if c.command_type in (CommandType.ATTACK, CommandType.DEFEND)
    ]
    if not combat:
        return None
    c0 = combat[0]
    tp = c0.target_pos
    where = (
        f"({float(tp.x):.0f},{float(tp.y):.0f})" if tp is not None else "(?,?)"
    )
    intent = result.army_intent
    reason_key = getattr(intent, "reason", None) or ""
    reason = _COMBAT_REASON_LABELS.get(
        reason_key, reason_key.replace("_", " ") if reason_key else "combat"
    )
    bits: list[str] = [
        str(result.strategy or "?"),
        c0.command_type.name,
        f"at {where}",
    ]
    if c0.force_forward:
        bits.append("full pack dive")
    if c0.detachment_size is not None:
        bits.append(f"tip {int(c0.detachment_size)}")
    if c0.rest_forward:
        bits.append("rest forward")
    bits.append(f"— {reason}")
    return " ".join(bits)


class TeacherBot(BotAI):
    """
    Thin BotAI: snapshot world/scout → TeacherKernel → TeacherExecutor.

    Optional ``force_enemy_walled`` is for tests / debug strategy switches.
    """

    def __init__(
        self,
        strategy: str = "ling_rush",
        strategies_dir: Optional[Path] = None,
        force_enemy_walled: Optional[bool] = None,
        max_steps: Optional[int] = None,
    ):
        super().__init__()
        # Unit methods return UnitCommand; we call bot.do once. Avoids the
        # default path where unit(ability) already do()'s then executor do()'s
        # a bool — and where Unit.__call__ KeyErrors on missing ability ids
        # (Baneling morph 4121 was silent-failing for many iters).
        self.unit_command_uses_self_do = True
        self._strategy_name = strategy
        self._strategies_dir = strategies_dir
        self._force_enemy_walled = force_enemy_walled
        self._max_steps = max_steps
        self.kernel: Optional[TeacherKernel] = None
        self.executor = TeacherExecutor()
        self._enemy_race = Race.Random
        # Last combat status pushed to in-game chat (debounce identical lines).
        self._last_combat_chat: Optional[str] = None

    async def on_start(self) -> None:
        switcher = make_switcher(self._strategy_name, directory=self._strategies_dir)
        scout = ScoutBlackboard(force_enemy_walled=self._force_enemy_walled)
        self.kernel = TeacherKernel(switcher=switcher, scout=scout)
        # Center on our base so the SC2 window shows the agent (FoW stays on).
        # Do not call debug_show_map here — it toggles full map reveal.
        start = getattr(self, "start_location", None)
        if start is not None:
            await self.client.move_camera(start)
        logger.info(
            f"TeacherBot started strategy={self._strategy_name} "
            f"map={getattr(self.game_info, 'map_name', '?')}"
        )

    async def on_step(self, iteration: int) -> None:
        if self.kernel is None:
            await self.on_start()
        assert self.kernel is not None

        if self._max_steps is not None and iteration >= int(self._max_steps):
            logger.info(f"TeacherBot smoke leave at iteration={iteration}")
            await self.client.leave()
            return

        scout = self.kernel.scout
        was_walled = bool(scout.enemy_walled)
        update_scout_from_bot(scout, self)
        if self._force_enemy_walled is not None:
            scout.force_enemy_walled = self._force_enemy_walled
        # Combat latches a collapsed ling wave → mid-game tech switch.
        if getattr(self.executor.combat, "army_crushed", False):
            if not scout.army_crushed:
                await self._intent_chat(
                    f"army crushed → tech switch "
                    f"(race={_race_name(scout.enemy_race)})"
                )
            scout.army_crushed = True
        # Timing wave has left home — unlock hard_defense / crushed switches.
        peak = int(getattr(self.executor.combat, "_attack_peak_ready", 0) or 0)
        if peak >= 6 and not scout.timing_wave_sent:
            scout.timing_wave_sent = True
            await self._intent_chat(
                f"timing wave sent (peak_ready={peak}) — tech switches armed"
            )
        # Enemy main townhall gone — army/OLs search hidden expansions.
        if getattr(self.executor.combat, "enemy_main_cleared", False):
            if not scout.enemy_main_cleared:
                await self._intent_chat(
                    "enemy main cleared — searching hidden bases"
                )
            scout.enemy_main_cleared = True
        if scout.effective_enemy_walled and not was_walled:
            await self._intent_chat(
                f"enemy wall detected (race={_race_name(scout.enemy_race)})"
            )
        if scout.enemy_roach_warren and not getattr(
            self, "_logged_roach_warren", False
        ):
            self._logged_roach_warren = True
            await self._intent_chat(
                "enemy Roach Warren spotted → roach_transition"
            )
        if scout.enemy_hard_defense and not getattr(
            self, "_logged_hard_defense", False
        ):
            self._logged_hard_defense = True
            army = _fmt_army_counts(scout.enemy_army_counts)
            extra = (
                " queen+drones"
                if getattr(scout, "enemy_queen_drone_ball", False)
                else ""
            )
            await self._intent_chat(
                f"hard defense → tech switch "
                f"(race={_race_name(scout.enemy_race)} army={army}{extra})"
            )
        if scout.enemy_dark_templar and not getattr(
            self, "_logged_dark_templar", False
        ):
            self._logged_dark_templar = True
            await self._intent_chat("DT spotted → Overseer")
        elif bool(getattr(scout, "enemy_cloak", False)) and not getattr(
            self, "_logged_enemy_cloak", False
        ):
            self._logged_enemy_cloak = True
            n = int(getattr(scout, "enemy_cloaked_count", 0) or 0)
            await self._intent_chat(
                f"cloak/burrow spotted → Overseer (cloaked≈{n})"
            )
        if scout.enemy_siege_tanks and not getattr(
            self, "_logged_siege_tanks", False
        ):
            self._logged_siege_tanks = True
            await self._intent_chat(
                "siege tanks → Overlord speed + hold ring / dive unsiege"
            )

        # Drop completed / destroyed once-locks before inventing pending, so a
        # wiped pool/warren does not look "in flight" to HAVE (E8 rebuild).
        self.executor._sync_build_issued(self)
        # Surface in-flight build orders so HAVE gaps close while the drone walks.
        pending_builds: dict = {}
        for name in self.executor._build_issued_at:
            try:
                tid = UnitTypeId[name]
            except KeyError:
                continue
            if self.executor._structure_count(self, tid) < 1:
                pending_builds[name] = 1
        self._teacher_pending_builds = pending_builds
        world = world_state_from_bot(self)
        # Goal ``when: enemy_expanded`` (ling flood vs FE) reads this flag.
        world.enemy_expanded = bool(scout.enemy_expanded)
        # Goal ``when: enemy_air`` (ling_rush Hydra AA on a mineral bank).
        world.enemy_air = bool(getattr(scout, "enemy_air", False))
        # Goal ``when: enemy_dark_templar`` (DT subset) / ``enemy_cloak`` (L43).
        world.enemy_dark_templar = bool(
            getattr(scout, "enemy_dark_templar", False)
        )
        world.enemy_cloak = bool(getattr(scout, "enemy_cloak", False)) or bool(
            world.enemy_dark_templar
        )
        world.enemy_cloaked_count = int(
            getattr(scout, "enemy_cloaked_count", 0) or 0
        )
        # Goal ``when: enemy_siege_tanks`` → Overlord speed + tank vision (L49).
        world.enemy_siege_tanks = bool(
            getattr(scout, "enemy_siege_tanks", False)
        )
        # Dual-gas unlock sticky once minerals > 500 (survives spend dips).
        from src.teacher.economy_planner import _DUAL_GAS_MINERALS

        if int(world.minerals or 0) > int(_DUAL_GAS_MINERALS):
            self._mineral_bank_gas_latched = True
        world.mineral_bank_gas_latched = bool(
            getattr(self, "_mineral_bank_gas_latched", False)
        )
        # Matchup compose reads visible enemy army from the scout blackboard.
        world.enemy_army_counts = dict(scout.enemy_army_counts or {})
        # Economy / army threat: home raid OR enemy combat advancing on us
        # → defense-only macro (army, no drones) and home DEFEND.
        try:
            from src.runtime.stub_combat_controller import (
                _is_enemy_combatant,
                bases_under_attack,
                enemy_attack_commit,
            )

            hostiles = list(self.enemy_units) + list(self.enemy_structures)
            threats = bases_under_attack(self, hostiles)
            combatants = [e for e in hostiles if _is_enemy_combatant(e)]
            own = getattr(self, "start_location", None)
            enemy = None
            starts = getattr(self, "enemy_start_locations", None) or []
            if starts:
                enemy = starts[0]
            from src.runtime.stub_combat_controller import enemy_combat_on_our_half

            advancing = enemy_attack_commit(
                combatants, own_start=own, enemy_start=enemy
            ) or enemy_combat_on_our_half(
                combatants, own_start=own, enemy_start=enemy
            )
            self.kernel.under_threat = bool(threats) or bool(advancing)
            self._sync_bane_hold_for_banelings()
        except Exception:
            self.kernel.under_threat = False
        world.under_threat = bool(self.kernel.under_threat)
        # E6 / L54: crushed wave → rebuild eco + army before upgrades / tip.
        world.army_crushed = bool(getattr(scout, "army_crushed", False))
        # Army planner situation (powers, expos, mop waypoint).
        try:
            from src.teacher.army_planner import build_army_situation_from_bot

            mop_wp = getattr(self.executor.combat, "_search_waypoint", None)
            mop_tuple = None
            if mop_wp is not None:
                mop_tuple = (float(mop_wp.x), float(mop_wp.y))
            remembered = float(
                getattr(self.executor.combat, "_wave_threat_power", 0.0) or 0.0
            )
            self.kernel.army_situation = build_army_situation_from_bot(
                self,
                under_threat=bool(self.kernel.under_threat),
                enemy_main_cleared=bool(scout.enemy_main_cleared),
                remembered_enemy_power=remembered,
                mop_waypoint=mop_tuple,
                enemy_natural=world.enemy_natural,
                enemy_third=world.enemy_third,
                ling_runby=False,  # kernel enables for ling_rush
                enemy_army_counts=dict(scout.enemy_army_counts or {}),
            )
        except Exception:
            self.kernel.army_situation = None
        result = self.kernel.step(world)
        if result.switched_to:
            # Do NOT clear mining here — wiping sticky/gas mid-transition froze
            # vespene at 22 after nest (iter5–12). Executor force-gas keeps
            # saturation under the new strategy's quota without a full reset.
            # Durable intent lives in chat for the replay analyzer (not console).
            await self._intent_chat(f"switch → {result.switched_to}")
        await self._maybe_send_combat_chat(iteration, result)
        # Cap extractor builds to the phase limit (mineral-bank dual gas).
        # Executor re-checks live townhalls — speculative expand latches must not
        # unlock gas/warren. Strategy name is stamped for phase gates.
        self._teacher_strategy = str(result.strategy or "")
        try:
            from src.teacher.bo_phase import game_townhalls_started
            from src.teacher.economy_planner import _phase_max_extractors
            from src.teacher.milestones import pipeline_for

            pipe = pipeline_for(result.strategy)
            self._max_extractors = (
                int(_phase_max_extractors(world, pipe)) if pipe is not None else 8
            )
            from src.teacher.milestones import uses_expand_saturate_warren

            self._teacher_pre_natural = (
                uses_expand_saturate_warren(result.strategy)
                and int(game_townhalls_started(world)) < 2
            )
        except Exception:
            self._max_extractors = 8
            self._teacher_pre_natural = False
        await self.executor.apply(self, result.macro, result.standing)

    async def _intent_chat(self, message: str) -> None:
        """Durable game-intent line for replays (team chat, not console)."""
        msg = str(message or "").strip()
        if not msg:
            return
        try:
            await self.chat_send(msg, team_only=True)
        except Exception as exc:
            logger.debug(f"intent chat_send failed: {exc}")

    async def _maybe_send_combat_chat(
        self, iteration: int, result: TeacherStepResult
    ) -> None:
        """Push combat status to in-game chat ~every 2s when it changes."""
        if iteration % 45 != 0:
            return
        msg = format_combat_status_chat(result)
        if msg and msg != self._last_combat_chat:
            self._last_combat_chat = msg
            await self._intent_chat(msg)
        elif msg is None and result.macro_gap is not None:
            logger.debug(
                f"[{result.strategy}] macro={result.macro_gap.kind} "
                f"{result.macro_gap.unit} ({result.macro_gap.reason})"
            )


    def _sync_bane_hold_for_banelings(self) -> None:
        """Hold bane defense until a few Banelings exist, once the nest is ready."""
        hold = False
        try:
            active = str(
                getattr(getattr(self.kernel, "switcher", None), "active_name", "")
                or ""
            )
            if active == "bane_transition":
                upgrades = getattr(getattr(self, "state", None), "upgrades", set()) or set()
                hooks = False
                for item in upgrades:
                    name = str(getattr(item, "name", item) or "").upper()
                    if name in ("CENTRIFICALHOOKS", "CENTRIFUGALHOOKS"):
                        hooks = True
                        break
                nest_ready = False
                for structure in list(getattr(self, "structures", []) or []):
                    name = str(
                        getattr(getattr(structure, "type_id", None), "name", "")
                        or ""
                    ).upper()
                    if name == "BANELINGNEST" and bool(
                        getattr(structure, "is_ready", True)
                    ):
                        nest_ready = True
                        break
                banes = 0
                for unit in list(getattr(self, "units", []) or []):
                    name = str(
                        getattr(getattr(unit, "type_id", None), "name", "") or ""
                    ).upper()
                    if name == "BANELING":
                        banes += 1
                hold = (not hooks) and nest_ready and banes < 4
        except Exception:
            hold = False
        try:
            self.executor.combat.bane_hold_for_banelings = bool(hold)
        except Exception:
            pass


def _race_name(race: object) -> str:
    name = getattr(race, "name", None)
    if name:
        return str(name)
    return str(race or "?")


def _fmt_army_counts(counts: object) -> str:
    if not isinstance(counts, dict) or not counts:
        return "{}"
    parts = [
        f"{k}:{int(v)}"
        for k, v in sorted(counts.items())
        if int(v or 0) > 0
    ]
    return "{" + ", ".join(parts) + "}"
