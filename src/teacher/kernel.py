"""One teacher decision step: scout → switch → gaps → economy plan → commands."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2

from src.agent.commands import Command, CommandType
from src.teacher.action_log import ActionLog, ActionLogEntry
from src.teacher.army_planner import (
    ArmyIntent,
    ArmySituation,
    apply_army_intent,
    plan_army,
    strategy_uses_army_planner,
)
from src.teacher.economy_planner import (
    EconomyIntent,
    MacroPreference,
    _phase_max_extractors,
    active_primary_lookahead,
    command_for_milestone,
    plan_economy_for_strategy,
)
from src.teacher.goals import Gap, gaps_from_strategy
from src.teacher.milestones import StrategyPipeline, pipeline_for
from src.teacher.modules.commands_from_gaps import (
    command_from_macro_gap,
    commands_from_standing_gaps,
)
from src.teacher.priority import select_gaps
from src.teacher.scout import ScoutBlackboard
from src.teacher.strategy import StrategySwitcher
from src.teacher.world_state import WorldState


@dataclass
class TeacherStepResult:
    strategy: str
    switched_to: Optional[str]
    macro: Optional[Command]
    standing: List[Command]
    macro_gap: Optional[Gap]
    log_entry: Optional[ActionLogEntry] = None
    economy_intent: Optional[EconomyIntent] = None
    army_intent: Optional[ArmyIntent] = None


@dataclass
class TeacherKernel:
    switcher: StrategySwitcher
    scout: ScoutBlackboard = field(default_factory=ScoutBlackboard)
    action_log: ActionLog = field(default_factory=ActionLog)
    under_threat: bool = False
    # Filled by TeacherBot each frame before step (powers, expos, mop wp).
    army_situation: Optional[ArmySituation] = None

    def step(self, world: WorldState) -> TeacherStepResult:
        switched = self.switcher.maybe_switch(self.scout, world.game_loop)
        active = self.switcher.active
        goals = active.goals
        gaps = gaps_from_strategy(world, goals)
        selection = select_gaps(gaps)
        goals_by_id = {g.id: g for g in goals}

        macro_cmd = None
        if selection.macro is not None:
            macro_cmd = command_from_macro_gap(selection.macro, world)

        standing_cmds = commands_from_standing_gaps(
            selection.standing, world, goals_by_id=goals_by_id
        )

        intent: Optional[EconomyIntent] = None
        pipe = pipeline_for(active.name)
        if pipe is not None:
            army_tech = _army_tech_ready(world, pipe)
            intent = plan_economy_for_strategy(
                world,
                active.name,
                under_threat=bool(self.under_threat),
                army_tech_ready=army_tech,
                alternate_tick=int(world.game_loop) // 16,
            )
            assert intent is not None
            macro_cmd, standing_cmds = apply_economy_intent(
                world,
                pipe,
                intent,
                macro_cmd,
                standing_cmds,
                selection.macro,
            )

        army_intent: Optional[ArmyIntent] = None
        if strategy_uses_army_planner(active.name):
            attack_gate = any(g.kind == "ATTACK" for g in selection.standing)
            defend_gate = any(g.kind == "DEFEND" for g in selection.standing)
            sit = self.army_situation or ArmySituation(
                under_threat=bool(self.under_threat),
                enemy_main_cleared=bool(
                    getattr(self.scout, "enemy_main_cleared", False)
                ),
                own_start=world.own_start,
                enemy_start=world.enemy_start,
                enemy_natural=world.enemy_natural,
            )
            # Bot snapshot may lag under_threat / cleared — prefer kernel flags.
            # Keep ling scout/run-by after enemy_expanded / hard_defense /
            # empty-natural switches so the committed wave does not tip-split
            # home. Only while leftover Lings (or Banelings) remain — Roaches
            # never join tip/rest (L18). Drop once crushed, once the Roach
            # attack gate opens (upgrades done → L19 full push), or once the
            # upgrade suite is finished even if the YAML gap lags. Bane uses
            # tip-home scout until Hooks + ≥60 army (L39/L41), not ling run-by.
            crushed = bool(getattr(self.scout, "army_crushed", False))
            leftover_lings = (
                int(world.ready("ZERGLING") or 0)
                + int(world.ready("BANELING") or 0)
            ) > 0
            roach_upgrades_done = (
                world.has_upgrade("GLIALRECONSTITUTION")
                and world.has_upgrade("BURROW")
                and world.has_upgrade("TUNNELINGCLAWS")
            )
            # L20: never tip-12 forever while maxed. YAML contain gate is 40
            # Roaches; also open when supply-blocked with a real Roach ball
            # (200/200 + sat drones used to stall at ~55 < old gate 60).
            # Once open, latch until the Roach ball is wiped — ready-count
            # flicker / home-defend / overlord supply wobble used to flip
            # PUSH_MAIN ↔ tip-12 every few seconds and throw away maxed games.
            # ``ready("ROACH")`` already includes burrowed (WorldState.ready).
            roaches = int(world.ready("ROACH") or 0)
            hydras = int(world.ready("HYDRALISK") or 0)
            _ROACH_PUSH_CLEAR = 8  # below rebound floor → ball is dead
            if active.name not in ("roach_contain", "roach_transition"):
                self.scout.roach_push_latched = False
            elif roaches < _ROACH_PUSH_CLEAR:
                self.scout.roach_push_latched = False
            if not attack_gate and active.name in (
                "roach_contain",
                "roach_transition",
            ):
                supply_blocked = (
                    int(world.supply_left) <= 2
                    and int(world.supply_used) >= 160
                )
                # L19 upgrades + ≥20 Roaches opens the gate for BOTH contain
                # and transition (contain used to wait for 40 and tip-12 the
                # upgraded ball after a crush rebuild — season-2 matrix).
                # L20 supply-block (≥20 Roaches at ~max supply) must also open
                # for transition — otherwise the ball HOLDs on the home ramp
                # for the whole Glial→Burrow→Claws research chain.
                if roach_upgrades_done and roaches >= 20:
                    attack_gate = True
                elif supply_blocked and roaches >= 20:
                    attack_gate = True
                elif active.name == "roach_contain" and roaches >= 40:
                    attack_gate = True
            if attack_gate and active.name in (
                "roach_contain",
                "roach_transition",
            ):
                self.scout.roach_push_latched = True
            if bool(getattr(self.scout, "roach_push_latched", False)):
                attack_gate = True
            # L39: bane_transition Baneling push waits for Centrifugal Hooks
            # **and** ≥60 Ling+Baneling army bodies. Tip-home scout until then.
            from src.teacher.milestones import (
                BANE_ATTACK_ARMY,
                bane_army_count,
            )

            bane_hooks_done = world.has_upgrade("CENTRIFICALHOOKS")
            bane_army_n = bane_army_count(world)
            if active.name == "bane_transition":
                if bane_hooks_done and bane_army_n >= int(BANE_ATTACK_ARMY):
                    attack_gate = True
                else:
                    attack_gate = False
            ling_runby = (
                bool(sit.ling_runby)
                or active.name == "ling_rush"
                or (
                    active.name in ("roach_transition", "roach_contain")
                    and not crushed
                    and not attack_gate
                    and not roach_upgrades_done
                    and leftover_lings
                )
            )
            # L41: tip-2 enemy vision + rest home until the Baneling wave gate.
            bane_tip_home = (
                active.name == "bane_transition"
                and not crushed
                and not attack_gate
            )
            bane_wave_mode = (
                active.name == "bane_transition" and bool(bane_hooks_done)
            )
            bane_n = int(world.ready("BANELING") or 0)
            # Dive the MAIN until Zealot/Adept on a 1-base; tip/run-by peel.
            # If they already expanded: keep committing the ling flood.
            # enemy_hard_defense is latched — FoW must not clear the peel.
            from src.teacher.scout import enemy_forces_ling_retreat

            army_counts = dict(
                sit.enemy_army_counts
                or getattr(self.scout, "enemy_army_counts", {})
                or {}
            )
            own_lings = int(
                sit.own_ling_count
                or world.ready("ZERGLING")
                or 0
            )
            enemy_expanded = bool(
                getattr(self.scout, "enemy_expanded", False)
                or sit.enemy_expanded
            )
            peel_latched = bool(
                getattr(self.scout, "enemy_hard_defense", False)
            ) and not enemy_expanded
            queen_drone_ball = bool(
                getattr(self.scout, "enemy_queen_drone_ball", False)
            )
            forces_peel = bool(
                enemy_forces_ling_retreat(
                    army_counts,
                    own_lings=own_lings,
                    drones_near_queen=queen_drone_ball,
                )
            ) or peel_latched
            # 1-base + Zealot/Adept/Roach / ZvZ ling parity / Queen+drones → peel.
            # Only enemy_expanded keeps the suicide flood vs hard counters.
            ling_commit_dive = bool(ling_runby) and (
                enemy_expanded or not forces_peel
            )
            from src.runtime.stub_combat_controller import (
                own_combat_army_body_count,
            )

            own_bases = max(
                int(getattr(sit, "own_base_count", 0) or 0),
                int(world.ready("HATCHERY") or 0)
                + int(world.ready("LAIR") or 0)
                + int(world.ready("HIVE") or 0),
            )
            combat_bodies = own_combat_army_body_count(
                own_ling_count=own_lings,
                own_roach_count=roaches,
                own_baneling_count=bane_n,
                own_hydra_count=hydras,
            )
            sit = ArmySituation(
                under_threat=bool(self.under_threat),
                enemy_main_cleared=bool(
                    sit.enemy_main_cleared
                    or getattr(self.scout, "enemy_main_cleared", False)
                ),
                own_start=sit.own_start or world.own_start,
                enemy_start=sit.enemy_start or world.enemy_start,
                enemy_natural=sit.enemy_natural or world.enemy_natural,
                enemy_third=sit.enemy_third or world.enemy_third,
                unprotected_expos=sit.unprotected_expos,
                known_enemy_buildings=sit.known_enemy_buildings,
                own_army_power=sit.own_army_power,
                enemy_army_power=sit.enemy_army_power,
                remembered_enemy_power=sit.remembered_enemy_power,
                mop_waypoint=sit.mop_waypoint,
                ling_runby=ling_runby,
                ling_commit_dive=ling_commit_dive,
                anti_ling_peel_latched=peel_latched,
                enemy_expanded=enemy_expanded,
                enemy_army_counts=army_counts,
                own_ling_count=own_lings,
                own_roach_count=roaches,
                own_hydra_count=hydras,
                own_baneling_count=bane_n,
                own_base_count=own_bases,
                own_combat_army_count=combat_bodies,
                enemy_queen_drone_ball=queen_drone_ball,
                bane_tip_home=bane_tip_home,
                bane_wave_mode=bane_wave_mode,
                army_crushed=bool(crushed),
            )
            army_intent = plan_army(
                sit,
                attack_gate_open=attack_gate,
                defend_gate_open=defend_gate,
            )
            standing_cmds = apply_army_intent(army_intent, standing_cmds)

        entry = None
        if selection.macro is not None or (
            intent is not None and intent.macro_preference != MacroPreference.NONE
        ):
            gap = selection.macro
            entry = ActionLogEntry(
                game_loop=world.game_loop,
                strategy=active.name,
                goal_id=(
                    gap.goal_id
                    if gap
                    else (intent.primary_id if intent else None)
                ),
                kind=(
                    gap.kind
                    if gap
                    else (intent.macro_preference.value if intent else None)
                ),
                unit=gap.unit if gap else None,
                reason=(
                    gap.reason
                    if gap
                    else (
                        f"economy:{intent.macro_preference.value}"
                        if intent
                        else ""
                    )
                ),
                command_type=macro_cmd.command_type.name if macro_cmd else None,
            )
            self.action_log.record(entry)
        elif switched:
            entry = ActionLogEntry(
                game_loop=world.game_loop,
                strategy=active.name,
                goal_id=None,
                kind="SWITCH",
                unit=None,
                reason=f"switched_to={switched}",
            )
            self.action_log.record(entry)

        return TeacherStepResult(
            strategy=active.name,
            switched_to=switched,
            macro=macro_cmd,
            standing=standing_cmds,
            macro_gap=selection.macro,
            log_entry=entry,
            economy_intent=intent,
            army_intent=army_intent,
        )


def _army_tech_ready(world: WorldState, pipe: StrategyPipeline) -> bool:
    unit = str(pipe.army_unit or "ROACH").upper()
    if unit == "ROACH":
        return world.ready("ROACHWARREN") >= 1
    if unit == "ZERGLING":
        return world.ready("SPAWNINGPOOL") >= 1
    return world.ready("SPAWNINGPOOL") >= 1


def _own_point(world: WorldState) -> Optional[Point2]:
    if world.own_start is None:
        return None
    return Point2((float(world.own_start[0]), float(world.own_start[1])))


def _preserve_urgent_yaml_macro(
    world: WorldState,
    macro_gap: Optional[Gap],
    macro_cmd: Optional[Command],
    new_macro: Optional[Command],
) -> Optional[Command]:
    """
    Keep detection / anti-air / destroyed-tech YAML macros over army / upgrades.

    - E8: rebuild missing core tech (pool / warren / nest / Lair / …)
    - L43: Overseer morph (1 per 5 cloaked) + Overlord speed after Lair
    - L44: Hydralisk Den / Hydras when ``enemy_air`` (home tech — L34 only
      forbids stalling the *push* mid-map for AA)

    Never steal **DRONE/QUEEN** saturate, **ARMY** compose, or **G14 dual-gas
    EXTRACTOR** for Overlord speed — floating banks / under-drone mains /
    Roach production beat OL mobility unless cloak/tanks latch OL speed.
    E8 core-tech rebuild never overrides DRONE/QUEEN/EXPAND phase lock
    (warren missing mid-saturate is normal BO; phase lock would wipe it to
    None and stall drones).
    """
    if macro_gap is None or macro_cmd is None:
        return new_macro
    from src.teacher.goals import CORE_TECH_REBUILD

    gap_unit = str(getattr(macro_gap, "unit", "") or "").upper()
    gap_up = str(getattr(macro_gap, "upgrade", "") or "").upper()
    kind = str(getattr(macro_gap, "kind", "") or "").upper()

    def _is_drone_queen_or_expand(cmd: Optional[Command]) -> bool:
        if cmd is None:
            return False
        if cmd.command_type == CommandType.EXPAND:
            return True
        if (
            cmd.command_type == CommandType.BUILD
            and cmd.unit_type_id == UnitTypeId.HATCHERY
        ):
            return True
        return cmd.command_type == CommandType.TRAIN and cmd.unit_type_id in (
            UnitTypeId.DRONE,
            UnitTypeId.QUEEN,
        )

    def _is_army_or_extractor(cmd: Optional[Command]) -> bool:
        if cmd is None:
            return False
        if (
            cmd.command_type == CommandType.BUILD
            and cmd.unit_type_id == UnitTypeId.EXTRACTOR
        ):
            return True
        return cmd.command_type == CommandType.TRAIN and cmd.unit_type_id in (
            UnitTypeId.ROACH,
            UnitTypeId.ZERGLING,
            UnitTypeId.HYDRALISK,
            UnitTypeId.BANELING,
        )

    # E8: destroyed / missing stock tech beats ARMY TRAIN and RESEARCH PRIMARY,
    # but not drone/queen saturate or the natural expand.
    if (
        kind == "BUILD"
        and gap_unit in CORE_TECH_REBUILD
        and int(world.total(gap_unit) or 0) < 1
    ):
        if _is_drone_queen_or_expand(new_macro):
            return new_macro
        # First Lair waits on 100 gas. An unaffordable Lair must not occupy
        # the macro while the second geyser is still missing, or gas stays
        # short and the Lair never starts.
        if (
            gap_unit == "LAIR"
            and (
                int(world.vespene or 0) < 100
                or int(world.minerals or 0) < 150
            )
            and new_macro is not None
            and new_macro.command_type == CommandType.BUILD
            and new_macro.unit_type_id == UnitTypeId.EXTRACTOR
        ):
            return new_macro
        return macro_cmd
    if kind in ("TRAIN", "MORPH") and gap_unit == "OVERSEER":
        return macro_cmd
    if kind == "RESEARCH" and gap_up == "OVERLORDSPEED":
        # L43/L49: cloak / tanks → OL speed is urgent over army.
        urgent_ol = bool(getattr(world, "enemy_cloak", False)) or bool(
            getattr(world, "enemy_siege_tanks", False)
        )
        if _is_drone_queen_or_expand(new_macro):
            return new_macro
        if (
            new_macro is not None
            and new_macro.command_type == CommandType.BUILD
            and new_macro.unit_type_id == UnitTypeId.EXTRACTOR
        ):
            return new_macro
        if not urgent_ol and _is_army_or_extractor(new_macro):
            return new_macro
        return macro_cmd
    if bool(getattr(world, "enemy_air", False)):
        if kind == "BUILD" and gap_unit == "HYDRALISKDEN":
            return macro_cmd
        if kind == "TRAIN" and gap_unit == "HYDRALISK":
            return macro_cmd
    return new_macro


def apply_economy_intent(
    world: WorldState,
    pipe: StrategyPipeline,
    intent: EconomyIntent,
    macro_cmd: Optional[Command],
    standing: List[Command],
    macro_gap: Optional[Gap],
) -> Tuple[Optional[Command], List[Command]]:
    """Override gas quota and macro from planner intent."""
    standing = [c for c in standing if c.command_type != CommandType.MINE_GAS]
    standing.append(
        Command(
            command_type=CommandType.MINE_GAS,
            target_pos=_own_point(world),
            worker_count=int(intent.gas_workers),
        )
    )

    primary, lookahead = active_primary_lookahead(world, pipe)
    pref = intent.macro_preference
    new_macro = macro_cmd
    # Drop YAML extractor builds at/over the phase cap (1 gas until mineral bank).
    max_ext = int(_phase_max_extractors(world, pipe))
    if int(world.total("EXTRACTOR") or 0) >= max_ext:
        if (
            new_macro is not None
            and new_macro.command_type == CommandType.BUILD
            and new_macro.unit_type_id == UnitTypeId.EXTRACTOR
        ):
            new_macro = None
        if macro_gap is not None and macro_gap.unit == "EXTRACTOR":
            macro_gap = None
        if (
            macro_cmd is not None
            and macro_cmd.command_type == CommandType.BUILD
            and macro_cmd.unit_type_id == UnitTypeId.EXTRACTOR
        ):
            macro_cmd = None

    primary_kind = (primary.kind or "").upper() if primary is not None else ""

    if pref == MacroPreference.PRIMARY and primary is not None:
        cmd = command_for_milestone(primary, world)
        if cmd is not None:
            new_macro = cmd
    elif pref == MacroPreference.LOOKAHEAD_BUILD and lookahead is not None:
        # Never lookahead-build tech while expand/saturate is still primary.
        if primary_kind not in ("EXPAND", "SATURATE", "MINERAL_SATURATE"):
            cmd = command_for_milestone(lookahead, world)
            if cmd is not None:
                new_macro = cmd
    elif pref == MacroPreference.EXPAND_BANK:
        # Stranded mineral bank → next Hatch (planner-driven; no YAML townhall_lt).
        from src.teacher.milestones import Milestone

        cmd = command_for_milestone(
            Milestone(
                "expand_bank",
                "EXPAND",
                unit="HATCHERY",
                count=max(1, int(world.townhalls_committed()) + 1),
                cost_minerals=300,
            ),
            world,
        )
        if cmd is not None:
            new_macro = cmd
    elif pref in (MacroPreference.DRONE, MacroPreference.ARMY):
        # Supply stays on YAML; expand while banking (larva empty) stays on YAML.
        # E8/L43/L44 urgent YAML (core tech rebuild / Overseer / OL speed /
        # Hydra Den) restored after preference selection via
        # ``_preserve_urgent_yaml_macro``.
        if macro_gap is not None and macro_gap.kind == "SUPPLY":
            new_macro = macro_cmd
        elif (
            int(world.larva or 0) <= 0
            and macro_cmd is not None
            and macro_gap is not None
            and macro_gap.kind == "EXPAND"
        ):
            new_macro = macro_cmd
        elif (
            int(world.larva or 0) <= 0
            and primary_kind in ("EXPAND", "SATURATE", "MINERAL_SATURATE")
        ):
            # Do not fall through to YAML warren/lair/lings before eco is done.
            new_macro = (
                command_for_milestone(primary, world)
                if primary_kind == "EXPAND"
                else None
            )
        elif pref == MacroPreference.DRONE:
            # One queen per base before saturating drones (inject infrastructure).
            # Keep a waiting tech's mineral reserve so nest / Lair starts sooner.
            from src.teacher.economy_planner import can_afford_after_tech_reserve

            queens = int(world.ready("QUEEN") or 0)
            th = max(1, int(world.townhall_count or 0))
            if (
                queens < th
                and int(world.larva or 0) > 0
                and int(world.minerals or 0) >= 150
                and int(world.ready("SPAWNINGPOOL") or 0) >= 1
                and can_afford_after_tech_reserve(world, primary, 150)
            ):
                new_macro = Command(
                    command_type=CommandType.TRAIN,
                    unit_type_id=UnitTypeId.QUEEN,
                    count=1,
                )
            elif can_afford_after_tech_reserve(world, primary, 50):
                new_macro = Command(
                    command_type=CommandType.TRAIN,
                    unit_type_id=UnitTypeId.DRONE,
                    count=1,
                )
            else:
                new_macro = None
        else:
            unit = UnitTypeId[str(pipe.army_unit).upper()]
            # Roach transition: never fall back to Zerglings — wait for gas.
            # L58: a home raid before Roaches exist trains emergency Lings.
            from src.teacher.economy_planner import (
                roach_defense_needs_emergency_lings,
            )

            if roach_defense_needs_emergency_lings(
                world, str(getattr(pipe, "name", "") or "")
            ):
                from src.teacher.composition import compose_deficit

                n_lings = int(compose_deficit(world, "ZERGLING"))
                new_macro = Command(
                    command_type=CommandType.TRAIN,
                    unit_type_id=UnitTypeId.ZERGLING,
                    count=max(2, n_lings),
                )
            elif unit == UnitTypeId.ROACH and int(world.vespene or 0) < 25:
                if int(world.ready("DRONE") or 0) < int(intent.drone_cap or 0):
                    new_macro = Command(
                        command_type=CommandType.TRAIN,
                        unit_type_id=UnitTypeId.DRONE,
                        count=1,
                    )
                else:
                    new_macro = None
            else:
                # Dump larva this frame (compose deficit), leaving tech reserve.
                from src.teacher.composition import compose_deficit
                from src.teacher.economy_planner import minerals_for_army_spend

                unit_name = str(pipe.army_unit or "ZERGLING").upper()
                deficit = int(compose_deficit(world, unit_name))
                spendable = int(minerals_for_army_spend(world, primary))
                if unit_name == "ZERGLING":
                    # Deficit is ling count; each larva is 50 minerals → 2 lings.
                    max_by_min = max(0, (spendable // 50) * 2)
                    if max_by_min <= 0 or deficit <= 0:
                        deficit = 0
                    else:
                        deficit = max(1, min(deficit, max_by_min))
                elif unit_name == "ROACH":
                    max_by_min = spendable // 75
                    max_by_gas = int(world.vespene or 0) // 25
                    cap = min(max_by_min, max_by_gas)
                    if cap <= 0 or deficit <= 0:
                        deficit = 0
                    else:
                        deficit = max(1, min(deficit, cap))
                elif unit_name == "HYDRALISK":
                    max_by_min = spendable // 100
                    max_by_gas = int(world.vespene or 0) // 50
                    cap = min(max_by_min, max_by_gas)
                    if cap <= 0 or deficit <= 0:
                        deficit = 0
                    else:
                        deficit = max(1, min(deficit, cap))
                if deficit <= 0:
                    new_macro = None
                else:
                    new_macro = Command(
                        command_type=CommandType.TRAIN,
                        unit_type_id=unit,
                        count=int(deficit),
                    )
    elif pref == MacroPreference.NONE and primary_kind in (
        "EXPAND",
        "SATURATE",
        "MINERAL_SATURATE",
    ):
        # Block YAML warren/upgrades while still on eco primary with no larva preference.
        if macro_gap is not None and macro_gap.kind == "EXPAND":
            new_macro = macro_cmd
        elif primary_kind == "EXPAND":
            new_macro = command_for_milestone(primary, world)
        else:
            new_macro = None

    # Planner dual-gas request (minerals > 500): actually BUILD it.
    # 1→2 geyser unlock (G14) may override ARMY / RESEARCH. Extra geysers
    # (3+) never steal ARMY, and never steal PRIMARY research while larva
    # can dump a stranded bank (E7).
    from src.teacher.economy_planner import can_spend_larva_on_army

    total_ext = int(world.total("EXTRACTOR") or 0)
    dual_gas_unlock = total_ext < 2
    block_extra_gas = (
        not dual_gas_unlock
        and (
            pref == MacroPreference.ARMY
            or (
                pref == MacroPreference.PRIMARY
                and can_spend_larva_on_army(world)
                and int(world.minerals or 0) >= 800
            )
        )
    )
    # Dual-gas unlock must still start while drones are filling seats.
    # Blocking it on DRONE left one geyser, gas near zero, and Lair unstarted
    # while the mineral bank climbed.
    drone_blocks_gas = (
        pref == MacroPreference.DRONE and not dual_gas_unlock
    )
    if (
        bool(intent.want_extractor)
        and pref != MacroPreference.EXPAND_BANK
        and not drone_blocks_gas
        and not block_extra_gas
        and total_ext < max_ext
        and int(world.minerals or 0) >= 75
        and primary_kind not in ("EXPAND", "SATURATE")
    ):
        new_macro = Command(
            command_type=CommandType.BUILD,
            unit_type_id=UnitTypeId.EXTRACTOR,
            target_pos=_own_point(world),
        )

    # Needed Overlords must keep the macro slot. Extra extractors, research,
    # and bank expands otherwise occupy it while supply is blocked, so larva
    # cannot spend and the mineral/gas bank climbs until a Hatch finishes.
    if (
        macro_gap is not None
        and str(getattr(macro_gap, "kind", "") or "").upper() == "SUPPLY"
        and macro_cmd is not None
        and macro_cmd.command_type == CommandType.TRAIN
        and macro_cmd.unit_type_id == UnitTypeId.OVERLORD
    ):
        new_macro = macro_cmd

    # L43/L44: detection + Hydra AA beat army / Glial / dual-gas for one frame.
    new_macro = _preserve_urgent_yaml_macro(
        world, macro_gap, macro_cmd, new_macro
    )

    # Final cap: never emit a second+ extractor on single-gas strategies.
    if (
        new_macro is not None
        and new_macro.command_type == CommandType.BUILD
        and new_macro.unit_type_id == UnitTypeId.EXTRACTOR
        and int(world.total("EXTRACTOR") or 0) >= max_ext
    ):
        new_macro = None

    # Phase lock (single authority): strips illegal warren/lair/gas even when
    # YAML gaps or speculative expand latches open townhall_gte gates.
    from src.teacher.milestones import uses_expand_saturate_warren

    if uses_expand_saturate_warren(pipe.name):
        from src.teacher.bo_phase import enforce_roach_transition

        gas_cmd = next(
            (c for c in standing if c.command_type == CommandType.MINE_GAS),
            None,
        )
        gas_n = int(gas_cmd.worker_count or 0) if gas_cmd is not None else 0
        gas_n, new_macro = enforce_roach_transition(
            world, gas_workers=gas_n, macro=new_macro
        )
        standing = [c for c in standing if c.command_type != CommandType.MINE_GAS]
        standing.append(
            Command(
                command_type=CommandType.MINE_GAS,
                target_pos=_own_point(world),
                worker_count=int(gas_n),
            )
        )
    else:
        # Legacy belt: never warren/lair before natural started + saturate done.
        if (
            new_macro is not None
            and new_macro.command_type == CommandType.BUILD
            and new_macro.unit_type_id
            in (UnitTypeId.ROACHWARREN, UnitTypeId.LAIR)
        ):
            need_expand = int(world.townhalls_started()) < 2
            if need_expand or primary_kind in ("EXPAND", "SATURATE"):
                new_macro = (
                    command_for_milestone(primary, world)
                    if (
                        primary is not None
                        and (primary_kind == "EXPAND" or need_expand)
                    )
                    else None
                )
                if need_expand and new_macro is None:
                    from src.teacher.milestones import Milestone

                    new_macro = command_for_milestone(
                        Milestone(
                            "expand_natural",
                            "EXPAND",
                            unit="HATCHERY",
                            count=2,
                            cost_minerals=300,
                        ),
                        world,
                    )

    return new_macro, standing
