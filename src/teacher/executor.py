"""Apply teacher Commands on a python-sc2 BotAI (heuristic placement / train)."""

from __future__ import annotations

from typing import Any, Optional

from loguru import logger
from sc2.ids.ability_id import AbilityId
from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2

from src.agent.commands import INJECT_ENERGY_COST, Command, CommandType
from src.runtime.mining_controller import ScriptedMiningController
from src.runtime.stub_combat_controller import StubCombatController


class TeacherExecutor:
    """Stateful standing directives + one-shot macro actuation."""

    def __init__(self) -> None:
        self.mining = ScriptedMiningController()
        self.combat = StubCombatController()
        self._standing_combat: Optional[Command] = None
        self._gas_worker_quota: int = 0
        self._mine_anchor: Optional[Point2] = None

    async def apply(
        self,
        bot: Any,
        macro: Optional[Command],
        standing: list,
    ) -> None:
        for cmd in standing:
            if cmd.command_type in (CommandType.ATTACK, CommandType.DEFEND):
                self._standing_combat = cmd
            elif cmd.command_type == CommandType.MINE:
                self._mine_anchor = cmd.target_pos
            elif cmd.command_type == CommandType.MINE_GAS:
                self._gas_worker_quota = int(cmd.worker_count or 0)

        bot._gas_worker_quota = self._gas_worker_quota
        if self._mine_anchor is not None:
            bot._mine_anchor_pos = self._mine_anchor

        if macro is not None:
            await self._apply_macro(bot, macro)

        worker_tags = {w.tag for w in bot.workers} if getattr(bot, "workers", None) else set()
        await self.mining.step(bot, worker_tags)
        self.combat.apply(bot, self._standing_combat)

    async def _apply_macro(self, bot: Any, cmd: Command) -> None:
        if cmd.command_type == CommandType.BUILD and cmd.unit_type_id is not None:
            await self._build(bot, cmd.unit_type_id)
        elif cmd.command_type == CommandType.TRAIN and cmd.unit_type_id is not None:
            await self._train(bot, cmd.unit_type_id)
        elif cmd.command_type == CommandType.INJECT:
            await self._inject(bot)
        elif cmd.command_type == CommandType.EXPAND:
            await self._build(bot, UnitTypeId.HATCHERY)

    def _do(self, bot: Any, action) -> None:
        do = getattr(bot, "do", None)
        if do is not None and action is not None:
            do(action)

    async def _build(self, bot: Any, structure_type: UnitTypeId) -> None:
        if structure_type == UnitTypeId.EXTRACTOR:
            await self._build_extractor(bot)
            return
        if not bot.workers:
            return
        idle = bot.workers.idle
        worker = (idle.first if idle else bot.workers.closest_to(bot.start_location))
        anchor = bot.townhalls.first.position if bot.townhalls else bot.start_location
        try:
            pos = await bot.find_placement(structure_type, near=anchor, placement_step=2)
        except Exception as exc:
            logger.debug(f"find_placement failed for {structure_type}: {exc}")
            pos = None
        if pos is None:
            logger.debug(f"No placement for {structure_type}")
            return
        if bot.can_afford(structure_type):
            self._do(bot, worker.build(structure_type, pos))

    async def _build_extractor(self, bot: Any) -> None:
        if not bot.workers or not bot.vespene_geyser:
            return
        for geyser in bot.vespene_geyser:
            if bot.gas_buildings.closer_than(1.0, geyser):
                continue
            worker = bot.workers.closest_to(geyser)
            if bot.can_afford(UnitTypeId.EXTRACTOR):
                self._do(bot, worker.build_gas(geyser))
            return

    async def _train(self, bot: Any, unit_type: UnitTypeId) -> None:
        if unit_type == UnitTypeId.QUEEN:
            for hatch in bot.townhalls.ready:
                if hatch.is_idle and bot.can_afford(unit_type):
                    self._do(bot, hatch.train(unit_type))
                    return
            return
        if not bot.larva:
            return
        if not bot.can_afford(unit_type):
            return
        if unit_type != UnitTypeId.OVERLORD and bot.supply_left <= 0:
            return
        self._do(bot, bot.larva.first.train(unit_type))

    async def _inject(self, bot: Any) -> None:
        queens = bot.units(UnitTypeId.QUEEN).ready
        if not queens or not bot.townhalls:
            return
        for queen in queens:
            if queen.energy < INJECT_ENERGY_COST:
                continue
            hatch = bot.townhalls.closest_to(queen)
            self._do(bot, queen(AbilityId.EFFECT_INJECTLARVA, hatch))
            return
