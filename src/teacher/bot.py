"""python-sc2 BotAI host for the teacher kernel."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from loguru import logger
from sc2.bot_ai import BotAI
from sc2.data import Race

from src.teacher.executor import TeacherExecutor
from src.teacher.kernel import TeacherKernel
from src.teacher.scout import ScoutBlackboard, update_scout_from_bot
from src.teacher.strategy import make_switcher
from src.teacher.world_state import world_state_from_bot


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
        self._strategy_name = strategy
        self._strategies_dir = strategies_dir
        self._force_enemy_walled = force_enemy_walled
        self._max_steps = max_steps
        self.kernel: Optional[TeacherKernel] = None
        self.executor = TeacherExecutor()
        self._enemy_race = Race.Random

    async def on_start(self) -> None:
        switcher = make_switcher(self._strategy_name, directory=self._strategies_dir)
        scout = ScoutBlackboard(force_enemy_walled=self._force_enemy_walled)
        self.kernel = TeacherKernel(switcher=switcher, scout=scout)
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

        update_scout_from_bot(self.kernel.scout, self)
        if self._force_enemy_walled is not None:
            self.kernel.scout.force_enemy_walled = self._force_enemy_walled

        world = world_state_from_bot(self)
        result = self.kernel.step(world)
        if result.switched_to:
            logger.info(f"Strategy switch → {result.switched_to} @ loop={world.game_loop}")
        if iteration % 50 == 0 and result.macro_gap is not None:
            logger.debug(
                f"[{result.strategy}] macro={result.macro_gap.kind} "
                f"{result.macro_gap.unit} ({result.macro_gap.reason})"
            )
        await self.executor.apply(self, result.macro, result.standing)
