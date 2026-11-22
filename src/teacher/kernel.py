"""One teacher decision step: scout → switch → gaps → commands + log."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from src.agent.commands import Command
from src.teacher.action_log import ActionLog, ActionLogEntry
from src.teacher.goals import Gap, gaps_from_strategy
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


@dataclass
class TeacherKernel:
    switcher: StrategySwitcher
    scout: ScoutBlackboard = field(default_factory=ScoutBlackboard)
    action_log: ActionLog = field(default_factory=ActionLog)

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

        entry = None
        if selection.macro is not None:
            entry = ActionLogEntry(
                game_loop=world.game_loop,
                strategy=active.name,
                goal_id=selection.macro.goal_id,
                kind=selection.macro.kind,
                unit=selection.macro.unit,
                reason=selection.macro.reason,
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
        )
