"""Scripted teacher bot: WorldState + goals + strategy switching (no PPO)."""

from src.teacher.goals import Gap, Goal, GoalType, gaps_from_strategy
from src.teacher.kernel import TeacherKernel, TeacherStepResult
from src.teacher.world_state import WorldState

__all__ = [
    "Gap",
    "Goal",
    "GoalType",
    "WorldState",
    "TeacherKernel",
    "TeacherStepResult",
    "gaps_from_strategy",
]
