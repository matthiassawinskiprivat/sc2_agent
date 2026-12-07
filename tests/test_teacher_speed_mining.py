"""Teacher executor uses the same speed-mining controller as ZergBuildBot."""

from src.runtime.speed_mining_controller import SpeedMiningController
from src.teacher.bot import TeacherBot
from src.teacher.executor import TeacherExecutor


def test_teacher_executor_defaults_to_speed_mining():
    executor = TeacherExecutor()
    assert isinstance(executor.mining, SpeedMiningController)


def test_teacher_bot_executor_uses_speed_mining():
    bot = TeacherBot(strategy="ling_rush")
    assert isinstance(bot.executor.mining, SpeedMiningController)
