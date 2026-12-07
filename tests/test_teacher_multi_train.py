"""Spend multiple larva / queen slots per macro tick to clear mineral banks."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from sc2.ids.unit_typeid import UnitTypeId

from src.agent.commands import Command, CommandType
from src.runtime.mining_controller import NoOpMiningController
from src.teacher.executor import TeacherExecutor
from src.teacher.goals import Goal, GoalType, _goal_target_count
from src.teacher.world_state import WorldState


def _larva(tag: int):
    egg = MagicMock()
    egg.tag = tag
    egg.train = MagicMock(return_value=f"train_{tag}")
    return egg


@pytest.mark.asyncio
async def test_train_spends_all_affordable_larva_on_lings():
    eggs = [_larva(i) for i in range(1, 5)]

    bot = SimpleNamespace(
        minerals=500,
        vespene=0,
        supply_left=20,
        larva=eggs,
        workers=[],
        townhalls=None,
        do=MagicMock(),
        state=SimpleNamespace(game_loop=10),
        structures=MagicMock(return_value=SimpleNamespace(amount=0)),
        already_pending=MagicMock(return_value=0),
        units=MagicMock(return_value=[]),
        enemy_start_locations=[],
        start_location=None,
        enemy_units=[],
        enemy_race=None,
        game_info=SimpleNamespace(map_ramps=[]),
    )
    ex = TeacherExecutor(mining=NoOpMiningController())
    cmd = Command(
        command_type=CommandType.TRAIN,
        unit_type_id=UnitTypeId.ZERGLING,
        count=20,  # unit deficit → 10 larva orders, capped by 4 eggs
    )
    await ex.apply(bot, macro=cmd, standing=[])

    trained = sum(1 for egg in eggs if egg.train.called)
    assert trained == 4
    for egg in eggs:
        egg.train.assert_called_with(UnitTypeId.ZERGLING)


def test_drone_count_per_hatchery_scales():
    goal = Goal(
        id="drones_saturate",
        type=GoalType.HAVE,
        unit="DRONE",
        count=16,
        count_per="HATCHERY",
        priority=28,
    )
    one = WorldState(townhall_count=1, structure_counts={"HATCHERY": 1})
    two = WorldState(townhall_count=2, structure_counts={"HATCHERY": 2})
    assert _goal_target_count(one, goal) == 16
    assert _goal_target_count(two, goal) == 32
