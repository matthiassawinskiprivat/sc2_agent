"""When several MINE_GAS gaps are open, use the highest worker_count."""

from src.agent.commands import CommandType
from src.teacher.goals import Gap, Goal, GoalType
from src.teacher.modules.commands_from_gaps import commands_from_standing_gaps
from src.teacher.world_state import WorldState


def test_mine_gas_prefers_highest_worker_count():
    goals_by_id = {
        "mine_gas": Goal(
            id="mine_gas",
            type=GoalType.MINE_GAS,
            worker_count=3,
            priority=40,
        ),
        "mine_gas_dual": Goal(
            id="mine_gas_dual",
            type=GoalType.MINE_GAS,
            worker_count=6,
            priority=41,
        ),
        "mine_gas_quad": Goal(
            id="mine_gas_quad",
            type=GoalType.MINE_GAS,
            worker_count=12,
            priority=40,
        ),
    }
    # Sorted like select_gaps (prio then id) — dual would be last and used to win.
    standing = [
        Gap(goal_id="mine_gas", kind="MINE_GAS", deficit=0, priority=40),
        Gap(goal_id="mine_gas_quad", kind="MINE_GAS", deficit=0, priority=40),
        Gap(goal_id="mine_gas_dual", kind="MINE_GAS", deficit=0, priority=41),
    ]
    cmds = commands_from_standing_gaps(
        standing,
        WorldState(own_start=(0.0, 0.0)),
        goals_by_id=goals_by_id,
    )
    gas = [c for c in cmds if c.command_type == CommandType.MINE_GAS]
    assert len(gas) == 1
    assert gas[0].worker_count == 12
