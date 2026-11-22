"""Strategy switcher + forced wall flag — no SC2 process."""

from src.teacher.kernel import TeacherKernel
from src.teacher.scout import ScoutBlackboard
from src.teacher.strategy import make_switcher
from src.teacher.world_state import WorldState
from src.agent.commands import CommandType


def test_force_wall_switches_to_roach_transition():
    switcher = make_switcher("ling_rush")
    scout = ScoutBlackboard(force_enemy_walled=True)
    kernel = TeacherKernel(switcher=switcher, scout=scout)

    world = WorldState(
        minerals=200,
        supply_left=8,
        unit_counts={"DRONE": 16},
        structure_counts={"HATCHERY": 1, "SPAWNINGPOOL": 1},
        game_loop=1000,
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
    )
    result = kernel.step(world)
    assert result.switched_to == "roach_transition"
    assert result.strategy == "roach_transition"


def test_switch_cooldown_prevents_thrash():
    switcher = make_switcher("ling_rush")
    # Shorten cooldown for the test via active strategy field.
    switcher.strategies["ling_rush"].switch_cooldown_loops = 100
    scout = ScoutBlackboard(force_enemy_walled=True)
    kernel = TeacherKernel(switcher=switcher, scout=scout)

    world = WorldState(game_loop=10, unit_counts={"DRONE": 16})
    r1 = kernel.step(world)
    assert r1.switched_to == "roach_transition"

    # Force back to ling_rush and try again within cooldown window.
    switcher.force_switch("ling_rush", game_loop=10)
    scout.force_enemy_walled = True
    world2 = WorldState(game_loop=50, unit_counts={"DRONE": 16})
    r2 = kernel.step(world2)
    assert r2.switched_to is None
    assert r2.strategy == "ling_rush"

    world3 = WorldState(game_loop=200, unit_counts={"DRONE": 16})
    r3 = kernel.step(world3)
    assert r3.switched_to == "roach_transition"


def test_roach_strategy_emits_extractor_or_warren_gap():
    switcher = make_switcher("roach_transition")
    kernel = TeacherKernel(switcher=switcher)
    world = WorldState(
        minerals=300,
        vespene=0,
        supply_left=10,
        unit_counts={"DRONE": 18},
        structure_counts={"HATCHERY": 1, "SPAWNINGPOOL": 1},
        game_loop=2000,
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
    )
    result = kernel.step(world)
    assert result.strategy == "roach_transition"
    assert result.macro is not None
    assert result.macro.command_type == CommandType.BUILD
    assert result.macro.unit_type_id is not None
    assert result.macro.unit_type_id.name in ("EXTRACTOR", "ROACHWARREN")


def test_action_log_records_macro():
    switcher = make_switcher("ling_rush")
    kernel = TeacherKernel(switcher=switcher)
    world = WorldState(
        minerals=200,
        supply_left=8,
        unit_counts={"DRONE": 16},
        structure_counts={"HATCHERY": 1},
        game_loop=100,
    )
    result = kernel.step(world)
    assert result.macro_gap is not None
    assert len(kernel.action_log.entries) >= 1
    assert kernel.action_log.entries[-1].goal_id == result.macro_gap.goal_id
