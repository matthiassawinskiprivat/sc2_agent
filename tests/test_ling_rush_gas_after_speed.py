"""After Metabolic Boost: gas OFF until dual extractors (timing minerals first)."""

from src.agent.commands import CommandType
from src.teacher.kernel import TeacherKernel
from src.teacher.strategy import make_switcher
from src.teacher.world_state import WorldState


def test_mine_gas_off_after_speed_during_timing():
    switcher = make_switcher("ling_rush")
    kernel = TeacherKernel(switcher=switcher)
    world = WorldState(
        minerals=200,
        vespene=50,
        larva=5,
        supply_left=10,
        unit_counts={"DRONE": 14, "ZERGLING": 14, "OVERLORD": 3},
        structure_counts={
            "HATCHERY": 1,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
        },
        upgrades={"ZERGLINGMOVEMENTSPEED"},
        townhall_count=1,
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
    )
    result = kernel.step(world)
    gas = [
        c
        for c in result.standing
        if c.command_type == CommandType.MINE_GAS
    ]
    assert gas
    assert int(gas[-1].worker_count or 0) == 0


def test_gas_off_only_while_banking_before_speed():
    switcher = make_switcher("ling_rush")
    kernel = TeacherKernel(switcher=switcher)
    world = WorldState(
        minerals=50,
        vespene=120,
        larva=3,
        supply_left=8,
        unit_counts={"DRONE": 10, "OVERLORD": 2},
        structure_counts={
            "HATCHERY": 1,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
        },
        townhall_count=1,
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
    )
    result = kernel.step(world)
    gas = [
        c
        for c in result.standing
        if c.command_type == CommandType.MINE_GAS
    ]
    assert gas
    assert int(gas[-1].worker_count or 0) == 0


def test_gas_three_while_banking_for_speed():
    switcher = make_switcher("ling_rush")
    kernel = TeacherKernel(switcher=switcher)
    world = WorldState(
        minerals=50,
        vespene=40,
        larva=3,
        supply_left=8,
        unit_counts={"DRONE": 10, "OVERLORD": 2},
        structure_counts={
            "HATCHERY": 1,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
        },
        townhall_count=1,
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
    )
    result = kernel.step(world)
    gas = [
        c
        for c in result.standing
        if c.command_type == CommandType.MINE_GAS
    ]
    assert gas
    assert int(gas[-1].worker_count or 0) == 3
