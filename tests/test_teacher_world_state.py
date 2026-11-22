"""WorldState helpers and bot snapshot (mocked bot)."""

from types import SimpleNamespace

from sc2.ids.unit_typeid import UnitTypeId

from src.teacher.world_state import WorldState, world_state_from_bot


def test_meets_ready_and_total():
    world = WorldState(
        unit_counts={"DRONE": 16},
        structure_counts={},
        pending_counts={"SPAWNINGPOOL": 1},
    )
    assert world.meets({"DRONE": 16})
    assert not world.meets({"DRONE": 20})
    assert world.meets({"ready": {"DRONE": 16}})
    assert world.meets({"total": {"SPAWNINGPOOL": 1}})
    assert not world.meets({"ready": {"SPAWNINGPOOL": 1}})


def test_world_state_from_bot_mock():
    drone = SimpleNamespace(
        type_id=UnitTypeId.DRONE, is_structure=False, is_ready=True, energy=0
    )
    pool = SimpleNamespace(
        type_id=UnitTypeId.SPAWNINGPOOL, is_structure=True, is_ready=True, energy=0
    )
    pending_pool = SimpleNamespace(
        type_id=UnitTypeId.SPAWNINGPOOL, is_structure=True, is_ready=False, energy=0
    )
    bot = SimpleNamespace(
        minerals=150,
        vespene=0,
        supply_used=14,
        supply_cap=14,
        supply_left=0,
        larva=[1, 2],
        units=[drone, drone],
        structures=[pool, pending_pool],
        townhalls=[SimpleNamespace()],
        start_location=SimpleNamespace(x=1.0, y=2.0),
        enemy_start_locations=[SimpleNamespace(x=90.0, y=90.0)],
        state=SimpleNamespace(game_loop=42),
    )
    # Two drones in units; structures list has ready+pending pool.
    # world_state counts non-structures from units only once each.
    ws = world_state_from_bot(bot)
    assert ws.minerals == 150
    assert ws.game_loop == 42
    assert ws.ready("SPAWNINGPOOL") == 1
    assert ws.pending("SPAWNINGPOOL") == 1
    assert ws.total("SPAWNINGPOOL") == 2
    assert ws.own_start == (1.0, 2.0)
    assert ws.enemy_start == (90.0, 90.0)
    assert ws.larva == 2
