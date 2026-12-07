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


def test_meets_economy_and_upgrade_predicates():
    world = WorldState(
        minerals=75,
        vespene=100,
        supply_left=0,
        larva=2,
        upgrades=set(),
    )
    assert world.meets({"vespene_gte": 100, "minerals_gte": 75})
    assert not world.meets({"vespene_gte": 101})
    assert not world.meets({"vespene_lt": 100})
    assert world.meets({"vespene_lt": 101})
    assert world.meets({"supply_left_lte": 0, "larva_gte": 1})
    assert world.meets({"larva_lt": 3})
    assert not world.meets({"larva_lt": 2})
    assert world.meets({"missing_upgrade": "ZERGLINGMOVEMENTSPEED"})
    assert world.meets({"upgrade_not_started": "ZERGLINGMOVEMENTSPEED"})
    world.pending_upgrades.add("ZERGLINGMOVEMENTSPEED")
    assert not world.meets({"upgrade_not_started": "ZERGLINGMOVEMENTSPEED"})
    assert world.meets({"upgrade_started": "ZERGLINGMOVEMENTSPEED"})
    world.pending_upgrades.clear()
    world.upgrades.add("ZERGLINGMOVEMENTSPEED")
    assert not world.meets({"missing_upgrade": "ZERGLINGMOVEMENTSPEED"})
    assert world.meets({"upgrade": {"ZERGLINGMOVEMENTSPEED": 1}})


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
        townhalls=[SimpleNamespace(is_ready=True)],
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
    assert ws.townhall_count == 1


def test_townhall_started_counts_pending_for_bo_gates():
    """Pending natural counts for townhall_gte — BO must not wait for ready."""
    main = SimpleNamespace(
        type_id=UnitTypeId.HATCHERY, is_structure=True, is_ready=True
    )
    natural = SimpleNamespace(
        type_id=UnitTypeId.HATCHERY, is_structure=True, is_ready=False
    )
    bot = SimpleNamespace(
        minerals=400,
        vespene=100,
        supply_used=20,
        supply_cap=30,
        supply_left=10,
        larva=[],
        units=[],
        structures=[main, natural],
        townhalls=[
            SimpleNamespace(is_ready=True),
            SimpleNamespace(is_ready=False),
        ],
        start_location=SimpleNamespace(x=1.0, y=2.0),
        enemy_start_locations=[],
        state=SimpleNamespace(game_loop=100),
    )
    ws = world_state_from_bot(bot)
    assert ws.townhall_count == 1
    assert ws.townhalls_started() == 2
    assert ws.ready("HATCHERY") == 1
    assert ws.pending("HATCHERY") == 1
    assert ws.meets({"townhall_gte": 2})
    assert ws.meets({"total": {"HATCHERY": 2}})
    assert not ws.meets({"ready": {"HATCHERY": 2}})
