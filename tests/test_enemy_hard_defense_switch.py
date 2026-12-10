"""Early tech switch when visible army hard-counters pure Zerglings."""

from types import SimpleNamespace

from sc2.position import Point2

from src.agent.commands import CommandType
from src.teacher.army_planner import ArmySituation, plan_army
from src.teacher.kernel import TeacherKernel
from src.teacher.scout import (
    ScoutBlackboard,
    _enemy_hard_defense_visible,
    enemy_forces_ling_retreat,
    enemy_ling_parity_forces_retreat,
    enemy_queen_drone_ball_forces_retreat,
    update_scout_from_bot,
)
from src.teacher.strategy import make_switcher
from src.teacher.world_state import WorldState


def test_hard_defense_thresholds():
    # User contract: Zealot / Adept / Marine ball / first Roach force peel.
    assert _enemy_hard_defense_visible({"ZEALOT": 1}) is True
    assert _enemy_hard_defense_visible({"ADEPT": 1}) is True
    assert _enemy_hard_defense_visible({"MARINE": 3}) is True
    assert _enemy_hard_defense_visible({"ROACH": 1}) is True  # L30: first Roach
    assert _enemy_hard_defense_visible({"ROACH": 2}) is True
    assert _enemy_hard_defense_visible({"STALKER": 2}) is True
    assert _enemy_hard_defense_visible({"RAVAGER": 1}) is True
    assert _enemy_hard_defense_visible({"MARAUDER": 2}) is True
    assert _enemy_hard_defense_visible({"SIEGETANKSIEGED": 1}) is True
    # Light screens that must not abort the dive.
    assert _enemy_hard_defense_visible({"MARINE": 2}) is False
    assert _enemy_hard_defense_visible({"STALKER": 1}) is False
    assert _enemy_hard_defense_visible({}) is False
    # Roach Warren is not an army count — warren alone must not peel (L30).
    assert _enemy_hard_defense_visible({"ROACHWARREN": 1}) is False
    # Zerglings alone without own count do not latch (need own_lings for L27).
    assert _enemy_hard_defense_visible({"ZERGLING": 8}) is False


def test_enemy_ling_parity_thresholds():
    """L27: roughly same count (slack 2), not exact equality only."""
    # Equal / slightly fewer enemy still peels.
    assert enemy_ling_parity_forces_retreat({"ZERGLING": 8}, own_lings=8) is True
    assert enemy_ling_parity_forces_retreat({"ZERGLING": 6}, own_lings=8) is True
    assert enemy_forces_ling_retreat({"ZERGLING": 10}, own_lings=8) is True
    # Clearly fewer → keep diving.
    assert enemy_ling_parity_forces_retreat({"ZERGLING": 5}, own_lings=8) is False
    assert enemy_forces_ling_retreat({"ZERGLING": 5}, own_lings=8) is False
    # Tiny waves do not latch.
    assert enemy_ling_parity_forces_retreat({"ZERGLING": 3}, own_lings=8) is False
    assert enemy_ling_parity_forces_retreat({"ZERGLING": 4}, own_lings=2) is False
    assert enemy_ling_parity_forces_retreat({"ZERGLING": 4}, own_lings=4) is True
    # Burrowed lings count.
    assert (
        enemy_ling_parity_forces_retreat({"ZERGLINGBURROWED": 8}, own_lings=8)
        is True
    )


def test_zvz_ling_parity_switches_to_roach():
    """L27: Zerg hard-defense (ling parity latch) → roach_transition."""
    switcher = make_switcher("ling_rush")
    scout = ScoutBlackboard(
        enemy_hard_defense=True,
        enemy_race="Zerg",
        enemy_expanded=False,
        enemy_army_counts={"ZERGLING": 8},
    )
    kernel = TeacherKernel(switcher=switcher, scout=scout)
    result = kernel.step(
        WorldState(game_loop=1000, unit_counts={"DRONE": 14, "ZERGLING": 8})
    )
    assert result.switched_to == "roach_transition"
    assert result.strategy == "roach_transition"


def test_zvz_ling_parity_peels_to_runby():
    """L27: roughly equal enemy lings → tip/run-by, not force_forward dive."""
    sit = ArmySituation(
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        enemy_natural=(80.0, 50.0),
        own_army_power=40.0,
        enemy_army_power=40.0,
        ling_runby=True,
        ling_commit_dive=False,
        anti_ling_peel_latched=True,
        enemy_expanded=False,
        enemy_army_counts={"ZERGLING": 8},
        own_ling_count=8,
    )
    intent = plan_army(sit, attack_gate_open=False, defend_gate_open=False)
    assert intent.reason == "ling_runby_split"
    assert intent.force_forward is False
    assert intent.detachment_size is not None
    assert int(intent.detachment_size) == 2
    assert intent.hold_pos is not None


def test_zvz_fewer_enemy_lings_keeps_diving():
    """L27: clearly fewer enemy lings → keep full-pack worker dive."""
    sit = ArmySituation(
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        enemy_natural=(80.0, 50.0),
        own_army_power=40.0,
        enemy_army_power=10.0,
        ling_runby=True,
        ling_commit_dive=True,
        anti_ling_peel_latched=False,
        enemy_expanded=False,
        enemy_army_counts={"ZERGLING": 3},
        own_ling_count=10,
    )
    intent = plan_army(sit, attack_gate_open=False, defend_gate_open=False)
    assert intent.reason == "ling_worker_pressure"
    assert intent.force_forward is True
    assert intent.detachment_size is None


def test_queen_drone_ball_thresholds():
    """L29: Queen + nearby drones needs ≥12 Lings; fewer → peel."""
    assert (
        enemy_queen_drone_ball_forces_retreat(
            {"QUEEN": 1}, own_lings=6, drones_near_queen=True
        )
        is True
    )
    assert (
        enemy_forces_ling_retreat(
            {"QUEEN": 1}, own_lings=6, drones_near_queen=True
        )
        is True
    )
    # Enough Lings → keep diving.
    assert (
        enemy_queen_drone_ball_forces_retreat(
            {"QUEEN": 1}, own_lings=12, drones_near_queen=True
        )
        is False
    )
    assert (
        enemy_forces_ling_retreat(
            {"QUEEN": 1}, own_lings=12, drones_near_queen=True
        )
        is False
    )
    # Queen alone (no drones nearby) → keep diving.
    assert (
        enemy_queen_drone_ball_forces_retreat(
            {"QUEEN": 1}, own_lings=6, drones_near_queen=False
        )
        is False
    )
    assert (
        enemy_forces_ling_retreat(
            {"QUEEN": 1}, own_lings=6, drones_near_queen=False
        )
        is False
    )


def test_queen_drone_ball_peels_to_runby():
    """L29: small wave vs Queen+drones → tip/run-by, not force_forward."""
    sit = ArmySituation(
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        enemy_natural=(80.0, 50.0),
        own_army_power=30.0,
        enemy_army_power=40.0,
        ling_runby=True,
        ling_commit_dive=False,
        anti_ling_peel_latched=True,
        enemy_expanded=False,
        enemy_army_counts={"QUEEN": 1},
        own_ling_count=6,
        enemy_queen_drone_ball=True,
    )
    intent = plan_army(sit, attack_gate_open=False, defend_gate_open=False)
    assert intent.reason == "ling_runby_split"
    assert intent.force_forward is False
    assert int(intent.detachment_size or 0) == 2


def test_queen_drone_ball_with_enough_lings_keeps_diving():
    """L29: ≥12 Lings can try the Queen+drone fight."""
    sit = ArmySituation(
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        enemy_natural=(80.0, 50.0),
        own_army_power=60.0,
        enemy_army_power=40.0,
        ling_runby=True,
        ling_commit_dive=True,
        anti_ling_peel_latched=False,
        enemy_expanded=False,
        enemy_army_counts={"QUEEN": 1},
        own_ling_count=12,
        enemy_queen_drone_ball=True,
    )
    intent = plan_army(sit, attack_gate_open=False, defend_gate_open=False)
    assert intent.reason == "ling_worker_pressure"
    assert intent.force_forward is True


def test_queen_drone_ball_switches_to_roach():
    """L29: Queen+drone hard-defense latch → roach_transition on ZvZ."""
    switcher = make_switcher("ling_rush")
    scout = ScoutBlackboard(
        enemy_hard_defense=True,
        enemy_queen_drone_ball=True,
        enemy_race="Zerg",
        enemy_expanded=False,
        enemy_army_counts={"QUEEN": 1},
    )
    kernel = TeacherKernel(switcher=switcher, scout=scout)
    result = kernel.step(
        WorldState(game_loop=1000, unit_counts={"DRONE": 14, "ZERGLING": 6})
    )
    assert result.switched_to == "roach_transition"


def test_update_scout_latches_queen_drone_ball():
    """L29: visible Queen with nearby Drone + few Lings latches hard defense."""
    queen = SimpleNamespace(
        type_id=SimpleNamespace(name="QUEEN"),
        position=Point2((100.0, 100.0)),
    )
    drone = SimpleNamespace(
        type_id=SimpleNamespace(name="DRONE"),
        position=Point2((102.0, 100.0)),
    )
    own_ling = SimpleNamespace(type_id=SimpleNamespace(name="ZERGLING"))
    bot = SimpleNamespace(
        enemy_race=None,
        enemy_structures=[],
        enemy_units=[queen, drone],
        units=[own_ling] * 6,
        enemy_start_locations=[],
        start_location=None,
    )
    scout = update_scout_from_bot(ScoutBlackboard(enemy_race="Zerg"), bot)
    assert scout.enemy_queen_drone_ball is True
    assert scout.enemy_hard_defense is True
    assert scout.enemy_army_counts.get("QUEEN", 0) >= 1


def test_enemy_roach_warren_switches_to_roach_immediately():
    """L30: spy Roach Warren → roach_transition (no timing-wave wait)."""
    switcher = make_switcher("ling_rush")
    scout = ScoutBlackboard(
        enemy_roach_warren=True,
        enemy_race="Zerg",
        enemy_expanded=False,
    )
    kernel = TeacherKernel(switcher=switcher, scout=scout)
    result = kernel.step(
        WorldState(game_loop=500, unit_counts={"DRONE": 12, "ZERGLING": 8})
    )
    assert result.switched_to == "roach_transition"
    assert result.strategy == "roach_transition"


def test_roach_warren_alone_keeps_ling_dive():
    """L30: warren (even building) switches eco but does not peel with 0 Roaches."""
    switcher = make_switcher("roach_transition")
    kernel = TeacherKernel(switcher=switcher)
    kernel.scout.enemy_roach_warren = True
    kernel.scout.enemy_hard_defense = False
    kernel.scout.enemy_army_counts = {}
    kernel.army_situation = ArmySituation(
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        enemy_natural=(80.0, 50.0),
        enemy_third=(70.0, 90.0),
        own_army_power=40.0,
        enemy_army_power=5.0,
        enemy_army_counts={},
        own_ling_count=10,
    )
    world = WorldState(
        minerals=200,
        vespene=0,
        larva=4,
        supply_left=20,
        unit_counts={"DRONE": 12, "ZERGLING": 10},
        structure_counts={"HATCHERY": 1, "SPAWNINGPOOL": 1, "EXTRACTOR": 1},
        townhall_count=1,
        game_loop=2000,
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        enemy_natural=(80.0, 50.0),
    )
    result = kernel.step(world)
    assert result.army_intent is not None
    assert result.army_intent.reason == "ling_worker_pressure"
    assert result.army_intent.force_forward is True
    assert enemy_forces_ling_retreat({}) is False
    assert enemy_forces_ling_retreat({"ROACHWARREN": 1}) is False


def test_first_enemy_roach_peels_to_runby():
    """L30/L3: first visible Roach peels leftover Lings to run-by."""
    switcher = make_switcher("roach_transition")
    kernel = TeacherKernel(switcher=switcher)
    kernel.scout.enemy_roach_warren = True
    kernel.scout.enemy_army_counts = {"ROACH": 1}
    kernel.army_situation = ArmySituation(
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        enemy_natural=(80.0, 50.0),
        enemy_third=(70.0, 90.0),
        own_army_power=40.0,
        enemy_army_power=20.0,
        enemy_army_counts={"ROACH": 1},
        own_ling_count=10,
    )
    world = WorldState(
        minerals=200,
        vespene=0,
        larva=4,
        supply_left=20,
        unit_counts={"DRONE": 12, "ZERGLING": 10},
        structure_counts={"HATCHERY": 1, "SPAWNINGPOOL": 1, "EXTRACTOR": 1},
        townhall_count=1,
        game_loop=2000,
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        enemy_natural=(80.0, 50.0),
    )
    result = kernel.step(world)
    assert result.army_intent is not None
    assert result.army_intent.reason == "ling_runby_split"
    assert result.army_intent.force_forward is False
    assert enemy_forces_ling_retreat({"ROACH": 1}) is True


def test_update_scout_latches_enemy_roach_warren():
    """L30: visible ROACHWARREN latches the eco-switch flag."""
    warren = SimpleNamespace(type_id=SimpleNamespace(name="ROACHWARREN"))
    bot = SimpleNamespace(
        enemy_race=None,
        enemy_structures=[warren],
        enemy_units=[],
        units=[],
        enemy_start_locations=[],
        start_location=None,
    )
    scout = update_scout_from_bot(ScoutBlackboard(enemy_race="Zerg"), bot)
    assert scout.enemy_roach_warren is True
    assert "ROACHWARREN" in scout.visible_structure_types
    # Building warren must not latch hard_defense / peel by itself.
    assert scout.enemy_hard_defense is False


def test_hard_defense_switches_without_timing_wave():
    """Strong army during the dive switches eco immediately (no peak≥6 wait)."""
    switcher = make_switcher("ling_rush")
    scout = ScoutBlackboard(enemy_hard_defense=True, enemy_race="Protoss")
    kernel = TeacherKernel(switcher=switcher, scout=scout)
    result = kernel.step(WorldState(game_loop=1000, unit_counts={"DRONE": 16}))
    assert result.switched_to == "roach_transition"
    assert result.strategy == "roach_transition"


def test_hard_defense_protoss_switches_to_roach():
    switcher = make_switcher("ling_rush")
    scout = ScoutBlackboard(
        enemy_hard_defense=True,
        enemy_race="Protoss",
        timing_wave_sent=True,
    )
    kernel = TeacherKernel(switcher=switcher, scout=scout)
    result = kernel.step(WorldState(game_loop=1000, unit_counts={"DRONE": 16}))
    assert result.switched_to == "roach_transition"


def test_hard_defense_terran_switches_to_bane():
    switcher = make_switcher("ling_rush")
    scout = ScoutBlackboard(
        enemy_hard_defense=True,
        enemy_race="Terran",
        timing_wave_sent=True,
    )
    kernel = TeacherKernel(switcher=switcher, scout=scout)
    result = kernel.step(WorldState(game_loop=1000))
    assert result.switched_to == "bane_transition"


def test_army_crushed_still_switches_by_race_after_timing():
    switcher = make_switcher("ling_rush")
    scout = ScoutBlackboard(
        army_crushed=True,
        enemy_race="Terran",
        timing_wave_sent=True,
    )
    kernel = TeacherKernel(switcher=switcher, scout=scout)
    result = kernel.step(WorldState(game_loop=1000))
    assert result.switched_to == "bane_transition"


def test_ling_rush_early_lings_dive_even_before_speed():
    """Pooled Zerglings (≥6) force_forward dive before speed; speed unlocks YAML wave."""
    switcher = make_switcher("ling_rush")
    kernel = TeacherKernel(switcher=switcher)
    base = dict(
        minerals=50,
        vespene=0,
        supply_left=10,
        larva=5,
        unit_counts={"DRONE": 12, "ZERGLING": 8, "OVERLORD": 2},
        structure_counts={
            "HATCHERY": 1,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
        },
        game_loop=800,
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        enemy_natural=(80.0, 50.0),
    )
    no_speed = kernel.step(WorldState(**base))
    atk = [c for c in (no_speed.standing or []) if c.command_type == CommandType.ATTACK]
    assert len(atk) == 1
    assert atk[0].force_forward is True
    assert float(atk[0].target_pos.x) == 100.0

    with_speed = kernel.step(
        WorldState(**base, upgrades={"ZERGLINGMOVEMENTSPEED"})
    )
    atk_speed = [
        c for c in (with_speed.standing or []) if c.command_type == CommandType.ATTACK
    ]
    assert len(atk_speed) == 1
    assert atk_speed[0].force_forward is True
    assert float(atk_speed[0].target_pos.x) == 100.0


def test_ling_rush_peels_to_runby_when_zealot_visible():
    """Zealot → tip/3rd run-by + eco switch; do not keep diving the main."""
    switcher = make_switcher("ling_rush")
    kernel = TeacherKernel(switcher=switcher)
    kernel.scout.enemy_army_counts = {"ZEALOT": 1}
    kernel.scout.enemy_hard_defense = True
    kernel.scout.enemy_race = "Protoss"
    result = kernel.step(
        WorldState(
            minerals=50,
            vespene=0,
            supply_left=10,
            larva=5,
            unit_counts={"DRONE": 12, "ZERGLING": 8, "OVERLORD": 2},
            structure_counts={
                "HATCHERY": 1,
                "SPAWNINGPOOL": 1,
                "EXTRACTOR": 1,
            },
            game_loop=800,
            own_start=(10.0, 10.0),
            enemy_start=(100.0, 100.0),
            enemy_natural=(80.0, 50.0),
            enemy_third=(55.0, 95.0),
        )
    )
    assert result.switched_to == "roach_transition"
    assert result.army_intent is not None
    assert result.army_intent.reason == "ling_runby_split"
    assert result.army_intent.rest_forward is True
    # Tip at the enemy natural; rest near main off leave path.
    assert float(result.army_intent.target_pos.x) == 80.0
    assert float(result.army_intent.target_pos.y) == 50.0
    assert float(result.army_intent.hold_pos.x) == 55.0
    assert 28.0 <= float(
        result.army_intent.hold_pos.distance_to(Point2((100.0, 100.0)))
    ) <= 55.0


def test_hard_defense_without_enemy_expo_still_roach_transition():
    """1-base hard defense, no empty-natural latch → expand-first roach."""
    switcher = make_switcher("ling_rush")
    scout = ScoutBlackboard(
        enemy_hard_defense=True,
        enemy_race="Protoss",
        enemy_natural_empty=False,
        enemy_expanded=False,
    )
    kernel = TeacherKernel(switcher=switcher, scout=scout)
    result = kernel.step(WorldState(game_loop=1000, unit_counts={"DRONE": 16}))
    assert result.switched_to == "roach_transition"


def test_hard_defense_with_enemy_expanded_stays_ling_rush():
    """Enemy natural up → keep flooding Lings; no roach/bane switch."""
    from src.teacher.army_planner import ArmySituation, VisibleExpo

    switcher = make_switcher("ling_rush")
    scout = ScoutBlackboard(
        enemy_hard_defense=True,
        enemy_expanded=True,
        enemy_race="Protoss",
        enemy_army_counts={"ZEALOT": 1},
    )
    kernel = TeacherKernel(switcher=switcher, scout=scout)
    # Natural Nexus still standing — flood stays on the FE (not continue-main).
    kernel.army_situation = ArmySituation(
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        enemy_natural=(80.0, 50.0),
        enemy_expanded=True,
        unprotected_expos=(VisibleExpo(x=80.0, y=50.0, defender_power=10.0),),
        known_enemy_buildings=((80.0, 50.0),),
        own_army_power=40.0,
    )
    result = kernel.step(
        WorldState(
            game_loop=1000,
            unit_counts={"DRONE": 14, "ZERGLING": 12},
            structure_counts={"HATCHERY": 1, "SPAWNINGPOOL": 1},
            own_start=(10.0, 10.0),
            enemy_start=(100.0, 100.0),
            enemy_natural=(80.0, 50.0),
        )
    )
    assert result.switched_to is None
    assert result.strategy == "ling_rush"
    assert result.army_intent is not None
    assert result.army_intent.reason == "ling_flood_expanded"
    assert result.army_intent.force_forward is True
    assert result.army_intent.detachment_size is None
