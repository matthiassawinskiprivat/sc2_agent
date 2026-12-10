"""Run-by staging: off-path rest park + range-aware tip watch."""

from types import SimpleNamespace
from unittest.mock import MagicMock

from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2

from src.agent.commands import Command, CommandType
from src.runtime.stub_combat_controller import StubCombatController
from src.teacher.army_planner import ArmySituation, plan_army
from src.teacher.runby_geometry import (
    dist_point_to_segment,
    enemy_has_ranged_combatants,
    enemy_runby_move_out_confirmed,
    pull_point_out_of_range,
    rest_clears_leave_paths,
    runby_rest_staging_point,
    runby_tip_watch_flanks,
    runby_tip_watch_point,
    tip_keep_out_radius,
)


def test_move_out_confirmed_past_natural_not_mid_map_only():
    """
    L17: leave fires once the army is past the natural toward us — not only
    when closer to our main than theirs (that was too late).
    """
    own = Point2((10.0, 10.0))
    enemy = Point2((100.0, 100.0))
    natural = Point2((80.0, 50.0))

    class _U:
        def __init__(self, x, y):
            self.position = Point2((x, y))

    # Holding natural / main → not leave.
    assert (
        enemy_runby_move_out_confirmed(
            [_U(78.0, 48.0)], enemy, own, natural=natural
        )
        is False
    )
    assert (
        enemy_runby_move_out_confirmed(
            [_U(98.0, 98.0)], enemy, own, natural=natural
        )
        is False
    )
    # Just past natural toward us — still closer to *their* main than ours
    # (old mid-map rule would miss this; new natural-leave rule must fire).
    past = Point2(
        (
            float(natural.x) + (float(own.x) - float(natural.x)) * 0.15,
            float(natural.y) + (float(own.y) - float(natural.y)) * 0.15,
        )
    )
    assert float(past.distance_to(natural)) > 12.0
    assert float(past.distance_to(own)) > float(past.distance_to(enemy))
    assert (
        enemy_runby_move_out_confirmed(
            [_U(past.x, past.y)], enemy, own, natural=natural
        )
        is True
    )


def test_rest_staging_clears_attack_corridor():
    own = Point2((10.0, 10.0))
    enemy = Point2((100.0, 100.0))
    natural = Point2((55.0, 55.0))
    stage = runby_rest_staging_point(own, enemy, natural=natural, third=None)
    assert rest_clears_leave_paths(stage, own, enemy, natural=natural)
    assert 28.0 <= float(stage.distance_to(enemy)) <= 55.0


def test_rest_staging_not_thin_skim_on_leave_path():
    """L16: homeward-of-natural alone sits ON natural→own — rest must not."""
    own = Point2((10.0, 10.0))
    enemy = Point2((100.0, 100.0))
    natural = Point2((80.0, 50.0))
    homeward = Point2(
        (
            float(natural.x) + (float(own.x) - float(natural.x)) * 0.30,
            float(natural.y) + (float(own.y) - float(natural.y)) * 0.30,
        )
    )
    assert rest_clears_leave_paths(homeward, own, enemy, natural=natural) is False
    stage = runby_rest_staging_point(
        own, enemy, natural=natural, third=Point2((70.0, 90.0))
    )
    assert rest_clears_leave_paths(stage, own, enemy, natural=natural)
    assert 28.0 <= float(stage.distance_to(enemy)) <= 55.0
    assert stage != homeward


def test_rest_staging_keeps_off_path_third():
    own = Point2((10.0, 10.0))
    enemy = Point2((100.0, 100.0))
    # Far enough from main (≥40) and off the corridor.
    third = Point2((55.0, 95.0))
    stage = runby_rest_staging_point(
        own, enemy, natural=Point2((80.0, 50.0)), third=third
    )
    assert stage == third


def test_rest_staging_rejects_third_too_close_to_main():
    """L15: third under HG free-shot / on leave path must not be the rest park."""
    own = Point2((10.0, 10.0))
    enemy = Point2((100.0, 100.0))
    third = Point2((70.0, 90.0))  # on leave path / too tight
    stage = runby_rest_staging_point(
        own, enemy, natural=Point2((80.0, 50.0)), third=third
    )
    assert stage != third
    assert float(stage.distance_to(enemy)) >= 28.0
    assert float(stage.distance_to(enemy)) <= 55.0


def test_rest_staging_not_on_natural():
    """L10: natural must not become the rest park."""
    own = Point2((10.0, 10.0))
    enemy = Point2((100.0, 100.0))
    natural = Point2((80.0, 50.0))
    stage = runby_rest_staging_point(
        own, enemy, natural=natural, third=None
    )
    assert float(stage.distance_to(natural)) >= 10.0
    assert rest_clears_leave_paths(stage, own, enemy, natural=natural)
    assert 28.0 <= float(stage.distance_to(enemy)) <= 55.0


def test_rest_staging_close_to_main_off_leave_path():
    """
    L10/L15: rest near the main (not mid-map), off natural→own leave path.
    """
    own = Point2((10.0, 10.0))
    enemy = Point2((100.0, 100.0))
    natural = Point2((80.0, 50.0))
    stage = runby_rest_staging_point(
        own, enemy, natural=natural, third=None
    )
    assert 28.0 <= float(stage.distance_to(enemy)) <= 55.0
    assert rest_clears_leave_paths(stage, own, enemy, natural=natural)
    # Must be closer to the enemy than mid-map.
    mid = Point2((55.0, 55.0))
    assert float(stage.distance_to(enemy)) < float(mid.distance_to(enemy))


def test_rest_staging_clear_of_enemy_main_highground():
    """L15: rest outside HG free-shot (≥28) but still near main (≤55)."""
    own = Point2((10.0, 10.0))
    enemy = Point2((100.0, 100.0))
    natural = Point2((55.0, 55.0))
    stage = runby_rest_staging_point(own, enemy, natural=natural, third=None)
    assert 28.0 <= float(stage.distance_to(enemy)) <= 55.0
    assert dist_point_to_segment(stage, own, enemy) >= 20.0


def test_tip_at_enemy_natural():
    """L3/L14: tip posts sit at the enemy natural (scout move-out, stay alive)."""
    own = Point2((10.0, 10.0))
    enemy = Point2((100.0, 100.0))
    natural = Point2((80.0, 50.0))
    rest = Point2((55.0, 95.0))
    watch = runby_tip_watch_point(
        own, enemy, natural=natural, rest_stage=rest
    )
    assert float(watch.distance_to(natural)) <= 6.0
    assert float(watch.distance_to(rest)) > float(watch.distance_to(natural))
    a, b = runby_tip_watch_flanks(
        own, enemy, natural=natural, rest_stage=rest
    )
    assert a != b
    for p in (a, b):
        assert float(p.distance_to(natural)) <= 8.0


def test_tip_watch_sees_leave_path_not_deep_rest():
    """L14: tip must not be yanked toward deep rest (miss move-out)."""
    own = Point2((10.0, 10.0))
    enemy = Point2((100.0, 100.0))
    natural = Point2((55.0, 55.0))
    rest = Point2((70.0, 90.0))
    watch = runby_tip_watch_point(
        own, enemy, natural=natural, rest_stage=rest
    )
    assert float(watch.distance_to(natural)) <= 8.0
    assert float(watch.distance_to(rest)) > float(watch.distance_to(natural))


def test_tip_flanks_cover_both_sides_of_leave_path():
    """L14: two tip posts on opposite flanks at the natural."""
    own = Point2((10.0, 10.0))
    enemy = Point2((100.0, 100.0))
    natural = Point2((55.0, 55.0))
    rest = Point2((70.0, 90.0))
    a, b = runby_tip_watch_flanks(
        own, enemy, natural=natural, rest_stage=rest
    )
    assert a != b
    assert float(a.distance_to(b)) >= 6.0
    for p in (a, b):
        assert float(p.distance_to(natural)) <= 8.0


def test_tip_watch_pulled_off_enemy_main_ramp():
    """Watch on the ramp must be pulled clear of the main (≥22)."""
    from src.teacher.runby_geometry import pull_tip_off_enemy_main

    enemy = Point2((100.0, 100.0))
    own = Point2((10.0, 10.0))
    near_ramp = Point2((95.0, 95.0))
    safe = pull_tip_off_enemy_main(near_ramp, enemy, toward=own, min_clearance=22.0)
    assert float(safe.distance_to(enemy)) >= 22.0 - 1e-6


def test_dive_clear_ignores_soft_main_garrison_blocks_leaving_ball():
    from src.teacher.runby_geometry import runby_worker_dive_clear

    rest = Point2((70.0, 90.0))
    main = Point2((100.0, 100.0))
    # Typeless / soft body in main — do not park the run-by forever.
    garrison = [SimpleNamespace(position=Point2((98.0, 99.0)))]
    assert runby_worker_dive_clear(rest, main, garrison) is True
    # On rest→main segment, outside main garrison radius (~22).
    leaving = [SimpleNamespace(position=Point2((74.5, 91.5)))]
    assert runby_worker_dive_clear(rest, main, leaving) is False


def test_dive_clear_allows_army_already_behind_rest_toward_home():
    """L17: leaving wave brushing / past the rest park must not block the dive."""
    from src.teacher.runby_geometry import runby_worker_dive_clear

    rest = Point2((70.0, 90.0))
    main = Point2((100.0, 100.0))
    home = Point2((10.0, 10.0))
    behind = rest.towards(home, 8.0)
    assert runby_worker_dive_clear(
        rest, main, [SimpleNamespace(position=behind)]
    ) is True


def test_dive_clear_blocks_hard_anti_ling_in_main():
    """L13: Adept/Zealot on the mineral line blocks rest worker dive."""
    from sc2.ids.unit_typeid import UnitTypeId

    from src.teacher.runby_geometry import runby_worker_dive_clear

    rest = Point2((70.0, 90.0))
    main = Point2((100.0, 100.0))
    adept = SimpleNamespace(
        position=Point2((98.0, 99.0)), type_id=UnitTypeId.ADEPT
    )
    assert runby_worker_dive_clear(rest, main, [adept]) is False
    zealot = SimpleNamespace(
        position=Point2((97.0, 98.0)), type_id=UnitTypeId.ZEALOT
    )
    assert runby_worker_dive_clear(rest, main, [zealot]) is False


def test_tip_keep_out_grows_with_stalker_range():
    zeal = SimpleNamespace(ground_range=0.1)
    stalker = SimpleNamespace(ground_range=6.0)
    assert tip_keep_out_radius([zeal]) == 9.0
    assert tip_keep_out_radius([stalker]) >= 11.0
    assert enemy_has_ranged_combatants([stalker]) is True
    assert enemy_has_ranged_combatants([zeal]) is False


def test_pull_watch_away_from_ranged():
    watch = Point2((80.0, 50.0))
    park = Point2((70.0, 90.0))
    stalker = SimpleNamespace(position=Point2((81.0, 51.0)), ground_range=6.0)
    safe = pull_point_out_of_range(
        watch, [stalker], toward=park, keep_out=11.0
    )
    assert float(safe.distance_to(stalker.position)) >= 11.0 - 1e-6


def _unit(*, tag: int, type_id, x: float, y: float, ground_range: float = 0.1):
    u = MagicMock()
    u.tag = tag
    u.type_id = type_id
    u.is_structure = False
    u.is_worker = False
    u.position = Point2((x, y))
    u.health = 100.0
    u.health_max = 100.0
    u.shield = 0.0
    u.ground_dps = 10.0
    u.ground_range = ground_range
    u.air_dps = 0.0
    u.is_flying = False
    u.armor = 0.0
    u.armor_upgrade_level = 0
    u.bonus_damage = None
    u.weapon_cooldown = 0.0
    u.attack = MagicMock(return_value="atk")
    u.move = MagicMock(return_value="move")
    u.distance_to = lambda other, _p=Point2((x, y)): _p.distance_to(
        other if isinstance(other, Point2) else other.position
    )
    return u


def test_tip_does_not_poke_natural_into_stalker_range():
    """Ranged on the ramp: tip must not keep walking onto the watch point."""
    home = Point2((10.0, 10.0))
    enemy = Point2((100.0, 100.0))
    watch = Point2((80.0, 50.0))
    park = Point2((70.0, 90.0))
    tip = [
        _unit(tag=1, type_id=UnitTypeId.ZERGLING, x=78.0, y=52.0),
        _unit(tag=2, type_id=UnitTypeId.ZERGLING, x=79.0, y=52.0),
    ]
    rest = [
        _unit(tag=i, type_id=UnitTypeId.ZERGLING, x=68.0 + i, y=88.0)
        for i in range(3, 9)
    ]
    stalkers = [
        _unit(
            tag=50 + i,
            type_id=UnitTypeId.STALKER,
            x=82.0 + i,
            y=50.0,
            ground_range=6.0,
        )
        for i in range(2)
    ]
    adepts = [
        _unit(
            tag=60,
            type_id=UnitTypeId.ADEPT,
            x=81.0,
            y=52.0,
            ground_range=5.0,
        )
    ]
    th = SimpleNamespace(position=home, tag=100)
    townhalls = MagicMock()
    townhalls.exists = True
    townhalls.first = th
    townhalls.__iter__ = lambda self: iter([th])
    bot = SimpleNamespace(
        do=MagicMock(),
        start_location=home,
        enemy_start_locations=[enemy],
        townhalls=townhalls,
        units=tip + rest,
        enemy_units=stalkers + adepts,
        enemy_structures=[],
        has_creep=lambda p: True,
        game_info=SimpleNamespace(map_ramps=[]),
        unit_tags_received_action=set(),
    )
    ctrl = StubCombatController()
    ctrl._expo_watch_tip_tags = {1, 2}
    ctrl.apply(
        bot,
        Command(
            command_type=CommandType.DEFEND,
            target_pos=watch,
            engage_army=False,
            detachment_size=2,
            hold_pos=park,
            rest_forward=True,
        ),
    )
    for u in tip:
        u.attack.assert_not_called()
        u.move.assert_called()
        dest = u.move.call_args[0][0]
        # Must not sit on the natural watch under the stalkers.
        assert float(Point2((dest.x, dest.y)).distance_to(watch)) > 1.0
        for e in stalkers + adepts:
            assert float(Point2((dest.x, dest.y)).distance_to(e.position)) >= 9.0


def test_should_surround_lone_zealot_not_stalker():
    from src.teacher.runby_geometry import should_surround_lone_melee

    lings = [SimpleNamespace() for _ in range(10)]
    zealot = SimpleNamespace(ground_range=0.1)
    stalker = SimpleNamespace(ground_range=6.0)
    assert should_surround_lone_melee(lings, [zealot]) is True
    assert should_surround_lone_melee(lings, [stalker]) is False
    assert should_surround_lone_melee(lings[:3], [zealot]) is False


def test_rest_surrounds_lone_chasing_zealot_not_move_locked():
    """Zealot walks into the staging pack → surround; do not spam move(park)."""
    home = Point2((10.0, 10.0))
    enemy = Point2((100.0, 100.0))
    watch = Point2((80.0, 50.0))
    park = Point2((70.0, 90.0))
    tip = [
        _unit(tag=1, type_id=UnitTypeId.ZERGLING, x=78.0, y=55.0),
        _unit(tag=2, type_id=UnitTypeId.ZERGLING, x=79.0, y=55.0),
    ]
    rest = [
        _unit(tag=i, type_id=UnitTypeId.ZERGLING, x=69.0 + (i % 3), y=89.0)
        for i in range(3, 13)
    ]
    zealot = _unit(
        tag=50, type_id=UnitTypeId.ZEALOT, x=71.0, y=90.0, ground_range=0.1
    )
    th = SimpleNamespace(position=home, tag=100)
    townhalls = MagicMock()
    townhalls.exists = True
    townhalls.first = th
    townhalls.__iter__ = lambda self: iter([th])
    bot = SimpleNamespace(
        do=MagicMock(),
        start_location=home,
        enemy_start_locations=[enemy],
        townhalls=townhalls,
        units=tip + rest,
        enemy_units=[zealot],
        enemy_structures=[],
        has_creep=lambda p: True,
        game_info=SimpleNamespace(map_ramps=[]),
        unit_tags_received_action=set(),
    )
    ctrl = StubCombatController()
    ctrl._expo_watch_tip_tags = {1, 2}
    ctrl.apply(
        bot,
        Command(
            command_type=CommandType.DEFEND,
            target_pos=watch,
            engage_army=False,
            detachment_size=2,
            hold_pos=park,
            rest_forward=True,
        ),
    )
    for u in rest:
        assert u.attack.called, "pack must surround the lone Zealot"
        assert u.attack.call_args[0][0] is zealot


def test_small_rest_flees_chasing_zealot_off_park():
    """Too few lings to surround → flee away from Zealot, not sit on park."""
    home = Point2((10.0, 10.0))
    enemy = Point2((100.0, 100.0))
    watch = Point2((80.0, 50.0))
    park = Point2((70.0, 90.0))
    tip = [
        _unit(tag=1, type_id=UnitTypeId.ZERGLING, x=78.0, y=55.0),
        _unit(tag=2, type_id=UnitTypeId.ZERGLING, x=79.0, y=55.0),
    ]
    rest = [
        _unit(tag=3, type_id=UnitTypeId.ZERGLING, x=70.0, y=90.0),
        _unit(tag=4, type_id=UnitTypeId.ZERGLING, x=71.0, y=90.0),
        _unit(tag=5, type_id=UnitTypeId.ZERGLING, x=72.0, y=90.0),
    ]
    zealot = _unit(
        tag=50, type_id=UnitTypeId.ZEALOT, x=71.0, y=91.0, ground_range=0.1
    )
    th = SimpleNamespace(position=home, tag=100)
    townhalls = MagicMock()
    townhalls.exists = True
    townhalls.first = th
    townhalls.__iter__ = lambda self: iter([th])
    bot = SimpleNamespace(
        do=MagicMock(),
        start_location=home,
        enemy_start_locations=[enemy],
        townhalls=townhalls,
        units=tip + rest,
        enemy_units=[zealot],
        enemy_structures=[],
        has_creep=lambda p: True,
        game_info=SimpleNamespace(map_ramps=[]),
        unit_tags_received_action=set(),
    )
    ctrl = StubCombatController()
    ctrl._expo_watch_tip_tags = {1, 2}
    ctrl.apply(
        bot,
        Command(
            command_type=CommandType.DEFEND,
            target_pos=watch,
            engage_army=False,
            detachment_size=2,
            hold_pos=park,
            rest_forward=True,
        ),
    )
    for u in rest:
        assert u.attack.called is False
        assert u.move.called
        dest = u.move.call_args[0][0]
        # Flee must not retarget the park under the Zealot.
        assert float(Point2((dest.x, dest.y)).distance_to(park)) > 2.0


def test_planner_runby_hold_pos_off_attack_path():
    sit = ArmySituation(
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        enemy_natural=(55.0, 55.0),  # on the corridor
        enemy_third=None,
        own_army_power=40.0,
        enemy_army_power=20.0,
        ling_runby=True,
        ling_commit_dive=False,
        enemy_army_counts={"ZEALOT": 1, "STALKER": 2},
    )
    intent = plan_army(sit, attack_gate_open=False, defend_gate_open=True)
    assert intent.reason == "ling_runby_split"
    assert intent.detachment_size == 2
    assert intent.rest_forward is True
    own = Point2((10.0, 10.0))
    enemy = Point2((100.0, 100.0))
    assert dist_point_to_segment(intent.hold_pos, own, enemy) >= 20.0
    assert 28.0 <= float(intent.hold_pos.distance_to(enemy)) <= 55.0
    # Tip at natural; rest off-path near main.
    assert float(intent.target_pos.x) == 55.0
    assert float(intent.target_pos.y) == 55.0


def test_tip_idle_assigns_dual_leave_path_flanks():
    """L14: combat sends the two tip lings to opposite leave-path posts."""
    home = Point2((10.0, 10.0))
    enemy = Point2((100.0, 100.0))
    natural = Point2((55.0, 55.0))
    park = Point2((70.0, 90.0))
    tip = [
        _unit(tag=1, type_id=UnitTypeId.ZERGLING, x=50.0, y=52.0),
        _unit(tag=2, type_id=UnitTypeId.ZERGLING, x=52.0, y=50.0),
    ]
    rest = [
        _unit(tag=i, type_id=UnitTypeId.ZERGLING, x=68.0 + i, y=88.0)
        for i in range(3, 9)
    ]
    th = SimpleNamespace(position=home, tag=100)
    townhalls = MagicMock()
    townhalls.exists = True
    townhalls.first = th
    townhalls.__iter__ = lambda self: iter([th])
    bot = SimpleNamespace(
        do=MagicMock(),
        start_location=home,
        enemy_start_locations=[enemy],
        townhalls=townhalls,
        units=tip + rest,
        enemy_units=[],
        enemy_structures=[],
        has_creep=lambda p: True,
        game_info=SimpleNamespace(map_ramps=[]),
        unit_tags_received_action=set(),
    )
    ctrl = StubCombatController()
    ctrl._expo_watch_tip_tags = {1, 2}
    ctrl.apply(
        bot,
        Command(
            command_type=CommandType.DEFEND,
            target_pos=natural,
            engage_army=False,
            detachment_size=2,
            hold_pos=park,
            rest_forward=True,
        ),
    )
    dests = []
    for u in tip:
        assert u.move.called
        d = u.move.call_args[0][0]
        dests.append(Point2((float(d.x), float(d.y))))
        assert dist_point_to_segment(dests[-1], home, enemy) <= 8.0
        assert float(dests[-1].distance_to(enemy)) >= 30.0
    assert float(dests[0].distance_to(dests[1])) >= 6.0
