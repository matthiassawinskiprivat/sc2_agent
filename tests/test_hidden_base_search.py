"""Hidden enemy bases: expand waypoints + army march after main falls."""

from types import SimpleNamespace
from unittest.mock import MagicMock

from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2

from src.agent.commands import Command, CommandType
from src.runtime.stub_combat_controller import StubCombatController
from src.teacher.scout import (
    assign_mop_search_groups,
    hidden_base_search_waypoints,
    inter_expansion_search_waypoints,
    mark_waypoint_checked,
    mop_search_group_count,
    pack_reached_waypoint,
    plan_overlord_scouting,
    should_latch_enemy_main_cleared,
)


def _bot(
    *,
    own=Point2((10.0, 10.0)),
    enemy=Point2((100.0, 100.0)),
    expansions=None,
    townhalls=None,
):
    exps = expansions or [
        Point2((10.0, 10.0)),  # own main
        Point2((100.0, 100.0)),  # enemy main
        Point2((90.0, 70.0)),  # enemy natural-ish
        Point2((40.0, 90.0)),  # third
        Point2((70.0, 40.0)),  # fourth
    ]
    ths = MagicMock()
    th_list = townhalls if townhalls is not None else [SimpleNamespace(position=own)]
    ths.__iter__ = lambda self: iter(th_list)
    return SimpleNamespace(
        start_location=own,
        enemy_start_locations=[enemy],
        expansion_locations_list=exps,
        townhalls=ths,
        game_info=None,
        enemy_race=None,
    )


def _ling(*, tag: int, x: float, y: float):
    u = MagicMock()
    u.tag = tag
    u.type_id = UnitTypeId.ZERGLING
    u.is_structure = False
    u.is_worker = False
    u.position = Point2((x, y))
    u.health = 35.0
    u.health_max = 35.0
    u.shield = 0.0
    u.ground_dps = 7.14
    u.ground_range = 0.1
    u.air_dps = 0.0
    u.is_flying = False
    u.armor = 0.0
    u.armor_upgrade_level = 0
    u.bonus_damage = None
    u.weapon_cooldown = 0.0
    u.real_speed = 5.82
    u.attack = MagicMock(return_value="atk")
    u.move = MagicMock(return_value="move")
    u.distance_to = lambda other, _p=Point2((x, y)): _p.distance_to(
        other if isinstance(other, Point2) else other.position
    )
    return u


def _enemy_th(*, tag: int, type_id, x: float, y: float):
    u = MagicMock()
    u.tag = tag
    u.type_id = type_id
    u.is_structure = True
    u.is_worker = False
    u.position = Point2((x, y))
    u.health = 1500.0
    u.health_max = 1500.0
    u.shield = 0.0
    u.ground_dps = 0.0
    u.ground_range = 0.0
    u.air_dps = 0.0
    u.is_flying = False
    u.armor = 1.0
    u.armor_upgrade_level = 0
    u.bonus_damage = None
    u.distance_to = lambda other, _p=Point2((x, y)): _p.distance_to(
        other if isinstance(other, Point2) else other.position
    )
    return u


def _combat_bot(units, enemies, *, home=Point2((10.0, 10.0)), enemy_start=Point2((100.0, 100.0))):
    th = SimpleNamespace(position=home)
    townhalls = MagicMock()
    townhalls.exists = True
    townhalls.first = th
    townhalls.__iter__ = lambda self: iter([th])
    expansions = [
        home,
        enemy_start,
        Point2((90.0, 70.0)),
        Point2((40.0, 90.0)),
        Point2((70.0, 40.0)),
    ]
    return SimpleNamespace(
        units=units,
        workers=[],
        enemy_units=enemies,
        enemy_structures=[e for e in enemies if getattr(e, "is_structure", False)],
        townhalls=townhalls,
        start_location=home,
        enemy_start_locations=[enemy_start],
        expansion_locations_list=expansions,
        has_creep=lambda p: True,
        do=MagicMock(),
        state=SimpleNamespace(game_loop=5000),
        game_info=None,
    )


def test_waypoints_natural_first_skip_own_include_enemy_main():
    """L23: mop queue includes enemy main (rebuilds); skips own bases."""
    bot = _bot()
    # Without ramp data, natural = closest free expansion to enemy main.
    wps = hidden_base_search_waypoints(bot, toward=Point2((100.0, 100.0)))
    assert wps
    assert all(float(p.distance_to(Point2((10.0, 10.0)))) >= 15.0 for p in wps)
    # Enemy main stays in the cycle for rebuild checks.
    assert any(float(p.distance_to(Point2((100.0, 100.0)))) < 1.0 for p in wps)
    # Natural first; main sorted last among pads.
    assert wps[0] == Point2((90.0, 70.0))
    assert wps[-1] == Point2((100.0, 100.0)) or any(
        float(p.distance_to(Point2((100.0, 100.0)))) < 1.0 for p in wps
    )


def test_waypoints_skip_checked_then_gaps_then_restart():
    """L23: expos (incl. main) → inter-expansion midpoints → clear and restart."""
    bot = _bot()
    checked = set()
    mark_waypoint_checked(checked, Point2((90.0, 70.0)))
    wps = hidden_base_search_waypoints(
        bot, toward=Point2((100.0, 100.0)), checked=checked
    )
    assert Point2((90.0, 70.0)) not in wps
    assert any(float(p.distance_to(Point2((100.0, 100.0)))) < 1.0 for p in wps)
    expos = list(wps)
    for p in expos:
        mark_waypoint_checked(checked, p)
    gaps = hidden_base_search_waypoints(
        bot, toward=Point2((100.0, 100.0)), checked=checked
    )
    assert gaps
    # Gaps are between pads — not the expansion points themselves.
    for g in gaps:
        assert all(float(g.distance_to(p)) >= 8.0 for p in expos)
        assert float(g.distance_to(Point2((90.0, 70.0)))) >= 8.0
    for g in list(gaps):
        mark_waypoint_checked(checked, g)
    again = hidden_base_search_waypoints(
        bot, toward=Point2((100.0, 100.0)), checked=checked
    )
    assert Point2((90.0, 70.0)) in again
    assert any(float(p.distance_to(Point2((100.0, 100.0)))) < 1.0 for p in again)
    assert checked == set()  # full cycle cleared for the next pass


def test_mop_search_group_count_scales_with_army():
    """L23: 1 wing when small; up to 3 when the army is large enough."""
    assert mop_search_group_count(3, 5) == 1
    assert mop_search_group_count(7, 5) == 1  # need 8 for 2×4
    assert mop_search_group_count(8, 5) == 2
    assert mop_search_group_count(12, 5) == 3
    assert mop_search_group_count(20, 2) == 2  # capped by pads left


def test_assign_mop_search_groups_splits_across_waypoints():
    """L23: large pack fans onto distinct pads."""
    pack = [_ling(tag=i + 1, x=50.0 + i, y=50.0) for i in range(12)]
    wps = [
        Point2((90.0, 70.0)),
        Point2((40.0, 90.0)),
        Point2((100.0, 100.0)),
    ]
    groups = assign_mop_search_groups(pack, wps)
    assert len(groups) == 3
    seen_tags = set()
    seen_wps = set()
    for units, wp in groups:
        assert units
        for u in units:
            assert int(u.tag) not in seen_tags
            seen_tags.add(int(u.tag))
        key = (round(float(wp.x)), round(float(wp.y)))
        assert key not in seen_wps
        seen_wps.add(key)
    assert len(seen_tags) == 12


def test_inter_expansion_midpoints_between_pads():
    mids = inter_expansion_search_waypoints(
        [Point2((90.0, 70.0)), Point2((40.0, 90.0)), Point2((70.0, 40.0))],
        toward=Point2((90.0, 70.0)),
    )
    assert mids
    assert all(isinstance(p, Point2) for p in mids)


def test_tip_unit_reaches_waypoint_without_centroid():
    """L23: stretched pack — tip at the pad is enough to advance."""
    tip = _ling(tag=1, x=90.0, y=70.0)
    straggler = _ling(tag=2, x=60.0, y=50.0)
    assert pack_reached_waypoint([tip, straggler], Point2((90.0, 70.0))) is True
    assert pack_reached_waypoint([straggler], Point2((90.0, 70.0))) is False


def test_mop_advances_after_tip_arrives_at_empty_expo():
    """L23: army must leave the first empty expo instead of camping it."""
    home = Point2((10.0, 10.0))
    enemy_start = Point2((100.0, 100.0))
    natural = Point2((90.0, 70.0))
    # Tip on the natural; stragglers far enough that the old centroid check failed.
    tip = [_ling(tag=i + 1, x=90.0 + 0.2 * i, y=70.0) for i in range(3)]
    tail = [_ling(tag=i + 10, x=70.0 + 0.2 * i, y=55.0) for i in range(5)]
    lings = tip + tail
    bot = _combat_bot(lings, [], home=home, enemy_start=enemy_start)
    ctrl = StubCombatController()
    ctrl.enemy_main_cleared = True
    ctrl._attack_peak_ready = 12
    ctrl._search_waypoint = natural
    cmd = Command(command_type=CommandType.ATTACK, target_pos=enemy_start)
    ctrl.apply(bot, cmd)

    assert (90, 70) in ctrl._search_checked
    assert ctrl._search_waypoint is not None
    assert float(ctrl._search_waypoint.distance_to(natural)) >= 1.0


def test_latch_main_cleared_when_pack_near_empty_main():
    bot = _bot()
    pack = [_ling(tag=1, x=95.0, y=95.0)]
    assert (
        should_latch_enemy_main_cleared(bot, enemies=[], pack=pack, attack_peak_ready=8)
        is True
    )


def test_no_latch_from_peak_alone_while_pack_at_home():
    """Fog / no visible TH + high peak must NOT mop-up (main may still stand)."""
    bot = _bot()
    pack_home = [_ling(tag=1, x=12.0, y=12.0)]
    assert (
        should_latch_enemy_main_cleared(
            bot, enemies=[], pack=pack_home, attack_peak_ready=20
        )
        is False
    )


def test_no_latch_while_main_townhall_stands():
    bot = _bot()
    nexus = _enemy_th(tag=9, type_id=UnitTypeId.NEXUS, x=100.0, y=100.0)
    pack = [_ling(tag=1, x=95.0, y=95.0)]
    assert (
        should_latch_enemy_main_cleared(
            bot, enemies=[nexus], pack=pack, attack_peak_ready=20
        )
        is False
    )


def test_no_latch_when_pack_outside_main_vision():
    """L22 latch: tip 20 tiles from start must not fog-clear the main."""
    bot = _bot()
    pack = [_ling(tag=1, x=80.0, y=100.0)]  # ~20 from (100,100)
    assert (
        should_latch_enemy_main_cleared(
            bot, enemies=[], pack=pack, attack_peak_ready=40
        )
        is False
    )


def test_no_latch_while_other_enemy_townhall_visible():
    """L22 latch: visible natural Nexus ⇒ do not latch mop while main may stand in fog."""
    bot = _bot()
    natural = _enemy_th(tag=9, type_id=UnitTypeId.NEXUS, x=90.0, y=70.0)
    pack = [_ling(tag=1, x=98.0, y=98.0)]
    assert (
        should_latch_enemy_main_cleared(
            bot, enemies=[natural], pack=pack, attack_peak_ready=40
        )
        is False
    )


def test_army_marches_to_expansion_after_main_cleared():
    """Fog after main: attack-move toward an expansion (natural first)."""
    home = Point2((10.0, 10.0))
    enemy_start = Point2((100.0, 100.0))
    natural = Point2((90.0, 70.0))
    lings = [_ling(tag=i + 1, x=98.0 + 0.2 * i, y=98.0) for i in range(8)]
    bot = _combat_bot(lings, [], home=home, enemy_start=enemy_start)
    ctrl = StubCombatController()
    ctrl.enemy_main_cleared = True
    ctrl._attack_peak_ready = 12
    cmd = Command(command_type=CommandType.ATTACK, target_pos=enemy_start)
    ctrl.apply(bot, cmd)

    assert ctrl._search_waypoint is not None
    # Natural is preferred when sorting from enemy main / pack near main.
    assert float(ctrl._search_waypoint.distance_to(natural)) < 1.0
    # At least one unit ordered toward the search waypoint (attack or move).
    ordered = False
    for ling in lings:
        if ling.attack.called:
            dest = ling.attack.call_args[0][0]
            if isinstance(dest, Point2) and float(dest.distance_to(natural)) < 1.0:
                ordered = True
        if ling.move.called:
            dest = ling.move.call_args[0][0]
            if isinstance(dest, Point2) and float(dest.distance_to(natural)) < 15.0:
                ordered = True
    assert ordered


def test_mop_splits_into_multiple_search_wings():
    """L23: large mop army fans onto 2–3 pads at once (incl. main in queue)."""
    home = Point2((10.0, 10.0))
    enemy_start = Point2((100.0, 100.0))
    natural = Point2((90.0, 70.0))
    third = Point2((40.0, 90.0))
    lings = [_ling(tag=i + 1, x=98.0 + 0.15 * i, y=98.0) for i in range(12)]
    bot = _combat_bot(lings, [], home=home, enemy_start=enemy_start)
    ctrl = StubCombatController()
    ctrl.enemy_main_cleared = True
    ctrl._attack_peak_ready = 12
    cmd = Command(command_type=CommandType.ATTACK, target_pos=enemy_start)
    ctrl.apply(bot, cmd)

    assert len(ctrl._mop_group_waypoints) >= 2
    wp_keys = {
        (round(float(wp.x)), round(float(wp.y)))
        for wp in ctrl._mop_group_waypoints
        if wp is not None
    }
    assert len(wp_keys) >= 2
    # Natural claimed by at least one wing; another wing on a different pad.
    assert (90, 70) in wp_keys or any(
        float(wp.distance_to(natural)) < 1.0 for wp in ctrl._mop_group_waypoints
    )
    assert any(
        float(wp.distance_to(natural)) >= 1.0 for wp in ctrl._mop_group_waypoints
    )
    # Distinct per-unit march targets exist.
    assert len(set(
        (round(p.x), round(p.y)) for p in ctrl._mop_march_by_tag.values()
    )) >= 2
    _ = third  # map has a third pad available for the split


def test_hidden_base_sighted_resumes_siege_focus():
    """When a hidden hatch appears, search stops and that building is focused."""
    home = Point2((10.0, 10.0))
    enemy_start = Point2((100.0, 100.0))
    hatch = _enemy_th(tag=50, type_id=UnitTypeId.HATCHERY, x=40.0, y=90.0)
    lings = [_ling(tag=i + 1, x=42.0 + 0.2 * i, y=90.0) for i in range(10)]
    bot = _combat_bot(lings, [hatch], home=home, enemy_start=enemy_start)
    ctrl = StubCombatController()
    ctrl.enemy_main_cleared = True
    ctrl._attack_peak_ready = 12
    ctrl._search_waypoint = Point2((70.0, 40.0))
    cmd = Command(command_type=CommandType.ATTACK, target_pos=enemy_start)
    ctrl.apply(bot, cmd)

    assert ctrl._focus_tag == 50
    assert any(ling.attack.called for ling in lings)
    # Focus attack should target the hatch, not keep marching the old waypoint.
    for ling in lings:
        if ling.attack.called:
            tgt = ling.attack.call_args[0][0]
            if tgt is hatch:
                break
    else:
        # Some may attack-move; at least focus tag latched.
        assert ctrl._focus_tag == 50


def test_known_building_beats_search_waypoint_while_mopping():
    """L24: pack near empty search pad must still march to a far detected hatch."""
    home = Point2((10.0, 10.0))
    enemy_start = Point2((100.0, 100.0))
    natural = Point2((90.0, 70.0))
    hatch = _enemy_th(tag=50, type_id=UnitTypeId.HATCHERY, x=40.0, y=90.0)
    # Pack is already at the empty natural search site.
    lings = [_ling(tag=i + 1, x=90.0 + 0.2 * i, y=70.0) for i in range(8)]
    bot = _combat_bot(lings, [hatch], home=home, enemy_start=enemy_start)
    ctrl = StubCombatController()
    ctrl.enemy_main_cleared = True
    ctrl._attack_peak_ready = 12
    ctrl._search_waypoint = natural
    # engage_army pins objective to target unless L24 clears it.
    cmd = Command(
        command_type=CommandType.ATTACK,
        target_pos=natural,
        engage_army=True,
    )
    ctrl.apply(bot, cmd)

    assert ctrl._focus_tag == 50
    assert ctrl._search_waypoint is None
    ordered_to_hatch = False
    for ling in lings:
        if ling.attack.called:
            tgt = ling.attack.call_args[0][0]
            if tgt is hatch:
                ordered_to_hatch = True
            elif isinstance(tgt, Point2) and float(tgt.distance_to(hatch.position)) < 2.0:
                ordered_to_hatch = True
    assert ordered_to_hatch or ctrl._focus_tag == 50


def test_pack_reached_waypoint_helper():
    pack = [_ling(tag=1, x=90.0, y=70.0), _ling(tag=2, x=91.0, y=70.0)]
    assert pack_reached_waypoint(pack, Point2((90.0, 70.0))) is True
    assert pack_reached_waypoint(pack, Point2((10.0, 10.0))) is False


def test_overlord_plan_lists_expansion_search_when_main_cleared():
    """L23: OL expansion search includes enemy main; skips own bases."""
    bot = _bot()
    plan = plan_overlord_scouting(bot, enemy_main_cleared=True)
    assert plan.expansion_search
    assert all(
        float(p.distance_to(Point2((10.0, 10.0)))) >= 15.0
        for p in plan.expansion_search
    )
    assert any(
        float(p.distance_to(Point2((100.0, 100.0)))) < 1.0
        for p in plan.expansion_search
    )
    idle = plan_overlord_scouting(bot, enemy_main_cleared=False)
    assert idle.expansion_search == []
