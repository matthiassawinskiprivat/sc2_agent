"""Overlord scouting: natural perch, proxy patrol, flanks, Zerg posts, retreat."""

import math
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from sc2.data import Race
from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2

from src.runtime.mining_controller import NoOpMiningController
from src.teacher import scout as scout_mod
from src.teacher.executor import TeacherExecutor
from src.teacher.scout import (
    NATURAL_CHECK_INTERVAL_LOOPS,
    NATURAL_PERCH_MAIN_MIN_DIST,
    NATURAL_PERCH_MIN_DIST,
    NaturalScoutPlan,
    OverlordScoutPlan,
    ScoutBlackboard,
    enemy_natural_location,
    enemy_natural_overlord_scout_point,
    far_expansion_flank_perches,
    nearest_unpathable,
    overlord_evade_ground_aa,
    overlord_under_ground_aa_fire,
    plan_natural_overlord_scout,
    plan_overlord_scouting,
    proxy_patrol_waypoints,
    update_scout_from_bot,
    zerg_choke_highground_posts,
)


def _ol(tag: int, x: float, y: float):
    unit = MagicMock()
    unit.tag = tag
    unit.type_id = UnitTypeId.OVERLORD
    unit.position = Point2((x, y))
    unit.distance_to = lambda p, _pos=Point2((x, y)): float(_pos.distance_to(p))
    unit.move = MagicMock(return_value=f"move_{tag}")
    return unit


def test_enemy_natural_picks_ramp_side_base():
    enemy_main = Point2((100.0, 100.0))
    pocket = Point2((92.0, 108.0))  # closer, wrong side
    natural = Point2((80.0, 100.0))  # past ramp bottom
    third = Point2((40.0, 40.0))
    ramp = SimpleNamespace(
        top_center=Point2((90.0, 100.0)),
        bottom_center=Point2((85.0, 100.0)),
    )
    bot = SimpleNamespace(
        enemy_start_locations=[enemy_main],
        expansion_locations_list=[enemy_main, pocket, natural, third],
        game_info=SimpleNamespace(map_ramps=[ramp]),
    )
    assert enemy_natural_location(bot) == natural


def test_scout_never_uses_enemy_main_ramp_as_perch():
    """Main↔natural ramp anchors must not become the Overlord perch."""
    enemy_main = Point2((100.0, 100.0))
    natural = Point2((80.0, 100.0))
    main_ramp_top = Point2((96.0, 100.0))
    ramp_bottom = Point2((82.0, 100.0))
    cliff = Point2((80.0, 111.0))
    ramp = SimpleNamespace(top_center=main_ramp_top, bottom_center=ramp_bottom)

    def is_pathable(pos):
        return abs(pos.x - cliff.x) > 0.8 or abs(pos.y - cliff.y) > 0.8

    bot = SimpleNamespace(
        enemy_start_locations=[enemy_main],
        expansion_locations_list=[enemy_main, natural],
        game_info=SimpleNamespace(map_ramps=[ramp]),
        get_terrain_height=lambda p: 8.0,
        is_pathable=is_pathable,
    )
    plan = plan_natural_overlord_scout(bot)
    assert plan is not None
    assert plan.perch != main_ramp_top
    assert plan.perch != ramp_bottom
    assert plan.needs_periodic_check is True
    assert float(plan.perch.distance_to(natural)) <= 14.0
    assert float(plan.natural.distance_to(natural)) < 1e-6


def test_natural_scout_prefers_unpathable_with_periodic_check():
    enemy_main = Point2((100.0, 100.0))
    natural = Point2((80.0, 100.0))
    cliff = Point2((80.5, 111.5))  # beside expansion, clear of the mineral line

    def is_pathable(pos):
        return abs(pos.x - cliff.x) > 0.5 or abs(pos.y - cliff.y) > 0.5

    bot = SimpleNamespace(
        enemy_start_locations=[enemy_main],
        expansion_locations_list=[enemy_main, natural],
        game_info=SimpleNamespace(map_ramps=[]),
        get_terrain_height=lambda p: 8.0,
        is_pathable=is_pathable,
    )
    plan = plan_natural_overlord_scout(bot)
    assert plan is not None
    assert plan.needs_periodic_check is True
    assert plan.perch == cliff
    assert float(plan.perch.distance_to(natural)) >= NATURAL_PERCH_MIN_DIST - 1e-6
    assert float(plan.natural.distance_to(natural)) < 1e-6


def test_natural_scout_rejects_cliff_too_close_to_enemy_main():
    """
    Torches Protoss Rush: a nearer cliff on the main-facing side of the natural
    used to win the nearest-ring search and die to Adepts/Stalkers instantly.
    Prefer the farther cliff that clears NATURAL_PERCH_MAIN_MIN_DIST.
    """
    enemy_main = Point2((100.0, 100.0))
    natural = Point2((80.0, 100.0))
    # ~10 from natural, only ~12 from main — unsafe (old winner).
    near_main_cliff = Point2((90.5, 100.5))
    # ~12 from natural, ~32 from main — safe.
    away_cliff = Point2((68.5, 100.5))

    def is_pathable(pos):
        p = Point2((pos.x, pos.y))
        if float(p.distance_to(near_main_cliff)) <= 0.75:
            return False
        if float(p.distance_to(away_cliff)) <= 0.75:
            return False
        return True

    bot = SimpleNamespace(
        enemy_start_locations=[enemy_main],
        expansion_locations_list=[enemy_main, natural],
        game_info=SimpleNamespace(map_ramps=[]),
        get_terrain_height=lambda p: 8.0,
        is_pathable=is_pathable,
        start_location=Point2((20.0, 20.0)),
    )
    plan = plan_natural_overlord_scout(bot)
    assert plan is not None
    assert float(plan.perch.distance_to(enemy_main)) >= NATURAL_PERCH_MAIN_MIN_DIST - 1e-6
    assert float(plan.perch.distance_to(near_main_cliff)) > 2.0
    assert float(plan.perch.distance_to(away_cliff)) < 2.0
    assert scout_mod.is_safe_natural_perch(bot, near_main_cliff, natural) is False
    assert scout_mod.is_safe_natural_perch(bot, away_cliff, natural) is True


def test_natural_scout_soft_fallback_clears_enemy_main():
    """No safe cliff → soft offset must still clear the enemy main."""
    enemy_main = Point2((100.0, 100.0))
    natural = Point2((82.0, 100.0))  # natural itself is < MAIN_MIN from main
    bot = SimpleNamespace(
        enemy_start_locations=[enemy_main],
        expansion_locations_list=[enemy_main, natural],
        game_info=SimpleNamespace(map_ramps=[]),
        get_terrain_height=lambda p: 8.0,
        is_pathable=lambda p: True,  # no unpathable cells at all
        start_location=Point2((20.0, 20.0)),
    )
    plan = plan_natural_overlord_scout(bot)
    assert plan is not None
    assert float(plan.perch.distance_to(natural)) >= NATURAL_PERCH_MIN_DIST - 1e-6
    assert float(plan.perch.distance_to(enemy_main)) >= NATURAL_PERCH_MAIN_MIN_DIST - 1e-6


def test_natural_scout_does_not_perch_on_unpathable_expansion_tile():
    """Mineral-blocker cells at the natural are unpathable — still leave them."""
    enemy_main = Point2((100.0, 100.0))
    natural = Point2((80.0, 100.0))
    # Away from the enemy main so MAIN_MIN clearance holds.
    cliff = Point2((68.0, 110.0))

    def is_pathable(pos):
        # Expansion center + nearby mineral blockers unpathable; cliff aside.
        if float(Point2((pos.x, pos.y)).distance_to(natural)) < 2.0:
            return False
        return abs(pos.x - cliff.x) > 0.8 or abs(pos.y - cliff.y) > 0.8

    bot = SimpleNamespace(
        enemy_start_locations=[enemy_main],
        expansion_locations_list=[enemy_main, natural],
        game_info=SimpleNamespace(map_ramps=[]),
        get_terrain_height=lambda p: 8.0,
        is_pathable=is_pathable,
    )
    plan = plan_natural_overlord_scout(bot)
    assert plan is not None
    assert float(plan.perch.distance_to(natural)) >= NATURAL_PERCH_MIN_DIST - 1e-6
    assert plan.perch != natural
    assert is_pathable(plan.perch) is False


def test_natural_scout_flat_map_uses_unpathable_beside_expansion():
    """No high ground → still park on rocks next to the natural, not open ground."""
    enemy_main = Point2((100.0, 100.0))
    natural = Point2((80.0, 100.0))
    # Thin rock strip beside the expansion (no height change).
    rock = Point2((80.5, 111.5))

    def is_pathable(pos):
        return float(Point2((pos.x, pos.y)).distance_to(rock)) > 0.75

    bot = SimpleNamespace(
        enemy_start_locations=[enemy_main],
        expansion_locations_list=[enemy_main, natural],
        game_info=SimpleNamespace(map_ramps=[]),
        get_terrain_height=lambda p: 8.0,  # flat — no high ground
        is_pathable=is_pathable,
    )
    plan = plan_natural_overlord_scout(bot)
    assert plan is not None
    assert plan.needs_periodic_check is True
    assert bot.is_pathable(plan.perch) is False
    assert float(plan.perch.distance_to(natural)) >= NATURAL_PERCH_MIN_DIST - 1e-6
    assert float(plan.perch.distance_to(natural)) <= 18.0
    assert float(plan.perch.distance_to(rock)) < 2.0


def test_natural_scout_same_vs_zerg_uses_unpathable_or_offset():
    enemy_main = Point2((100.0, 100.0))
    natural = Point2((80.0, 100.0))
    cliff = Point2((74.0, 110.0))

    def is_pathable(pos):
        return abs(pos.x - cliff.x) > 0.8 or abs(pos.y - cliff.y) > 0.8

    bot = SimpleNamespace(
        enemy_start_locations=[enemy_main],
        enemy_race=Race.Zerg,
        enemy_units=[],
        start_location=Point2((10.0, 10.0)),
        expansion_locations_list=[enemy_main, natural],
        game_info=SimpleNamespace(map_ramps=[]),
        get_terrain_height=lambda p: 8.0,
        is_pathable=is_pathable,
    )
    plan = plan_natural_overlord_scout(bot)
    assert plan is not None
    assert plan.needs_periodic_check is True
    assert float(plan.perch.distance_to(natural)) <= 14.0
    assert is_pathable(plan.perch) is False
    assert float(plan.natural.distance_to(natural)) < 1e-6


def test_scout_point_falls_back_to_high_unpathable_cliff():
    enemy_main = Point2((100.0, 100.0))
    natural = Point2((80.0, 100.0))
    cliff = Point2((80.0, 111.0))

    def height(pos):
        if abs(pos.x - cliff.x) < 1.0 and abs(pos.y - cliff.y) < 1.5:
            return 12.0
        return 8.0

    def is_pathable(pos):
        # Only the high cliff is unpathable — forces the HG+unpathable branch
        # after the flat annulus finds nothing closer.
        return float(Point2((pos.x, pos.y)).distance_to(cliff)) > 1.0

    bot = SimpleNamespace(
        enemy_start_locations=[enemy_main],
        expansion_locations_list=[enemy_main, natural],
        game_info=SimpleNamespace(map_ramps=[]),
        get_terrain_height=height,
        is_pathable=is_pathable,
    )
    perch = enemy_natural_overlord_scout_point(bot)
    assert perch is not None
    assert bot.is_pathable(perch) is False
    assert float(perch.distance_to(natural)) >= NATURAL_PERCH_MIN_DIST - 1e-6
    plan = plan_natural_overlord_scout(bot)
    assert plan is not None
    assert plan.needs_periodic_check is True


def test_proxy_patrol_covers_forward_arc_not_behind():
    start = Point2((20.0, 20.0))
    enemy = Point2((100.0, 100.0))
    bot = SimpleNamespace(
        start_location=start,
        enemy_start_locations=[enemy],
        is_pathable=lambda p: True,
    )
    wps = proxy_patrol_waypoints(bot, radius=22.0, count=5)
    assert len(wps) >= 3
    # Every waypoint is closer to the enemy than our main is (forward half).
    main_to_enemy = float(start.distance_to(enemy))
    for wp in wps:
        assert float(wp.distance_to(enemy)) < main_to_enemy
        assert abs(float(wp.distance_to(start)) - 22.0) < 1e-6
        # Not behind: angle from start→wp stays within the forward cone.
        facing = math.atan2(enemy.y - start.y, enemy.x - start.x)
        ang = math.atan2(wp.y - start.y, wp.x - start.x)
        delta = abs((ang - facing + math.pi) % (2 * math.pi) - math.pi)
        assert delta <= math.radians(70.0) + 1e-6


def test_proxy_patrol_skips_unpathable():
    start = Point2((20.0, 20.0))
    enemy = Point2((100.0, 20.0))  # due east

    def is_pathable(pos):
        # Block the center of the forward arc.
        return abs(pos.y - 20.0) > 3.0 or abs(pos.x - 42.0) > 2.0

    bot = SimpleNamespace(
        start_location=start,
        enemy_start_locations=[enemy],
        is_pathable=is_pathable,
    )
    wps = proxy_patrol_waypoints(bot, radius=22.0, count=5)
    assert wps
    for wp in wps:
        assert is_pathable(wp) is True


def test_far_flanks_pick_furthest_expansions_on_unpathable():
    own = Point2((10.0, 10.0))
    enemy = Point2((100.0, 100.0))
    # Explicit enemy natural so far flanks are not skipped as "natural zone".
    natural = Point2((80.0, 100.0))
    near = Point2((30.0, 30.0))
    far_a = Point2((10.0, 90.0))
    far_b = Point2((90.0, 10.0))

    def is_pathable(pos):
        # Unpathable cliff cells sit +10 east of each expansion (beyond the
        # townhall / mineral footprint radius).
        for base in (far_a, far_b, near, natural):
            if abs(pos.x - (base.x + 10.0)) < 0.6 and abs(pos.y - base.y) < 0.6:
                return False
        return True

    bot = SimpleNamespace(
        start_location=own,
        enemy_start_locations=[enemy],
        expansion_locations_list=[own, enemy, natural, near, far_a, far_b],
        game_info=SimpleNamespace(map_ramps=[]),
        is_pathable=is_pathable,
    )
    perches = far_expansion_flank_perches(bot, count=2)
    assert len(perches) == 2
    # Furthest from own main should be far_a / far_b (not near / natural).
    for p in perches:
        assert float(p.distance_to(near)) > 5.0
        assert float(p.distance_to(natural)) > 15.0
        assert is_pathable(p) is False
        assert min(float(p.distance_to(b)) for b in (far_a, far_b)) >= (
            NATURAL_PERCH_MIN_DIST - 1e-6
        )


def test_far_flank_perch_never_sits_on_expansion_center_live_grid():
    """
    Regression: flank Overlords used ``nearest_unpathable`` (Nexus/minerals) or
    even the expansion center itself, so they hovered over the enemy expand.
    """
    own = Point2((10.5, 10.5))
    enemy = Point2((110.5, 110.5))
    natural = Point2((100.5, 70.5))
    far = Point2((20.5, 100.5))
    grid = _PathGrid()
    grid.block(18, 22, 98, 102)  # townhall footprint on the flank expansion
    grid.block(12, 14, 94, 108)  # mineral line
    bot = SimpleNamespace(
        start_location=own,
        enemy_start_locations=[enemy],
        expansion_locations_list=[own, enemy, natural, far],
        game_info=SimpleNamespace(map_ramps=[], pathing_grid=grid),
        mineral_field=[
            SimpleNamespace(position=Point2((13.0, float(y)))) for y in range(95, 108, 2)
        ],
        vespene_geyser=[],
        state=SimpleNamespace(game_loop=0),
    )
    perches = far_expansion_flank_perches(bot, count=1)
    assert len(perches) == 1
    perch = perches[0]
    assert float(perch.distance_to(far)) >= NATURAL_PERCH_MIN_DIST - 1e-6
    assert perch != far


def test_natural_perch_skips_cells_outside_playable_area():
    """Off-map unpathable border must not be chosen as a perch."""
    bot, grid = _live_like_bot()
    # Playable rect ends at y=90: the cliff band (y<=86) stays valid, but make
    # the rect exclude it entirely and the perch must fall back off-expansion.
    bot.game_info.playable_area = SimpleNamespace(x=0, y=88, width=128, height=40)
    plan = plan_natural_overlord_scout(bot)
    assert plan is not None
    assert plan.perch.y >= 88 or not _grid_unpathable(grid, plan.perch)
    assert float(plan.perch.distance_to(_LIVE_NATURAL)) >= NATURAL_PERCH_MIN_DIST - 1e-6


def test_far_flanks_skip_enemy_natural():
    own = Point2((10.0, 10.0))
    enemy = Point2((100.0, 100.0))
    natural = Point2((80.0, 100.0))
    far = Point2((10.0, 90.0))
    bot = SimpleNamespace(
        start_location=own,
        enemy_start_locations=[enemy],
        expansion_locations_list=[own, enemy, natural, far],
        game_info=SimpleNamespace(map_ramps=[]),
        is_pathable=lambda p: False,
    )
    perches = far_expansion_flank_perches(bot, count=2)
    assert len(perches) == 1
    assert float(perches[0].distance_to(natural)) > 15.0


def test_zerg_posts_skip_main_ramp_prefer_mid_choke():
    enemy = Point2((100.0, 100.0))
    own = Point2((10.0, 10.0))
    natural = Point2((80.0, 100.0))
    main_ramp = Point2((96.0, 100.0))  # enemy Hauptramp — must not watch
    mid = Point2((50.0, 50.0))
    near_us = Point2((20.0, 20.0))
    third_path = Point2((55.0, 80.0))
    ramps = [
        SimpleNamespace(top_center=near_us, bottom_center=near_us),
        SimpleNamespace(top_center=main_ramp, bottom_center=main_ramp),
        SimpleNamespace(top_center=mid, bottom_center=mid),
        SimpleNamespace(top_center=third_path, bottom_center=third_path),
    ]
    bot = SimpleNamespace(
        start_location=own,
        enemy_start_locations=[enemy],
        expansion_locations_list=[own, enemy, natural],
        game_info=SimpleNamespace(map_ramps=ramps),
        get_terrain_height=lambda p: 8.0,
        is_pathable=lambda p: True,
    )
    posts = zerg_choke_highground_posts(bot, count=3)
    assert main_ramp not in posts
    assert near_us not in posts
    assert posts
    assert posts[0] in (mid, third_path)


def test_zerg_posts_do_not_include_natural_perch():
    enemy = Point2((100.0, 100.0))
    own = Point2((10.0, 10.0))
    natural = Point2((80.0, 100.0))
    mid = Point2((50.0, 50.0))
    bot = SimpleNamespace(
        start_location=own,
        enemy_start_locations=[enemy],
        expansion_locations_list=[own, enemy, natural],
        game_info=SimpleNamespace(
            map_ramps=[SimpleNamespace(top_center=mid, bottom_center=mid)]
        ),
        get_terrain_height=lambda p: 8.0,
        is_pathable=lambda p: True,
    )
    nat_plan = plan_natural_overlord_scout(bot)
    posts = zerg_choke_highground_posts(bot, count=4)
    if nat_plan is not None:
        assert all(
            float(p.distance_to(nat_plan.perch)) >= 12.0
            or float(p.distance_to(natural)) >= 16.0
            for p in posts
        )


def test_plan_tvp_gets_flanks_not_zerg_posts():
    own = Point2((10.0, 10.0))
    enemy = Point2((100.0, 100.0))
    bot = SimpleNamespace(
        start_location=own,
        enemy_start_locations=[enemy],
        enemy_race=Race.Protoss,
        enemy_units=[],
        expansion_locations_list=[
            own,
            enemy,
            Point2((80.0, 100.0)),  # enemy natural — not a flank target
            Point2((10.0, 90.0)),
            Point2((90.0, 10.0)),
        ],
        game_info=SimpleNamespace(map_ramps=[]),
        get_terrain_height=lambda p: 8.0,
        is_pathable=lambda p: False,  # expansions themselves unpathable OK
    )
    plan = plan_overlord_scouting(bot)
    assert plan.enemy_race == "Protoss"
    assert len(plan.flank_perches) == 2
    assert plan.zerg_posts == []
    assert plan.retreat is False


def test_plan_zerg_gets_choke_posts_not_flanks():
    own = Point2((10.0, 10.0))
    enemy = Point2((100.0, 100.0))
    # Mid choke — far enough from enemy main/natural to be a valid post.
    ramp = SimpleNamespace(
        top_center=Point2((50.0, 55.0)),
        bottom_center=Point2((48.0, 53.0)),
    )
    bot = SimpleNamespace(
        start_location=own,
        enemy_start_locations=[enemy],
        enemy_race=Race.Zerg,
        enemy_units=[],
        expansion_locations_list=[own, enemy, Point2((80.0, 100.0))],
        game_info=SimpleNamespace(map_ramps=[ramp]),
        get_terrain_height=lambda p: 8.0,
        is_pathable=lambda p: True,
    )
    plan = plan_overlord_scouting(bot)
    assert plan.enemy_race == "Zerg"
    assert plan.flank_perches == []
    assert len(plan.zerg_posts) >= 1
    assert all(float(p.distance_to(enemy)) >= 22.0 for p in plan.zerg_posts)


def test_air_threat_flags_retreat():
    bot = SimpleNamespace(
        enemy_race=Race.Terran,
        enemy_units=[SimpleNamespace(type_id=UnitTypeId.VIKINGFIGHTER)],
        enemy_structures=[],
        start_location=Point2((10.0, 10.0)),
        enemy_start_locations=[Point2((100.0, 100.0))],
        expansion_locations_list=[],
        game_info=SimpleNamespace(map_ramps=[]),
    )
    plan = plan_overlord_scouting(bot)
    assert plan.retreat is True
    scout = ScoutBlackboard()
    update_scout_from_bot(scout, bot)
    assert scout.enemy_ol_air_threat is True


@pytest.mark.asyncio
async def test_executor_first_overlord_peeks_natural_not_main_ramp():
    enemy_main = Point2((100.0, 100.0))
    natural = Point2((80.0, 100.0))
    cliff = Point2((76.0, 104.0))
    ramp = SimpleNamespace(
        top_center=Point2((96.0, 100.0)),
        bottom_center=Point2((82.0, 100.0)),
    )

    def is_pathable(pos):
        return abs(pos.x - cliff.x) > 0.8 or abs(pos.y - cliff.y) > 0.8

    ol = _ol(1, 20.0, 20.0)
    later_ol = _ol(99, 21.0, 21.0)

    units = MagicMock()
    units.side_effect = lambda tid: [ol, later_ol] if tid == UnitTypeId.OVERLORD else []

    bot = SimpleNamespace(
        start_location=Point2((20.0, 20.0)),
        enemy_start_locations=[enemy_main],
        enemy_race=Race.Protoss,
        enemy_units=[],
        expansion_locations_list=[enemy_main, natural],
        game_info=SimpleNamespace(map_ramps=[ramp]),
        units=units,
        workers=[],
        townhalls=None,
        do=MagicMock(),
        state=SimpleNamespace(game_loop=5),
        structures=MagicMock(return_value=SimpleNamespace(amount=0)),
        already_pending=MagicMock(return_value=0),
        is_pathable=is_pathable,
        get_terrain_height=lambda p: 8.0,
    )

    ex = TeacherExecutor(mining=NoOpMiningController())
    await ex.apply(bot, macro=None, standing=[])

    assert ex._scout_overlord_tag == 1
    assert ex._ol_natural_tag == 1
    # Periodic check starts immediately → fly to the expansion, not the ramp.
    assert ex._natural_checking is True
    ol.move.assert_called_with(natural)
    bot.do.assert_called()
    later_ol.move.assert_called()
    proxy_dest = later_ol.move.call_args[0][0]
    assert float(proxy_dest.distance_to(Point2((20.0, 20.0)))) > 15.0


@pytest.mark.asyncio
async def test_executor_natural_periodic_peek_then_return():
    enemy_main = Point2((100.0, 100.0))
    natural = Point2((80.0, 100.0))
    cliff = Point2((68.0, 110.0))

    def is_pathable(pos):
        return abs(pos.x - cliff.x) > 0.5 or abs(pos.y - cliff.y) > 0.5

    ol = _ol(1, cliff.x, cliff.y)  # already on perch
    units = MagicMock()
    units.side_effect = lambda tid: [ol] if tid == UnitTypeId.OVERLORD else []

    bot = SimpleNamespace(
        start_location=Point2((20.0, 20.0)),
        enemy_start_locations=[enemy_main],
        enemy_race=Race.Terran,
        enemy_units=[],
        expansion_locations_list=[enemy_main, natural],
        game_info=SimpleNamespace(map_ramps=[]),
        units=units,
        workers=[],
        townhalls=None,
        do=MagicMock(),
        state=SimpleNamespace(game_loop=0),
        structures=MagicMock(return_value=SimpleNamespace(amount=0)),
        already_pending=MagicMock(return_value=0),
        is_pathable=is_pathable,
        get_terrain_height=lambda p: 8.0,
    )

    nat_plan = plan_natural_overlord_scout(bot)
    assert nat_plan is not None and nat_plan.needs_periodic_check
    perch = nat_plan.perch

    ex = TeacherExecutor(mining=NoOpMiningController())
    # Due immediately → start peek toward natural.
    await ex.apply(bot, macro=None, standing=[])
    assert ex._natural_checking is True
    ol.move.assert_called_with(natural)

    # Arrive at natural → schedule next check and head back to perch.
    ol.distance_to = lambda p: float(Point2((natural.x, natural.y)).distance_to(p))
    ol.position = natural
    ol.move.reset_mock()
    bot.state.game_loop = 10
    await ex.apply(bot, macro=None, standing=[])
    assert ex._natural_checking is False
    assert ex._natural_check_next_loop == 10 + NATURAL_CHECK_INTERVAL_LOOPS
    ol.move.assert_called_with(perch)


@pytest.mark.asyncio
async def test_executor_leaves_natural_even_when_stopped_short_of_center():
    """Regression: OL often stops ~4–5 from the expand center — still leave."""
    enemy_main = Point2((100.0, 100.0))
    natural = Point2((80.0, 100.0))
    cliff = Point2((68.0, 110.0))

    def is_pathable(pos):
        return abs(pos.x - cliff.x) > 0.5 or abs(pos.y - cliff.y) > 0.5

    # Hovering near the natural, not exactly on the Point2.
    ol = _ol(1, 76.0, 100.0)
    units = MagicMock()
    units.side_effect = lambda tid: [ol] if tid == UnitTypeId.OVERLORD else []

    bot = SimpleNamespace(
        start_location=Point2((20.0, 20.0)),
        enemy_start_locations=[enemy_main],
        enemy_race=Race.Protoss,
        enemy_units=[],
        expansion_locations_list=[enemy_main, natural],
        game_info=SimpleNamespace(map_ramps=[]),
        units=units,
        workers=[],
        townhalls=None,
        do=MagicMock(),
        state=SimpleNamespace(game_loop=0),
        structures=MagicMock(return_value=SimpleNamespace(amount=0)),
        already_pending=MagicMock(return_value=0),
        is_pathable=is_pathable,
        get_terrain_height=lambda p: 8.0,
    )
    nat_plan = plan_natural_overlord_scout(bot)
    assert nat_plan is not None
    perch = nat_plan.perch
    assert float(perch.distance_to(natural)) >= NATURAL_PERCH_MIN_DIST - 1e-6
    assert is_pathable(perch) is False

    ex = TeacherExecutor(mining=NoOpMiningController())
    ex._natural_checking = True
    ex._natural_peek_start_loop = 0
    bot.state.game_loop = 5
    await ex.apply(bot, macro=None, standing=[])
    assert ex._natural_checking is False
    ol.move.assert_called_with(perch)


@pytest.mark.asyncio
async def test_executor_yanks_ol_off_natural_between_peeks():
    """If the OL is still above the expand after a peek, keep ordering perch."""
    enemy_main = Point2((100.0, 100.0))
    natural = Point2((80.0, 100.0))
    cliff = Point2((68.0, 110.0))

    def is_pathable(pos):
        return abs(pos.x - cliff.x) > 0.5 or abs(pos.y - cliff.y) > 0.5

    ol = _ol(1, natural.x, natural.y)
    units = MagicMock()
    units.side_effect = lambda tid: [ol] if tid == UnitTypeId.OVERLORD else []

    bot = SimpleNamespace(
        start_location=Point2((20.0, 20.0)),
        enemy_start_locations=[enemy_main],
        enemy_race=Race.Zerg,
        enemy_units=[],
        expansion_locations_list=[enemy_main, natural],
        game_info=SimpleNamespace(map_ramps=[]),
        units=units,
        workers=[],
        townhalls=None,
        do=MagicMock(),
        state=SimpleNamespace(game_loop=500),
        structures=MagicMock(return_value=SimpleNamespace(amount=0)),
        already_pending=MagicMock(return_value=0),
        is_pathable=is_pathable,
        get_terrain_height=lambda p: 8.0,
    )
    perch = plan_natural_overlord_scout(bot).perch
    ex = TeacherExecutor(mining=NoOpMiningController())
    ex._natural_checking = False
    ex._natural_check_next_loop = 10_000  # not due for another peek
    await ex.apply(bot, macro=None, standing=[])
    ol.move.assert_called_with(perch)


def test_natural_perch_never_equals_expansion_center_when_rocks_exist():
    enemy_main = Point2((100.0, 100.0))
    natural = Point2((80.0, 100.0))
    # Must clear NATURAL_PERCH_MAIN_MIN_DIST from the enemy main.
    rock = Point2((68.0, 107.0))

    def is_pathable(pos):
        return float(Point2((pos.x, pos.y)).distance_to(rock)) > 0.75

    bot = SimpleNamespace(
        enemy_start_locations=[enemy_main],
        expansion_locations_list=[enemy_main, natural],
        game_info=SimpleNamespace(map_ramps=[]),
        get_terrain_height=lambda p: 8.0,
        is_pathable=is_pathable,
        start_location=Point2((10.0, 10.0)),
    )
    plan = plan_natural_overlord_scout(bot)
    assert plan is not None
    assert plan.perch != natural
    assert is_pathable(plan.perch) is False
    assert float(plan.perch.distance_to(natural)) >= NATURAL_PERCH_MIN_DIST - 1e-6


@pytest.mark.asyncio
async def test_executor_flanks_and_retreat_on_phoenix():
    own = Point2((10.0, 10.0))
    enemy = Point2((100.0, 100.0))
    far_a = Point2((10.0, 90.0))
    far_b = Point2((90.0, 10.0))

    ols = [_ol(1, 12.0, 12.0), _ol(2, 13.0, 13.0), _ol(3, 14.0, 14.0), _ol(4, 15.0, 15.0)]
    units = MagicMock()
    units.side_effect = lambda tid: list(ols) if tid == UnitTypeId.OVERLORD else []

    def is_pathable(pos):
        for base in (far_a, far_b):
            if abs(pos.x - (base.x + 4.0)) < 0.6 and abs(pos.y - base.y) < 0.6:
                return False
        return True

    bot = SimpleNamespace(
        start_location=own,
        enemy_start_locations=[enemy],
        enemy_race=Race.Protoss,
        enemy_units=[],
        expansion_locations_list=[own, enemy, far_a, far_b, Point2((80.0, 100.0))],
        game_info=SimpleNamespace(
            map_ramps=[
                SimpleNamespace(
                    top_center=Point2((88.0, 100.0)),
                    bottom_center=Point2((82.0, 100.0)),
                )
            ]
        ),
        units=units,
        workers=[],
        townhalls=None,
        do=MagicMock(),
        state=SimpleNamespace(game_loop=100),
        structures=MagicMock(return_value=SimpleNamespace(amount=0)),
        already_pending=MagicMock(return_value=0),
        is_pathable=is_pathable,
        get_terrain_height=lambda p: 10.0 if p.x > 85 else 8.0,
    )

    ex = TeacherExecutor(mining=NoOpMiningController())
    await ex.apply(bot, macro=None, standing=[])
    assert ex._ol_natural_tag == 1
    assert ex._ol_proxy_tag == 2
    assert ex._ol_flank_tags[0] == 3
    assert ex._ol_flank_tags[1] == 4
    # Flank OLs should leave the main.
    assert ols[2].move.called
    assert ols[3].move.called

    # Phoenix appears → everyone retreats home.
    for ol in ols:
        ol.move.reset_mock()
    bot.enemy_units = [SimpleNamespace(type_id=UnitTypeId.PHOENIX, is_flying=True)]
    await ex.apply(bot, macro=None, standing=[])
    for ol in ols:
        ol.move.assert_called_with(own)


def test_stalker_in_range_triggers_ground_aa_evade():
    ol_pos = Point2((50.0, 50.0))
    stalker_pos = Point2((54.0, 50.0))  # dist 4 < 6+2.5
    cliff = Point2((50.0, 62.0))  # north, out of stalker range

    def is_pathable(pos):
        return abs(pos.x - cliff.x) > 0.8 or abs(pos.y - cliff.y) > 0.8

    ol = SimpleNamespace(position=ol_pos, tag=1)
    stalker = SimpleNamespace(
        type_id=UnitTypeId.STALKER,
        position=stalker_pos,
        air_range=6.0,
        is_flying=False,
        is_structure=False,
    )
    bot = SimpleNamespace(
        enemy_units=[stalker],
        enemy_structures=[],
        start_location=Point2((10.0, 10.0)),
        is_pathable=is_pathable,
        get_terrain_height=lambda p: 8.0,
        game_info=SimpleNamespace(map_ramps=[]),
    )
    assert overlord_under_ground_aa_fire(bot, ol) is True
    dest = overlord_evade_ground_aa(bot, ol)
    assert dest is not None
    assert float(dest.distance_to(stalker_pos)) >= 6.0 + 2.5 - 1e-6
    assert is_pathable(dest) is False


def test_safe_overlord_does_not_evade():
    ol = SimpleNamespace(position=Point2((50.0, 50.0)), tag=1)
    far_stalker = SimpleNamespace(
        type_id=UnitTypeId.STALKER,
        position=Point2((80.0, 50.0)),
        air_range=6.0,
        is_flying=False,
        is_structure=False,
    )
    bot = SimpleNamespace(
        enemy_units=[far_stalker],
        enemy_structures=[],
        is_pathable=lambda p: True,
        get_terrain_height=lambda p: 8.0,
        game_info=SimpleNamespace(map_ramps=[]),
    )
    assert overlord_under_ground_aa_fire(bot, ol) is False
    assert overlord_evade_ground_aa(bot, ol) is None


@pytest.mark.asyncio
async def test_executor_evades_ground_aa_instead_of_scout_post():
    """Stalker on the natural OL → flee to cliff, do not keep marching to perch."""
    enemy_main = Point2((100.0, 100.0))
    natural = Point2((80.0, 100.0))
    ramp_top = Point2((88.0, 100.0))
    cliff = Point2((50.0, 62.0))
    ol_pos = Point2((50.0, 50.0))

    def is_pathable(pos):
        return abs(pos.x - cliff.x) > 0.8 or abs(pos.y - cliff.y) > 0.8

    ol = _ol(1, ol_pos.x, ol_pos.y)
    units = MagicMock()
    units.side_effect = lambda tid: [ol] if tid == UnitTypeId.OVERLORD else []
    stalker = SimpleNamespace(
        type_id=UnitTypeId.STALKER,
        position=Point2((54.0, 50.0)),
        air_range=6.0,
        is_flying=False,
        is_structure=False,
    )
    bot = SimpleNamespace(
        start_location=Point2((20.0, 20.0)),
        enemy_start_locations=[enemy_main],
        enemy_race=Race.Protoss,
        enemy_units=[stalker],
        expansion_locations_list=[enemy_main, natural],
        game_info=SimpleNamespace(
            map_ramps=[
                SimpleNamespace(
                    top_center=ramp_top, bottom_center=Point2((82.0, 100.0))
                )
            ]
        ),
        units=units,
        workers=[],
        townhalls=None,
        do=MagicMock(),
        state=SimpleNamespace(game_loop=5),
        structures=MagicMock(return_value=SimpleNamespace(amount=0)),
        already_pending=MagicMock(return_value=0),
        is_pathable=is_pathable,
        get_terrain_height=lambda p: 8.0,
    )

    ex = TeacherExecutor(mining=NoOpMiningController())
    await ex.apply(bot, macro=None, standing=[])
    ol.move.assert_called()
    dest = ol.move.call_args[0][0]
    assert dest != ramp_top
    assert float(Point2((dest.x, dest.y)).distance_to(stalker.position)) >= 8.5 - 0.1
    assert is_pathable(dest) is False


# --- Live-like pathing grid (burnysc2 has no ``bot.is_pathable``) -----------


class _PathGrid:
    """PixelMap-style grid: ``grid[(x, y)] -> data[y, x]``; 1 = pathable."""

    def __init__(self, w: int = 128, h: int = 128):
        self.data = np.ones((h, w), dtype=np.uint8)

    def __getitem__(self, pos):
        x, y = pos
        assert 0 <= x < self.data.shape[1] and 0 <= y < self.data.shape[0]
        return int(self.data[y, x])

    def block(self, x0: int, x1: int, y0: int, y1: int) -> None:
        """Mark inclusive cell ranges unpathable."""
        self.data[y0 : y1 + 1, x0 : x1 + 1] = 0


_LIVE_NATURAL = Point2((80.5, 100.5))
_LIVE_ENEMY_MAIN = Point2((110.5, 100.5))
_LIVE_RAMP = SimpleNamespace(
    bottom_center=Point2((90.5, 100.5)), top_center=Point2((96.5, 100.5))
)
_LIVE_MINERALS = [Point2((73.0, float(y))) for y in range(95, 108, 2)]
_LIVE_GEYSER = Point2((77.5, 91.5))
# Real cliff south of the natural; nearest cell is ~14 from the townhall.
_LIVE_CLIFF_TOP_Y = 86


def _live_like_bot(*, with_cliff: bool = True, **extra):
    """
    Expansion as the live pathing grid sees it: Nexus footprint, mineral line,
    geyser and ramp walls are all unpathable — none of them is a safe perch.
    """
    grid = _PathGrid()
    grid.block(78, 82, 98, 102)  # Nexus 5×5 on the natural
    grid.block(72, 74, 94, 108)  # mineral line (reaches ~10.6 from center)
    grid.block(76, 78, 90, 92)  # geyser 3×3 (~8–11 from center)
    grid.block(88, 96, 97, 97)  # main↔natural ramp side walls
    grid.block(88, 96, 103, 103)
    if with_cliff:
        grid.block(60, 100, 84, _LIVE_CLIFF_TOP_Y)
    nexus = SimpleNamespace(
        type_id=UnitTypeId.NEXUS,
        position=_LIVE_NATURAL,
        footprint_radius=2.5,
        is_flying=False,
        is_structure=True,
    )
    fields = dict(
        start_location=Point2((20.5, 20.5)),
        enemy_start_locations=[_LIVE_ENEMY_MAIN],
        expansion_locations_list=[_LIVE_ENEMY_MAIN, _LIVE_NATURAL],
        game_info=SimpleNamespace(map_ramps=[_LIVE_RAMP], pathing_grid=grid),
        mineral_field=[SimpleNamespace(position=p) for p in _LIVE_MINERALS],
        vespene_geyser=[SimpleNamespace(position=_LIVE_GEYSER)],
        enemy_structures=[nexus],
        enemy_units=[],
        get_terrain_height=lambda p: 8.0,
        state=SimpleNamespace(game_loop=0),
    )
    fields.update(extra)
    return SimpleNamespace(**fields), grid


def _grid_unpathable(grid: _PathGrid, p) -> bool:
    return grid[(int(math.floor(p.x)), int(math.floor(p.y)))] == 0


def test_live_grid_naive_nearest_unpathable_is_on_the_expansion():
    """Documents the trap: the closest unpathable cell is the Nexus itself."""
    bot, _ = _live_like_bot()
    naive = nearest_unpathable(bot, _LIVE_NATURAL, min_dist=2.5, max_dist=18.0)
    assert naive is not None
    assert float(naive.distance_to(_LIVE_NATURAL)) < 4.0


def test_live_grid_perch_clears_townhall_minerals_geyser_and_ramp():
    bot, grid = _live_like_bot()
    plan = plan_natural_overlord_scout(bot)
    assert plan is not None
    perch = plan.perch
    assert _grid_unpathable(grid, perch)
    assert float(perch.distance_to(_LIVE_NATURAL)) >= NATURAL_PERCH_MIN_DIST - 1e-6
    for m in _LIVE_MINERALS:
        assert float(perch.distance_to(m)) > 3.0
    assert float(perch.distance_to(_LIVE_GEYSER)) > 3.5
    for rp in (_LIVE_RAMP.bottom_center, _LIVE_RAMP.top_center):
        assert float(perch.distance_to(rp)) >= 6.0 - 1e-6
    # Lands on the real cliff band, not on any expansion blocker.
    assert perch.y <= _LIVE_CLIFF_TOP_Y + 1.0


def test_live_grid_without_cliff_falls_back_off_the_expansion():
    """Only blockers on the expand are unpathable → soft offset, never on it."""
    bot, _ = _live_like_bot(with_cliff=False)
    plan = plan_natural_overlord_scout(bot)
    assert plan is not None
    d = float(plan.perch.distance_to(_LIVE_NATURAL))
    assert d >= NATURAL_PERCH_MIN_DIST - 1e-6
    # Toward our own base, away from the enemy main.
    assert float(plan.perch.distance_to(bot.start_location)) < float(
        _LIVE_NATURAL.distance_to(bot.start_location)
    )


def test_pathing_grid_lookup_floors_cell_centers():
    """round(81.5) == 82 sampled the neighbouring cell; cells must use floor."""
    grid = _PathGrid()
    grid.block(81, 81, 100, 100)
    bot = SimpleNamespace(game_info=SimpleNamespace(pathing_grid=grid))
    assert scout_mod._is_pathable(bot, Point2((81.5, 100.5))) is False
    assert scout_mod._is_pathable(bot, Point2((82.5, 100.5))) is True
    assert scout_mod._is_pathable(bot, Point2((80.5, 100.5))) is True


def test_natural_perch_is_cached_between_frames():
    bot, grid = _live_like_bot()
    first = plan_natural_overlord_scout(bot).perch

    calls = {"n": 0}
    real_getitem = grid.__getitem__

    class _Counting:
        def __getitem__(self, pos):
            calls["n"] += 1
            return real_getitem(pos)

    bot.game_info.pathing_grid = _Counting()
    bot.state.game_loop = 2000
    second = plan_natural_overlord_scout(bot).perch
    assert second == first
    assert calls["n"] < 10  # validated, not re-scanned


def test_is_safe_natural_perch_rejects_expansion_cells():
    bot, _ = _live_like_bot()
    assert not scout_mod.is_safe_natural_perch(bot, _LIVE_NATURAL, _LIVE_NATURAL)
    # Nexus edge, mineral line, geyser, ramp wall — all unpathable, all unsafe.
    for cell in (
        Point2((82.5, 100.5)),
        Point2((72.5, 107.5)),
        Point2((76.5, 90.5)),
        Point2((88.5, 103.5)),
    ):
        assert not scout_mod.is_safe_natural_perch(bot, cell, _LIVE_NATURAL), cell
    assert scout_mod.is_safe_natural_perch(
        bot, Point2((80.5, 86.5)), _LIVE_NATURAL
    )


class _SimOL:
    """Overlord that flies toward its last move order at a fixed speed."""

    def __init__(self, tag: int, pos: Point2):
        self.tag = tag
        self.type_id = UnitTypeId.OVERLORD
        self.position = pos
        self.target = None
        self.is_flying = True

    def distance_to(self, p) -> float:
        return float(self.position.distance_to(p))

    def move(self, target):
        self.target = Point2((float(target.x), float(target.y)))
        return f"move_{self.tag}"

    def advance(self, step: float) -> None:
        if self.target is None:
            return
        d = float(self.position.distance_to(self.target))
        self.position = (
            self.target if d <= step else self.position.towards(self.target, step)
        )


def _executor_bot(base, ol):
    units = MagicMock()
    units.side_effect = lambda tid: [ol] if tid == UnitTypeId.OVERLORD else []
    base.enemy_race = Race.Protoss
    base.units = units
    base.workers = []
    base.townhalls = None
    base.do = MagicMock()
    base.structures = MagicMock(return_value=SimpleNamespace(amount=0))
    base.already_pending = MagicMock(return_value=0)
    return base


@pytest.mark.asyncio
async def test_executor_cycle_peeks_then_returns_to_cliff_perch():
    """
    Full loop: perch on the cliff, peek the natural every interval, come back.
    The OL must never camp over the expansion between peeks.
    """
    base, grid = _live_like_bot()
    perch = plan_natural_overlord_scout(base).perch
    assert _grid_unpathable(grid, perch)
    ol = _SimOL(1, perch)
    bot = _executor_bot(base, ol)
    ex = TeacherExecutor(mining=NoOpMiningController())

    loops_per_frame = 8
    step = 0.9 * loops_per_frame / 16.0  # Overlord base speed
    frames = (4 * NATURAL_CHECK_INTERVAL_LOOPS) // loops_per_frame
    peeks = arrivals = returns = 0
    was_checking = False
    reached_nat_this_peek = False
    on_expand_run = max_on_expand_run = 0
    at_perch_frames = 0
    for f in range(frames):
        bot.state.game_loop = f * loops_per_frame
        await ex.apply(bot, macro=None, standing=[])
        ol.advance(step)
        d_nat = ol.distance_to(_LIVE_NATURAL)
        if ex._natural_checking and not was_checking:
            peeks += 1
            reached_nat_this_peek = False
        if ex._natural_checking and d_nat <= TeacherExecutor._NATURAL_PEEK_ARRIVE_DIST:
            reached_nat_this_peek = True
        if was_checking and not ex._natural_checking and reached_nat_this_peek:
            arrivals += 1
        was_checking = ex._natural_checking
        if not ex._natural_checking:
            # Between peeks every order must be the cliff perch.
            assert ol.target is not None
            assert float(ol.target.distance_to(perch)) < 1e-6
            if ol.distance_to(perch) <= 1.5:
                at_perch_frames += 1
                if peeks and returns < peeks:
                    returns = peeks
        if d_nat < NATURAL_PERCH_MIN_DIST:
            on_expand_run += 1
            max_on_expand_run = max(max_on_expand_run, on_expand_run)
        else:
            on_expand_run = 0

    assert peeks >= 3
    assert arrivals >= 3
    assert returns == peeks or returns == peeks - 1  # last peek may be in flight
    assert at_perch_frames / frames > 0.6
    # A peek plus the flight back stays well under one check interval.
    assert max_on_expand_run * loops_per_frame < NATURAL_CHECK_INTERVAL_LOOPS // 2


@pytest.mark.asyncio
async def test_executor_never_parks_on_expansion_when_plan_perch_is_natural(
    monkeypatch,
):
    """Defence in depth: a degenerate plan (perch == natural) is overridden."""
    base, _ = _live_like_bot()
    ol = _SimOL(1, _LIVE_NATURAL)
    bot = _executor_bot(base, ol)
    bad_plan = OverlordScoutPlan(
        home_retreat=bot.start_location,
        natural=NaturalScoutPlan(
            perch=_LIVE_NATURAL, natural=_LIVE_NATURAL, needs_periodic_check=True
        ),
        proxy_patrol_waypoints=[],
        flank_perches=[],
        zerg_posts=[],
        enemy_race="Protoss",
        retreat=False,
    )
    monkeypatch.setattr(
        "src.teacher.executor.plan_overlord_scouting",
        lambda _bot, **_kw: bad_plan,
    )
    ex = TeacherExecutor(mining=NoOpMiningController())
    ex._natural_check_next_loop = 10_000
    bot.state.game_loop = 500
    await ex.apply(bot, macro=None, standing=[])
    assert ol.target is not None
    assert float(ol.target.distance_to(_LIVE_NATURAL)) >= NATURAL_PERCH_MIN_DIST - 1e-6

    # End of a peek must also leave for the off-expansion point.
    ex._natural_checking = True
    ex._natural_peek_start_loop = 400
    bot.state.game_loop = 510
    ol.target = None
    await ex.apply(bot, macro=None, standing=[])
    assert ex._natural_checking is False
    assert float(ol.target.distance_to(_LIVE_NATURAL)) >= NATURAL_PERCH_MIN_DIST - 1e-6


@pytest.mark.asyncio
async def test_ground_aa_during_peek_cancels_peek_and_avoids_nexus_footprint():
    """Stalker at the natural → dodge, end the peek, do not hide on the Nexus."""
    stalker = SimpleNamespace(
        type_id=UnitTypeId.STALKER,
        position=Point2((84.5, 100.5)),
        air_range=6.0,
        is_flying=False,
        is_structure=False,
    )
    base, grid = _live_like_bot(enemy_units=[stalker])
    ol = _SimOL(1, Point2((80.5, 103.5)))
    bot = _executor_bot(base, ol)
    bot.enemy_units = [stalker]
    ex = TeacherExecutor(mining=NoOpMiningController())
    ex._natural_checking = True
    ex._natural_peek_start_loop = 90
    bot.state.game_loop = 100
    await ex.apply(bot, macro=None, standing=[])

    assert ex._natural_checking is False
    assert ex._natural_check_next_loop == 100 + NATURAL_CHECK_INTERVAL_LOOPS
    dest = ol.target
    assert dest is not None
    assert float(dest.distance_to(stalker.position)) >= 6.0 + 2.5 - 1e-6
    # Not the Nexus footprint (unpathable in the grid, but on the expand).
    assert float(dest.distance_to(_LIVE_NATURAL)) > 2.5 + 0.75
