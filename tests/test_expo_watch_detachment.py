"""Expo watch: 2-ling tip scouts/shadows; rest defend; defense-only eco."""

from types import SimpleNamespace
from unittest.mock import MagicMock

from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2

from src.agent.commands import Command, CommandType
from src.runtime.stub_combat_controller import (
    StubCombatController,
    enemy_attack_commit,
    isolated_enemy_workers,
    select_expo_watch_tip,
)
from src.teacher.army_planner import (
    ArmyMode,
    ArmySituation,
    CONTAIN_WATCH_DETACHMENT,
    HARASS_EXPO_DETACHMENT,
    VisibleExpo,
    command_for_army_intent,
    plan_army,
)
from src.teacher.economy_planner import MacroPreference, plan_economy
from src.teacher.milestones import ROACH_TRANSITION_PIPELINE
from src.teacher.world_state import WorldState


def _unit(*, tag: int, type_id, x: float, y: float, worker: bool = False):
    u = MagicMock()
    u.tag = tag
    u.type_id = type_id
    u.is_structure = False
    u.is_worker = worker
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
    u.attack = MagicMock(return_value="atk")
    u.move = MagicMock(return_value="move")
    u.distance_to = lambda other, _p=Point2((x, y)): _p.distance_to(
        other if isinstance(other, Point2) else other.position
    )
    return u


def _bot(
    units,
    enemies,
    *,
    home=Point2((10.0, 10.0)),
    natural=None,
    enemy_start=Point2((100.0, 100.0)),
    ramp_top=Point2((18.0, 14.0)),
):
    th = SimpleNamespace(position=home, tag=100)
    halls = [th]
    if isinstance(natural, Point2):
        halls.append(SimpleNamespace(position=natural, tag=101))
    townhalls = MagicMock()
    townhalls.exists = True
    townhalls.first = th
    townhalls.__iter__ = lambda self, _h=halls: iter(_h)
    ramp = SimpleNamespace(
        top_center=ramp_top,
        bottom_center=Point2((ramp_top.x + 4.0, ramp_top.y + 4.0)),
        barracks_in_middle=None,
    )
    return SimpleNamespace(
        do=MagicMock(),
        start_location=home,
        enemy_start_locations=[enemy_start],
        townhalls=townhalls,
        units=units,
        enemy_units=enemies,
        enemy_structures=[],
        has_creep=lambda p: True,
        game_info=SimpleNamespace(map_ramps=[ramp]),
        unit_tags_received_action=set(),
    )


def test_select_tip_prefers_two_lings():
    army = [
        _unit(tag=1, type_id=UnitTypeId.ROACH, x=10, y=10),
        _unit(tag=2, type_id=UnitTypeId.ZERGLING, x=11, y=10),
        _unit(tag=3, type_id=UnitTypeId.ZERGLING, x=12, y=10),
        _unit(tag=4, type_id=UnitTypeId.ZERGLING, x=13, y=10),
        _unit(tag=5, type_id=UnitTypeId.ROACH, x=14, y=10),
    ]
    tip = select_expo_watch_tip(army, n=2)
    assert len(tip) == 2
    assert all(u.type_id == UnitTypeId.ZERGLING for u in tip)


def test_runby_keeps_roaches_at_natural_front():
    """
    L18: during ling run-by, Roaches stay home at natural front; only Lings tip.

    Otherwise the rebound army joins the counter-attack and the natural is empty.
    """
    from src.runtime.stub_combat_controller import own_natural_front_park_point

    expo = Point2((80.0, 50.0))
    park = Point2((55.0, 95.0))
    ramp_top = Point2((18.0, 14.0))
    natural = Point2((40.0, 30.0))
    tip_lings = [
        _unit(tag=1, type_id=UnitTypeId.ZERGLING, x=78.0, y=50.0),
        _unit(tag=2, type_id=UnitTypeId.ZERGLING, x=79.0, y=50.0),
    ]
    rest_lings = [
        _unit(tag=i, type_id=UnitTypeId.ZERGLING, x=52.0 + (i % 3), y=93.0)
        for i in range(3, 9)
    ]
    roaches = [
        _unit(tag=20 + i, type_id=UnitTypeId.ROACH, x=12.0 + i, y=12.0)
        for i in range(4)
    ]
    # Army still home — no move-out; rest parks, roaches must not leave home.
    adepts = [
        _unit(tag=50 + i, type_id=UnitTypeId.ADEPT, x=98.0, y=98.0)
        for i in range(2)
    ]
    bot = _bot(
        tip_lings + rest_lings + roaches,
        adepts,
        ramp_top=ramp_top,
        natural=natural,
    )
    expected = own_natural_front_park_point(bot)
    assert expected is not None
    ctrl = StubCombatController()
    ctrl._expo_watch_tip_tags = {1, 2}
    ctrl.apply(
        bot,
        Command(
            command_type=CommandType.DEFEND,
            target_pos=expo,
            engage_army=False,
            detachment_size=2,
            hold_pos=park,
            rest_forward=True,
        ),
    )
    for u in tip_lings + rest_lings:
        # Lings may move to natural / park — never ordered home as a pack.
        if u.move.called:
            dest = Point2((u.move.call_args[0][0].x, u.move.call_args[0][0].y))
            assert float(dest.distance_to(expected)) > 5.0
    for u in roaches:
        u.attack.assert_not_called()
        assert u.move.called
        dest = Point2((u.move.call_args[0][0].x, u.move.call_args[0][0].y))
        assert float(dest.distance_to(expected)) < 1.0 or dest == expected


def test_runby_home_guard_roaches_attack_when_base_raided():
    """L18 park must not soft-lock Roaches on move while Adepts raid home."""
    from src.runtime.stub_combat_controller import own_natural_front_park_point

    expo = Point2((80.0, 50.0))
    park = Point2((55.0, 95.0))
    ramp_top = Point2((18.0, 14.0))
    natural = Point2((40.0, 30.0))
    tip_lings = [
        _unit(tag=1, type_id=UnitTypeId.ZERGLING, x=78.0, y=50.0),
        _unit(tag=2, type_id=UnitTypeId.ZERGLING, x=79.0, y=50.0),
    ]
    rest_lings = [
        _unit(tag=i, type_id=UnitTypeId.ZERGLING, x=52.0 + (i % 3), y=93.0)
        for i in range(3, 9)
    ]
    # Place roaches/raiders near natural front (outside hatch bubble).
    bot_probe = _bot([], [], ramp_top=ramp_top, natural=natural)
    front = own_natural_front_park_point(bot_probe)
    assert front is not None
    roaches = [
        _unit(
            tag=20 + i,
            type_id=UnitTypeId.ROACH,
            x=front.x + 0.3 * i,
            y=front.y,
        )
        for i in range(4)
    ]
    for r in roaches:
        r.ground_range = 4.0
        r.ground_dps = 11.2
        r.weapon_cooldown = 0.0
    raiders = [
        _unit(
            tag=50 + i,
            type_id=UnitTypeId.ADEPT,
            x=front.x + 2.0 + 0.4 * i,
            y=front.y + 1.0,
        )
        for i in range(4)
    ]
    for a in raiders:
        a.ground_dps = 10.0
        a.ground_range = 4.0
        a.health = 70.0
        a.health_max = 70.0
        a.shield = 70.0
    bot = _bot(
        tip_lings + rest_lings + roaches,
        raiders,
        ramp_top=ramp_top,
        natural=natural,
    )
    ctrl = StubCombatController()
    ctrl._expo_watch_tip_tags = {1, 2}
    ctrl.apply(
        bot,
        Command(
            command_type=CommandType.DEFEND,
            target_pos=expo,
            engage_army=False,
            detachment_size=2,
            hold_pos=park,
            rest_forward=True,
        ),
    )
    assert any(r.attack.called for r in roaches)
    # Must not be move-only soft-lock to the ramp.
    assert not all(r.move.called and not r.attack.called for r in roaches)


def test_force_forward_keeps_roaches_at_natural_front():
    """L18: leftover-ling force_forward dive must not drag Roaches forward."""
    from src.runtime.stub_combat_controller import own_natural_front_park_point

    main = Point2((100.0, 100.0))
    ramp_top = Point2((18.0, 14.0))
    natural = Point2((40.0, 30.0))
    lings = [
        _unit(tag=i, type_id=UnitTypeId.ZERGLING, x=40.0 + i, y=40.0)
        for i in range(1, 7)
    ]
    roaches = [
        _unit(tag=20 + i, type_id=UnitTypeId.ROACH, x=12.0 + i, y=12.0)
        for i in range(3)
    ]
    bot = _bot(lings + roaches, [], ramp_top=ramp_top, natural=natural)
    expected = own_natural_front_park_point(bot)
    assert expected is not None
    ctrl = StubCombatController()
    ctrl.apply(
        bot,
        Command(
            command_type=CommandType.ATTACK,
            target_pos=main,
            engage_army=False,
            force_forward=True,
        ),
    )
    for u in roaches:
        u.attack.assert_not_called()
        assert u.move.called
        dest = Point2((u.move.call_args[0][0].x, u.move.call_args[0][0].y))
        assert float(dest.distance_to(expected)) < 1.0 or dest == expected
    # At least some lings received a forward order (move or attack).
    assert any(u.move.called or u.attack.called for u in lings)


def test_force_forward_home_guard_roaches_attack_when_raided():
    """L18 force_forward guard fights a home raid instead of move-only park."""
    from src.runtime.stub_combat_controller import own_natural_front_park_point

    main = Point2((100.0, 100.0))
    ramp_top = Point2((18.0, 14.0))
    natural = Point2((40.0, 30.0))
    lings = [
        _unit(tag=i, type_id=UnitTypeId.ZERGLING, x=40.0 + i, y=40.0)
        for i in range(1, 7)
    ]
    bot_probe = _bot([], [], ramp_top=ramp_top, natural=natural)
    front = own_natural_front_park_point(bot_probe)
    assert front is not None
    roaches = [
        _unit(
            tag=20 + i,
            type_id=UnitTypeId.ROACH,
            x=front.x + 0.3 * i,
            y=front.y,
        )
        for i in range(3)
    ]
    for r in roaches:
        r.ground_range = 4.0
        r.ground_dps = 11.2
        r.weapon_cooldown = 0.0
    raiders = [
        _unit(
            tag=50 + i,
            type_id=UnitTypeId.ZEALOT,
            x=front.x + 2.0 + 0.3 * i,
            y=front.y + 1.0,
        )
        for i in range(3)
    ]
    for z in raiders:
        z.ground_dps = 18.0
        z.ground_range = 0.1
        z.health = 100.0
        z.health_max = 100.0
        z.shield = 50.0
    bot = _bot(lings + roaches, raiders, ramp_top=ramp_top, natural=natural)
    ctrl = StubCombatController()
    ctrl.apply(
        bot,
        Command(
            command_type=CommandType.ATTACK,
            target_pos=main,
            engage_army=False,
            force_forward=True,
        ),
    )
    assert any(r.attack.called for r in roaches)


def test_sticky_tip_replaced_when_dead():
    a = _unit(tag=2, type_id=UnitTypeId.ZERGLING, x=11, y=10)
    b = _unit(tag=3, type_id=UnitTypeId.ZERGLING, x=12, y=10)
    c = _unit(tag=4, type_id=UnitTypeId.ZERGLING, x=13, y=10)
    tip1 = select_expo_watch_tip([a, b, c], n=2, sticky_tags={2, 3})
    assert {u.tag for u in tip1} == {2, 3}
    # tag 2 died — keep 3, fill with 4
    tip2 = select_expo_watch_tip([b, c], n=2, sticky_tags={2, 3})
    assert {u.tag for u in tip2} == {3, 4}


def test_tip12_keeps_roaches_at_home_guard():
    """L18: unprotected-expo tip-12 must not send the Roach ball as tip."""
    from src.runtime.stub_combat_controller import own_natural_front_park_point

    expo = Point2((80.0, 50.0))
    ramp_top = Point2((18.0, 14.0))
    natural = Point2((40.0, 30.0))
    lings = [
        _unit(tag=i, type_id=UnitTypeId.ZERGLING, x=50.0 + i, y=40.0)
        for i in range(1, 13)
    ]
    bot_probe = _bot([], [], ramp_top=ramp_top, natural=natural)
    front = own_natural_front_park_point(bot_probe)
    assert front is not None
    roaches = [
        _unit(
            tag=20 + i,
            type_id=UnitTypeId.ROACH,
            x=front.x + 0.3 * i,
            y=front.y,
        )
        for i in range(8)
    ]
    bot = _bot(
        lings + roaches,
        [],
        ramp_top=ramp_top,
        natural=natural,
    )
    ctrl = StubCombatController()
    ctrl.apply(
        bot,
        Command(
            command_type=CommandType.ATTACK,
            target_pos=expo,
            engage_army=False,
            detachment_size=HARASS_EXPO_DETACHMENT,
            rest_forward=False,
        ),
    )
    # Roaches stay on the home-guard park — never tip toward the expo.
    for r in roaches:
        r.attack.assert_not_called()
        if r.move.called:
            dest = Point2((r.move.call_args[0][0].x, r.move.call_args[0][0].y))
            assert float(dest.distance_to(front)) < 1.5 or dest == front
    # Lings still form the tip detachment.
    assert any(u.move.called or u.attack.called for u in lings)


def test_harass_expo_intent_has_detachment_of_two():
    # L56: tip-12 needs a Roach-era home ball (8–19). Pure ling packs flood.
    sit = ArmySituation(
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        own_army_power=80.0,
        enemy_army_power=200.0,
        own_roach_count=12,
        own_ling_count=20,
        unprotected_expos=(VisibleExpo(x=90.0, y=70.0, defender_power=5.0),),
    )
    intent = plan_army(sit, attack_gate_open=False)
    assert intent.mode == ArmyMode.HARASS_EXPO
    assert intent.detachment_size == HARASS_EXPO_DETACHMENT
    cmd = command_for_army_intent(intent)
    assert cmd is not None
    assert cmd.detachment_size == 12


def test_contain_defend_uses_watch_tip_not_full_army():
    sit = ArmySituation(
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        enemy_natural=(80.0, 50.0),
        own_army_power=50.0,
        enemy_army_power=10.0,
    )
    intent = plan_army(sit, attack_gate_open=False, defend_gate_open=True)
    assert intent.detachment_size == CONTAIN_WATCH_DETACHMENT
    assert intent.engage_army is False
    assert intent.hold_pos is None
    assert intent.rest_forward is False


def test_ling_runby_rest_stages_at_third_not_ramp():
    """Corridor blocked → rest parks at safe third (not ramp / not under HG)."""
    home = Point2((10.0, 10.0))
    enemy_main = Point2((100.0, 100.0))
    ramp_top = Point2((18.0, 14.0))
    expo = Point2((80.0, 50.0))
    # ≥40 from main so L15 accepts the third (70,90 was ~31 → free-shot zone).
    third = Point2((55.0, 95.0))
    assert float(third.distance_to(enemy_main)) >= 40.0
    lings = [
        _unit(tag=i, type_id=UnitTypeId.ZERGLING, x=12.0 + i, y=10.0)
        for i in range(1, 13)
    ]
    # Leaving ball on staging park→main so dive is blocked and rest must stage.
    blockers = [
        _unit(tag=50 + i, type_id=UnitTypeId.ADEPT, x=75.0 + i * 0.4, y=97.0)
        for i in range(4)
    ]
    for a in blockers:
        a.ground_range = 5.0
    bot = _bot(lings, blockers, ramp_top=ramp_top)
    ctrl = StubCombatController()
    ctrl.apply(
        bot,
        Command(
            command_type=CommandType.DEFEND,
            target_pos=expo,
            engage_army=False,
            detachment_size=2,
            hold_pos=third,
            rest_forward=True,
        ),
    )
    tip = [u for u in lings if u.tag in ctrl._expo_watch_tip_tags]
    rest = [u for u in lings if u.tag not in ctrl._expo_watch_tip_tags]
    assert len(tip) == 2
    assert len(rest) == 10
    for u in tip:
        assert u.move.called
    for u in rest:
        u.attack.assert_not_called()
        assert u.move.called
        dest = Point2((u.move.call_args[0][0].x, u.move.call_args[0][0].y))
        assert float(dest.distance_to(third)) < 1.0 or dest == third
        assert float(dest.distance_to(enemy_main)) >= 40.0
        assert dest != ramp_top


def test_ling_runby_rest_dives_workers_when_army_leaves():
    home = Point2((10.0, 10.0))
    expo = Point2((80.0, 50.0))
    third = Point2((70.0, 90.0))
    tip_lings = [
        _unit(tag=1, type_id=UnitTypeId.ZERGLING, x=78.0, y=50.0),
        _unit(tag=2, type_id=UnitTypeId.ZERGLING, x=79.0, y=50.0),
    ]
    rest = [
        _unit(tag=i, type_id=UnitTypeId.ZERGLING, x=68.0 + i, y=88.0)
        for i in range(3, 13)
    ]
    probe = _unit(
        tag=90, type_id=UnitTypeId.PROBE, x=102.0, y=100.0, worker=True
    )
    # Army committed mid-map away from their main (clear of rest→main).
    zealots = [
        _unit(tag=50 + i, type_id=UnitTypeId.ZEALOT, x=40.0 + i, y=40.0)
        for i in range(4)
    ]
    bot = _bot(tip_lings + rest, [probe] + zealots)
    ctrl = StubCombatController()
    ctrl._expo_watch_tip_tags = {1, 2}
    ctrl.apply(
        bot,
        Command(
            command_type=CommandType.DEFEND,
            target_pos=expo,
            engage_army=False,
            detachment_size=2,
            hold_pos=third,
            rest_forward=True,
        ),
    )
    for u in rest:
        u.attack.assert_called()
        assert u.attack.call_args[0][0] is probe or getattr(
            u.attack.call_args[0][0], "x", None
        ) in (102.0, 100.0)


def test_rest_dives_empty_main_even_when_leaving_army_brushes_pack():
    """L17: leaving army behind rest must not cancel the empty-main dive (flee beat dive)."""
    from src.teacher.runby_geometry import runby_rest_staging_point

    home = Point2((10.0, 10.0))
    expo = Point2((80.0, 50.0))
    enemy_main = Point2((100.0, 100.0))
    park = runby_rest_staging_point(home, enemy_main, natural=expo, third=None)
    tip_lings = [
        _unit(tag=1, type_id=UnitTypeId.ZERGLING, x=78.0, y=50.0),
        _unit(tag=2, type_id=UnitTypeId.ZERGLING, x=79.0, y=50.0),
    ]
    rest = [
        _unit(
            tag=i,
            type_id=UnitTypeId.ZERGLING,
            x=float(park.x) + (i % 3) - 1,
            y=float(park.y) + (i % 2),
        )
        for i in range(3, 13)
    ]
    scv = _unit(tag=90, type_id=UnitTypeId.SCV, x=102.0, y=100.0, worker=True)
    # Move-out past natural toward us.
    leave = Point2(
        (
            float(expo.x) + (float(home.x) - float(expo.x)) * 0.25,
            float(expo.y) + (float(home.y) - float(expo.y)) * 0.25,
        )
    )
    # One marine brushes the pack from the *home* side of rest (behind dive
    # origin) so threats_on_rest fires but rest→main stays clear.
    brush = park.towards(home, 8.0)
    marines = [
        _unit(tag=50, type_id=UnitTypeId.MARINE, x=float(brush.x), y=float(brush.y)),
        _unit(
            tag=51,
            type_id=UnitTypeId.MARINE,
            x=float(leave.x),
            y=float(leave.y),
        ),
        _unit(
            tag=52,
            type_id=UnitTypeId.MARINE,
            x=float(leave.x) + 1.0,
            y=float(leave.y),
        ),
    ]
    for m in marines:
        m.ground_dps = 9.8
        m.ground_range = 5.0
        m.health = 45.0
        m.health_max = 45.0
    bot = _bot(tip_lings + rest, [scv] + marines)
    ctrl = StubCombatController()
    ctrl._expo_watch_tip_tags = {1, 2}
    ctrl.apply(
        bot,
        Command(
            command_type=CommandType.DEFEND,
            target_pos=expo,
            engage_army=False,
            detachment_size=2,
            hold_pos=park,
            rest_forward=True,
        ),
    )
    # Must dive workers / main — not flee-move away from the brushing marine.
    attacked = 0
    for u in rest:
        if u.attack.called:
            attacked += 1
            tgt = u.attack.call_args[0][0]
            assert tgt is scv or (
                isinstance(tgt, Point2)
                and float(tgt.distance_to(enemy_main)) < 1.0
            )
        assert not (
            u.move.called and not u.attack.called
        ), "must not flee the leaving ball instead of diving the empty main"
    assert attacked >= 4


def test_rest_attack_moves_main_when_clear_even_in_fow():
    """
    L17: move-out confirmed + path clear → attack-move main even in FoW.
    """
    expo = Point2((80.0, 50.0))
    park = Point2((55.0, 95.0))
    enemy_main = Point2((100.0, 100.0))
    tip_lings = [
        _unit(tag=1, type_id=UnitTypeId.ZERGLING, x=74.0, y=70.0),
        _unit(tag=2, type_id=UnitTypeId.ZERGLING, x=75.0, y=70.0),
    ]
    rest = [
        _unit(tag=i, type_id=UnitTypeId.ZERGLING, x=52.0 + (i % 3), y=93.0)
        for i in range(3, 13)
    ]
    # Leaving army mid-map (clear of staging→main); no probes visible.
    zealots = [
        _unit(tag=50 + i, type_id=UnitTypeId.ZEALOT, x=40.0 + i, y=40.0)
        for i in range(4)
    ]
    bot = _bot(tip_lings + rest, zealots)
    ctrl = StubCombatController()
    ctrl._expo_watch_tip_tags = {1, 2}
    ctrl.apply(
        bot,
        Command(
            command_type=CommandType.DEFEND,
            target_pos=expo,
            engage_army=False,
            detachment_size=2,
            hold_pos=park,
            rest_forward=True,
        ),
    )
    for u in rest:
        u.attack.assert_called()
        dest = u.attack.call_args[0][0]
        assert float(Point2((dest.x, dest.y)).distance_to(enemy_main)) < 1.0


def test_rest_parks_when_main_still_held_and_no_workers():
    """Hard anti-ling still in main → park; do not suicide up the ramp."""
    expo = Point2((80.0, 50.0))
    park = Point2((55.0, 95.0))
    enemy_main = Point2((100.0, 100.0))
    tip_lings = [
        _unit(tag=1, type_id=UnitTypeId.ZERGLING, x=74.0, y=70.0),
        _unit(tag=2, type_id=UnitTypeId.ZERGLING, x=75.0, y=70.0),
    ]
    rest = [
        _unit(tag=i, type_id=UnitTypeId.ZERGLING, x=52.0 + (i % 3), y=93.0)
        for i in range(3, 13)
    ]
    adepts = [
        _unit(tag=50 + i, type_id=UnitTypeId.ADEPT, x=98.0 + i * 0.3, y=98.0)
        for i in range(3)
    ]
    bot = _bot(tip_lings + rest, adepts)
    ctrl = StubCombatController()
    ctrl._expo_watch_tip_tags = {1, 2}
    ctrl.apply(
        bot,
        Command(
            command_type=CommandType.DEFEND,
            target_pos=expo,
            engage_army=False,
            detachment_size=2,
            hold_pos=park,
            rest_forward=True,
        ),
    )
    for u in rest:
        u.attack.assert_not_called()
        if u.move.called:
            dest = Point2((u.move.call_args[0][0].x, u.move.call_args[0][0].y))
            assert float(dest.distance_to(enemy_main)) >= 28.0


def test_rest_dives_when_army_leaves_natural():
    """
    L17: army just past the natural toward us → rest dives (early trigger).

    Must not wait until the ball is already mid-map / in our base.
    """
    own = Point2((10.0, 10.0))
    expo = Point2((80.0, 50.0))
    park = Point2((55.0, 95.0))
    tip_lings = [
        _unit(tag=1, type_id=UnitTypeId.ZERGLING, x=78.0, y=50.0),
        _unit(tag=2, type_id=UnitTypeId.ZERGLING, x=79.0, y=50.0),
    ]
    rest = [
        _unit(tag=i, type_id=UnitTypeId.ZERGLING, x=52.0 + (i % 3), y=93.0)
        for i in range(3, 13)
    ]
    probe = _unit(
        tag=90, type_id=UnitTypeId.PROBE, x=102.0, y=100.0, worker=True
    )
    # ~15% from natural toward our base — still closer to enemy than to us
    # (old mid-map rule would miss; natural-leave must fire).
    leave = Point2(
        (
            float(expo.x) + (float(own.x) - float(expo.x)) * 0.15,
            float(expo.y) + (float(own.y) - float(expo.y)) * 0.15,
        )
    )
    assert float(leave.distance_to(own)) > float(leave.distance_to(Point2((100.0, 100.0))))
    zealots = [
        _unit(
            tag=50 + i,
            type_id=UnitTypeId.ZEALOT,
            x=float(leave.x) + i * 0.4,
            y=float(leave.y),
        )
        for i in range(4)
    ]
    bot = _bot(tip_lings + rest, [probe] + zealots)
    ctrl = StubCombatController()
    ctrl._expo_watch_tip_tags = {1, 2}
    ctrl.apply(
        bot,
        Command(
            command_type=CommandType.DEFEND,
            target_pos=expo,
            engage_army=False,
            detachment_size=2,
            hold_pos=park,
            rest_forward=True,
        ),
    )
    for u in rest:
        u.attack.assert_called()


def test_rest_dives_only_after_move_out():
    """
    L17: move-out past natural confirmed → rest dives (even while approaching).

    Dive clear uses the staging park, not the live centroid.
    """
    expo = Point2((80.0, 50.0))
    park = Point2((55.0, 95.0))
    tip_lings = [
        _unit(tag=1, type_id=UnitTypeId.ZERGLING, x=78.0, y=50.0),
        _unit(tag=2, type_id=UnitTypeId.ZERGLING, x=79.0, y=50.0),
    ]
    rest = [
        _unit(tag=i, type_id=UnitTypeId.ZERGLING, x=14.0 + i, y=12.0)
        for i in range(3, 13)
    ]
    probe = _unit(
        tag=90, type_id=UnitTypeId.PROBE, x=102.0, y=100.0, worker=True
    )
    # Army mid-map toward us = move-out confirmed.
    zealots = [
        _unit(tag=50 + i, type_id=UnitTypeId.ZEALOT, x=40.0 + i, y=40.0)
        for i in range(4)
    ]
    bot = _bot(tip_lings + rest, [probe] + zealots)
    ctrl = StubCombatController()
    ctrl._expo_watch_tip_tags = {1, 2}
    ctrl.apply(
        bot,
        Command(
            command_type=CommandType.DEFEND,
            target_pos=expo,
            engage_army=False,
            detachment_size=2,
            hold_pos=park,
            rest_forward=True,
        ),
    )
    for u in rest:
        u.attack.assert_called()


def test_rest_parks_until_move_out_confirmed():
    """L17: army still at natural / home — rest parks, does not re-enter main."""
    expo = Point2((80.0, 50.0))
    third = Point2((55.0, 95.0))
    enemy_main = Point2((100.0, 100.0))
    tip_lings = [
        _unit(tag=1, type_id=UnitTypeId.ZERGLING, x=74.0, y=70.0),
        _unit(tag=2, type_id=UnitTypeId.ZERGLING, x=75.0, y=70.0),
    ]
    rest = [
        _unit(tag=i, type_id=UnitTypeId.ZERGLING, x=52.0 + (i % 3), y=93.0)
        for i in range(3, 13)
    ]
    probe = _unit(
        tag=90, type_id=UnitTypeId.PROBE, x=102.0, y=100.0, worker=True
    )
    # Holding natural — closer to enemy than to us → NOT move-out.
    zealots = [
        _unit(tag=50 + i, type_id=UnitTypeId.ZEALOT, x=78.0 + i, y=48.0)
        for i in range(3)
    ]
    bot = _bot(tip_lings + rest, [probe] + zealots)
    ctrl = StubCombatController()
    ctrl._expo_watch_tip_tags = {1, 2}
    ctrl.apply(
        bot,
        Command(
            command_type=CommandType.DEFEND,
            target_pos=expo,
            engage_army=False,
            detachment_size=2,
            hold_pos=third,
            rest_forward=True,
        ),
    )
    for u in rest:
        u.attack.assert_not_called()
        if u.move.called:
            dest = Point2((u.move.call_args[0][0].x, u.move.call_args[0][0].y))
            assert float(dest.distance_to(enemy_main)) >= 28.0


def test_rest_dives_main_when_corridor_clear_army_still_home():
    """Deprecated name: army at natural is NOT move-out → park (L17)."""
    expo = Point2((80.0, 50.0))
    third = Point2((55.0, 95.0))
    tip_lings = [
        _unit(tag=1, type_id=UnitTypeId.ZERGLING, x=74.0, y=70.0),
        _unit(tag=2, type_id=UnitTypeId.ZERGLING, x=75.0, y=70.0),
    ]
    rest = [
        _unit(tag=i, type_id=UnitTypeId.ZERGLING, x=52.0 + (i % 3), y=93.0)
        for i in range(3, 13)
    ]
    probe = _unit(
        tag=90, type_id=UnitTypeId.PROBE, x=102.0, y=100.0, worker=True
    )
    zealots = [
        _unit(tag=50 + i, type_id=UnitTypeId.ZEALOT, x=78.0 + i, y=48.0)
        for i in range(3)
    ]
    bot = _bot(tip_lings + rest, [probe] + zealots)
    ctrl = StubCombatController()
    ctrl._expo_watch_tip_tags = {1, 2}
    ctrl.apply(
        bot,
        Command(
            command_type=CommandType.DEFEND,
            target_pos=expo,
            engage_army=False,
            detachment_size=2,
            hold_pos=third,
            rest_forward=True,
        ),
    )
    for u in rest:
        u.attack.assert_not_called()


def test_rest_does_not_dive_into_adept_main_garrison():
    """L13: Adepts holding the main mineral line → park, do not rest-dive."""
    expo = Point2((80.0, 50.0))
    third = Point2((70.0, 90.0))
    tip_lings = [
        _unit(tag=1, type_id=UnitTypeId.ZERGLING, x=74.0, y=70.0),
        _unit(tag=2, type_id=UnitTypeId.ZERGLING, x=75.0, y=70.0),
    ]
    rest = [
        _unit(tag=i, type_id=UnitTypeId.ZERGLING, x=68.0 + i, y=88.0)
        for i in range(3, 13)
    ]
    probe = _unit(
        tag=90, type_id=UnitTypeId.PROBE, x=102.0, y=100.0, worker=True
    )
    adepts = [
        _unit(tag=50 + i, type_id=UnitTypeId.ADEPT, x=98.0 + i * 0.3, y=99.0)
        for i in range(3)
    ]
    for a in adepts:
        a.ground_range = 5.0
    bot = _bot(tip_lings + rest, [probe] + adepts)
    ctrl = StubCombatController()
    ctrl._expo_watch_tip_tags = {1, 2}
    ctrl.apply(
        bot,
        Command(
            command_type=CommandType.DEFEND,
            target_pos=expo,
            engage_army=False,
            detachment_size=2,
            hold_pos=third,
            rest_forward=True,
        ),
    )
    for u in rest:
        u.attack.assert_not_called()


def test_rest_does_not_dive_workers_through_leaving_adepts():
    """L12: Adept ball on rest→main corridor → stay at park, do not dive."""
    home = Point2((10.0, 10.0))
    expo = Point2((80.0, 50.0))
    third = Point2((70.0, 90.0))
    tip_lings = [
        _unit(tag=1, type_id=UnitTypeId.ZERGLING, x=74.0, y=70.0),
        _unit(tag=2, type_id=UnitTypeId.ZERGLING, x=75.0, y=70.0),
    ]
    rest = [
        _unit(tag=i, type_id=UnitTypeId.ZERGLING, x=68.0 + i, y=88.0)
        for i in range(3, 13)
    ]
    probe = _unit(
        tag=90, type_id=UnitTypeId.PROBE, x=102.0, y=100.0, worker=True
    )
    # Leaving Adepts sit on the rest→main corridor (between park and main).
    adepts = [
        _unit(tag=50 + i, type_id=UnitTypeId.ADEPT, x=86.0 + i * 0.5, y=93.0)
        for i in range(6)
    ]
    for a in adepts:
        a.ground_range = 5.0
    bot = _bot(tip_lings + rest, [probe] + adepts)
    ctrl = StubCombatController()
    ctrl._expo_watch_tip_tags = {1, 2}
    ctrl.apply(
        bot,
        Command(
            command_type=CommandType.DEFEND,
            target_pos=expo,
            engage_army=False,
            detachment_size=2,
            hold_pos=third,
            rest_forward=True,
        ),
    )
    enemy_main = Point2((100.0, 100.0))
    for u in rest:
        u.attack.assert_not_called()
        u.move.assert_called()
        dest = Point2((u.move.call_args[0][0].x, u.move.call_args[0][0].y))
        # Park or flee off-path — never march toward the main through Adepts.
        assert float(dest.distance_to(enemy_main)) >= float(
            Point2((u.position.x, u.position.y)).distance_to(enemy_main)
        ) - 1.0


def test_tip_moves_to_expo_does_not_attack_empty():
    home = Point2((10.0, 10.0))
    ramp_top = Point2((18.0, 14.0))
    expo = Point2((80.0, 50.0))
    lings = [
        _unit(tag=i, type_id=UnitTypeId.ZERGLING, x=12.0 + i, y=10.0)
        for i in range(1, 7)
    ]
    bot = _bot(lings, [], ramp_top=ramp_top)
    ctrl = StubCombatController()
    ctrl.apply(
        bot,
        Command(
            command_type=CommandType.ATTACK,
            target_pos=expo,
            engage_army=False,
            detachment_size=2,
            # Stale hatch hold_pos must not override the main-ramp park.
            hold_pos=home,
        ),
    )
    tip = [u for u in lings if u.tag in ctrl._expo_watch_tip_tags]
    rest = [u for u in lings if u.tag not in ctrl._expo_watch_tip_tags]
    assert len(tip) == 2
    for u in tip:
        u.move.assert_called()
        assert u.move.call_args[0][0] == expo
        u.attack.assert_not_called()
    for u in rest:
        assert u.move.call_args[0][0] == ramp_top
        assert u.move.call_args[0][0] != home


def test_tip_kills_isolated_worker_only():
    home = Point2((10.0, 10.0))
    expo = Point2((80.0, 50.0))
    tip_lings = [
        _unit(tag=1, type_id=UnitTypeId.ZERGLING, x=78.0, y=50.0),
        _unit(tag=2, type_id=UnitTypeId.ZERGLING, x=79.0, y=50.0),
    ]
    rest = [_unit(tag=3, type_id=UnitTypeId.ZERGLING, x=12.0, y=10.0)]
    probe = _unit(
        tag=90, type_id=UnitTypeId.PROBE, x=82.0, y=52.0, worker=True
    )
    # Army far at enemy main — probe is isolated.
    zealots = [
        _unit(tag=50 + i, type_id=UnitTypeId.ZEALOT, x=100.0, y=100.0)
        for i in range(4)
    ]
    bot = _bot(tip_lings + rest, [probe] + zealots)
    ctrl = StubCombatController()
    ctrl._expo_watch_tip_tags = {1, 2}
    ctrl.apply(
        bot,
        Command(
            command_type=CommandType.ATTACK,
            target_pos=expo,
            engage_army=False,
            detachment_size=2,
            hold_pos=home,
        ),
    )
    for u in tip_lings:
        u.attack.assert_called()
        assert u.attack.call_args[0][0] is probe


def test_tip_does_not_attack_army_at_expo():
    home = Point2((10.0, 10.0))
    expo = Point2((80.0, 50.0))
    tip_lings = [
        _unit(tag=1, type_id=UnitTypeId.ZERGLING, x=78.0, y=50.0),
        _unit(tag=2, type_id=UnitTypeId.ZERGLING, x=79.0, y=50.0),
    ]
    rest = [_unit(tag=3, type_id=UnitTypeId.ZERGLING, x=12.0, y=10.0)]
    zealots = [
        _unit(tag=50 + i, type_id=UnitTypeId.ZEALOT, x=81.0 + i, y=50.0)
        for i in range(6)
    ]
    bot = _bot(tip_lings + rest, zealots)
    ctrl = StubCombatController()
    ctrl._expo_watch_tip_tags = {1, 2}
    ctrl.apply(
        bot,
        Command(
            command_type=CommandType.ATTACK,
            target_pos=expo,
            engage_army=False,
            detachment_size=2,
            hold_pos=home,
        ),
    )
    for u in tip_lings:
        u.attack.assert_not_called()
        u.move.assert_called()  # shadow or watch


def test_isolated_worker_helper():
    probe = _unit(tag=1, type_id=UnitTypeId.PROBE, x=80, y=50, worker=True)
    zealot = _unit(tag=2, type_id=UnitTypeId.ZEALOT, x=100, y=100)
    assert isolated_enemy_workers([probe, zealot], combatants=[zealot]) == [probe]
    close = _unit(tag=3, type_id=UnitTypeId.ZEALOT, x=82, y=50)
    assert isolated_enemy_workers([probe, close], combatants=[close]) == []


def test_enemy_attack_commit_when_blob_near_us():
    own = Point2((10.0, 10.0))
    enemy = Point2((100.0, 100.0))
    far = [_unit(tag=i, type_id=UnitTypeId.ZEALOT, x=95, y=95) for i in range(5)]
    assert enemy_attack_commit(far, own_start=own, enemy_start=enemy) is False
    near = [
        _unit(tag=i, type_id=UnitTypeId.ZEALOT, x=30.0 + i, y=30.0)
        for i in range(5)
    ]
    assert enemy_attack_commit(near, own_start=own, enemy_start=enemy) is True


def test_under_threat_forces_army_over_primary_tech():
    world = WorldState(
        minerals=400,
        vespene=120,
        larva=4,
        supply_left=20,
        unit_counts={"DRONE": 16, "ROACH": 2},
        structure_counts={
            "HATCHERY": 1,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
        },
        townhall_count=1,
    )
    # Warren affordable — without threat would be PRIMARY.
    intent = plan_economy(
        world,
        ROACH_TRANSITION_PIPELINE,
        under_threat=True,
        army_tech_ready=True,
    )
    assert intent.macro_preference == MacroPreference.ARMY
