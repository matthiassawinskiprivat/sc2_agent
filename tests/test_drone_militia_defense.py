"""L53: early 2-base drone militia when no fighting army exists."""

from types import SimpleNamespace
from unittest.mock import MagicMock

from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2

from src.agent.commands import Command, CommandType
from src.runtime.stub_combat_controller import (
    RETREAT_HP_FRAC,
    StubCombatController,
    drone_militia_form_up_point,
    drone_militia_should_defend,
    drone_militia_should_gather_now,
    furthest_base_from_point,
    own_combat_army_body_count,
)
from src.teacher.army_planner import ArmySituation, plan_army


def _drone(*, tag: int, x: float, y: float, health: float = 40.0, health_max: float = 40.0):
    u = MagicMock()
    u.tag = tag
    u.type_id = UnitTypeId.DRONE
    u.is_structure = False
    u.is_worker = True
    u.position = Point2((x, y))
    u.health = health
    u.health_max = health_max
    u.shield = 0.0
    u.shield_max = 0.0
    u.ground_dps = 4.75
    u.ground_range = 0.1
    u.air_dps = 0.0
    u.is_flying = False
    u.armor = 0.0
    u.armor_upgrade_level = 0
    u.bonus_damage = None
    u.weapon_cooldown = 0.0
    u.orders = []
    u.is_gathering = False
    u.attack = MagicMock(return_value=("atk", tag))
    u.move = MagicMock(return_value=("move", tag))
    u.gather = MagicMock(return_value=("gather", tag))
    u.distance_to = lambda other, _p=Point2((x, y)): _p.distance_to(
        other if isinstance(other, Point2) else other.position
    )
    return u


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
    u.attack = MagicMock(return_value=("atk", tag))
    u.move = MagicMock(return_value=("move", tag))
    u.distance_to = lambda other, _p=Point2((x, y)): _p.distance_to(
        other if isinstance(other, Point2) else other.position
    )
    return u


def _enemy_ling(*, tag: int, x: float, y: float):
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
    u.distance_to = lambda other, _p=Point2((x, y)): _p.distance_to(
        other if isinstance(other, Point2) else other.position
    )
    return u


def _bot(
    workers,
    enemies,
    *,
    home=Point2((10.0, 50.0)),
    natural=Point2((40.0, 50.0)),
    minerals=None,
):
    ths = [
        SimpleNamespace(position=home, tag=100),
        SimpleNamespace(position=natural, tag=101),
    ]
    townhalls = MagicMock()
    townhalls.exists = True
    townhalls.first = ths[0]
    townhalls.__iter__ = lambda self: iter(ths)
    if minerals is None:
        mineral = MagicMock()
        mineral.position = Point2((float(natural.x) + 2.0, float(natural.y)))
        mineral.tag = 900
        minerals = [mineral]
    return SimpleNamespace(
        units=list(workers),
        workers=list(workers),
        enemy_units=list(enemies),
        enemy_structures=[],
        townhalls=townhalls,
        start_location=home,
        mineral_field=list(minerals),
        has_creep=lambda p: True,
        do=MagicMock(),
        unit_tags_received_action=set(),
    )


def test_drone_militia_gate_helpers():
    assert own_combat_army_body_count(own_ling_count=0, own_roach_count=0) == 0
    assert own_combat_army_body_count(own_ling_count=2) == 2
    assert drone_militia_should_defend(
        under_threat=True, own_base_count=2, own_combat_army_count=0
    )
    assert not drone_militia_should_defend(
        under_threat=True, own_base_count=1, own_combat_army_count=0
    )
    assert not drone_militia_should_defend(
        under_threat=True, own_base_count=2, own_combat_army_count=3
    )
    assert not drone_militia_should_defend(
        under_threat=False, own_base_count=2, own_combat_army_count=0
    )


def test_drone_militia_planner_reason():
    """L53: planner announces drone_militia_defend on 2-base empty-army raid."""
    sit = ArmySituation(
        under_threat=True,
        own_start=(10.0, 50.0),
        enemy_start=(100.0, 50.0),
        own_base_count=2,
        own_combat_army_count=0,
        own_ling_count=0,
        own_roach_count=0,
        own_baneling_count=0,
        own_hydra_count=0,
    )
    intent = plan_army(sit, attack_gate_open=False)
    assert intent.reason == "drone_militia_defend"
    assert intent.mode.name == "DEFEND"


def test_drone_militia_skipped_when_army_present():
    sit = ArmySituation(
        under_threat=True,
        own_start=(10.0, 50.0),
        enemy_start=(100.0, 50.0),
        own_base_count=2,
        own_combat_army_count=6,
        own_ling_count=6,
    )
    intent = plan_army(sit, attack_gate_open=False)
    assert intent.reason == "home_under_attack"


def test_drone_militia_forms_then_attacks_together():
    """Scattered drones form up first; once clumped, all attack the raid."""
    home = Point2((10.0, 50.0))
    natural = Point2((40.0, 50.0))
    # Raid on the natural.
    enemies = [_enemy_ling(tag=50 + i, x=38.0 + 0.2 * i, y=50.0) for i in range(8)]
    # Drones scattered — not yet formed.
    drones = [
        _drone(tag=1, x=8.0, y=48.0),
        _drone(tag=2, x=12.0, y=52.0),
        _drone(tag=3, x=9.0, y=50.0),
        _drone(tag=4, x=11.0, y=49.0),
        _drone(tag=5, x=14.0, y=51.0),
        _drone(tag=6, x=7.0, y=53.0),
        _drone(tag=7, x=15.0, y=47.0),
        _drone(tag=8, x=6.0, y=50.0),
    ]
    bot = _bot(drones, enemies, home=home, natural=natural)
    ctrl = StubCombatController()
    cmd = Command(command_type=CommandType.DEFEND, target_pos=home)
    ctrl.apply(bot, cmd)

    form_pt = drone_militia_form_up_point(enemies, [home, natural])
    assert form_pt is not None
    # First frame: form-up moves, no attacks yet.
    assert any(d.move.called for d in drones)
    assert not any(d.attack.called for d in drones)
    assert ctrl.militia_active
    assert len(ctrl.militia_fight_tags) == 8

    # Place everyone on the form pad and re-apply → all attack together.
    for d in drones:
        d.position = Point2((float(form_pt.x) + 0.1, float(form_pt.y)))
        d.move.reset_mock()
        d.attack.reset_mock()
        d.distance_to = lambda other, _p=d.position: _p.distance_to(
            other if isinstance(other, Point2) else other.position
        )
    ctrl.apply(bot, cmd)
    assert all(d.attack.called for d in drones)
    assert ctrl._militia_committed


def test_drone_militia_low_hp_remine_furthest_base():
    """≤20% HP drones peel to the hatch farthest from the fight and remine."""
    home = Point2((10.0, 50.0))
    natural = Point2((40.0, 50.0))
    enemies = [_enemy_ling(tag=50, x=38.0, y=50.0)]
    healthy = _drone(tag=1, x=39.0, y=50.0)
    # Already near the form pad so militia can commit the healthy one.
    hurt = _drone(
        tag=2,
        x=39.5,
        y=50.5,
        health=float(40.0 * RETREAT_HP_FRAC),
        health_max=40.0,
    )
    # A few more full-HP drones on the pad so form-up commits.
    pack = [
        healthy,
        hurt,
        *[_drone(tag=10 + i, x=39.0 + 0.1 * i, y=50.0) for i in range(6)],
    ]
    bot = _bot(pack, enemies, home=home, natural=natural)
    ctrl = StubCombatController()
    cmd = Command(command_type=CommandType.DEFEND, target_pos=home)
    ctrl.apply(bot, cmd)

    assert 2 in ctrl.militia_remine_tags
    assert 2 not in ctrl.militia_fight_tags
    # Far hatch from natural raid is the main.
    far = furthest_base_from_point([home, natural], Point2((38.0, 50.0)))
    assert far == home
    assert hurt.move.called or hurt.gather.called
    # Healthy fighters are not remine-tagged.
    assert 1 in ctrl.militia_fight_tags


def test_drone_militia_clear_remines_all_survivors_to_minerals():
    """L53: when the raid ends, leftover fighters gather minerals (not idle move)."""
    home = Point2((10.0, 50.0))
    natural = Point2((40.0, 50.0))
    enemies = [_enemy_ling(tag=50, x=38.0, y=50.0)]
    drones = [_drone(tag=i, x=39.0 + 0.1 * i, y=50.0) for i in range(1, 9)]
    bot = _bot(drones, enemies, home=home, natural=natural)
    ctrl = StubCombatController()
    cmd = Command(command_type=CommandType.DEFEND, target_pos=home)
    ctrl.apply(bot, cmd)
    assert ctrl.militia_active

    # Raid over — no enemies; clear must remine every survivor.
    bot.enemy_units = []
    for d in drones:
        d.gather.reset_mock()
        d.move.reset_mock()
        d.attack.reset_mock()
    ctrl.apply(bot, cmd)
    assert not ctrl.militia_active
    assert all(d.gather.called for d in drones)
    assert not any(d.attack.called for d in drones)


def test_drone_militia_should_gather_when_on_mineral_line():
    """Helper: standing on minerals counts as arrived even outside hatch radius."""
    hatch = Point2((10.0, 50.0))
    # 12 > gather radius 10, but mineral is under the drone.
    drone_pos = Point2((22.0, 50.0))
    mineral_pos = Point2((22.5, 50.0))
    assert drone_militia_should_gather_now(
        drone_pos, hatch, nearest_mineral_pos=mineral_pos
    )
    assert not drone_militia_should_gather_now(
        Point2((40.0, 50.0)), hatch, nearest_mineral_pos=Point2((55.0, 50.0))
    )


def test_drone_militia_remine_gathers_when_standing_on_mineral_line():
    """L53: low-HP peel must gather when already on the far mineral line (no move spam)."""
    home = Point2((10.0, 50.0))
    natural = Point2((40.0, 50.0))
    enemies = [_enemy_ling(tag=50, x=38.0, y=50.0)]
    # Hurt drone already at the far (main) mineral line — hatch is 12 away.
    hurt = _drone(
        tag=2,
        x=22.0,
        y=50.0,
        health=float(40.0 * RETREAT_HP_FRAC),
        health_max=40.0,
    )
    home_mineral = MagicMock()
    home_mineral.position = Point2((22.5, 50.0))
    home_mineral.tag = 901
    nat_mineral = MagicMock()
    nat_mineral.position = Point2((42.0, 50.0))
    nat_mineral.tag = 900
    # Healthy pack on the natural pad so militia stays eligible.
    pack = [
        hurt,
        *[_drone(tag=10 + i, x=39.0 + 0.1 * i, y=50.0) for i in range(7)],
    ]
    bot = _bot(
        pack, enemies, home=home, natural=natural, minerals=[home_mineral, nat_mineral]
    )
    ctrl = StubCombatController()
    cmd = Command(command_type=CommandType.DEFEND, target_pos=home)
    ctrl.apply(bot, cmd)

    assert 2 in ctrl.militia_remine_tags
    assert hurt.gather.called
    assert not hurt.move.called
    # Gather the patch under the drone, not the raid-side natural.
    gather_arg = hurt.gather.call_args[0][0]
    assert gather_arg is home_mineral
