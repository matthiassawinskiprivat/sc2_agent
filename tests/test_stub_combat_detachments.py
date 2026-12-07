"""Siege detachments: peel a few onto workers/stalkers; finish damaged bases."""

from types import SimpleNamespace
from unittest.mock import MagicMock

from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2

from src.agent.commands import Command, CommandType
from src.runtime.stub_combat_controller import (
    StubCombatController,
    assign_attack_targets,
    assign_worker_squads,
    detachment_size_for_target,
    has_crushing_melee_surround,
    nearby_broodlings,
    nearby_enemy_combat_threats,
    select_harass_target,
    select_local_acquire_target,
    select_objective_focus,
    select_squad_focus_target,
)


def _ling(*, tag: int, x: float, y: float, real_speed: float = 5.82):
    u = MagicMock()
    u.tag = tag
    u.type_id = UnitTypeId.ZERGLING
    u.is_structure = False
    u.is_worker = False
    u.is_light = True
    u.is_armored = False
    u.is_biological = True
    u.is_mechanical = False
    u.position = Point2((x, y))
    u.health = 35.0
    u.health_max = 35.0
    u.shield = 0.0
    u.ground_dps = 7.14
    u.ground_range = 0.1
    u.armor = 0.0
    u.armor_upgrade_level = 0
    u.bonus_damage = None
    u.real_speed = real_speed
    u.movement_speed = 4.13
    u.attack = MagicMock(return_value="atk")
    u.move = MagicMock(return_value="move")
    u.distance_to = lambda other, _p=Point2((x, y)): _p.distance_to(
        other if isinstance(other, Point2) else other.position
    )
    return u


def _probe(*, tag: int, x: float, y: float):
    u = MagicMock()
    u.tag = tag
    u.type_id = UnitTypeId.PROBE
    u.is_structure = False
    u.is_worker = True
    u.is_light = True
    u.position = Point2((x, y))
    u.health = 20.0
    u.health_max = 20.0
    u.shield = 20.0
    u.shield_max = 20.0
    u.ground_dps = 0.0
    u.ground_range = 0.1
    u.armor = 0.0
    u.armor_upgrade_level = 0
    u.bonus_damage = None
    u.real_speed = 3.94
    u.distance_to = lambda other, _p=Point2((x, y)): _p.distance_to(
        other if isinstance(other, Point2) else other.position
    )
    return u


def _drone(*, tag: int, x: float, y: float):
    u = MagicMock()
    u.tag = tag
    u.type_id = UnitTypeId.DRONE
    u.is_structure = False
    u.is_worker = True
    u.is_light = True
    u.position = Point2((x, y))
    u.health = 40.0
    u.health_max = 40.0
    u.shield = 0.0
    u.shield_max = 0.0
    u.ground_dps = 0.0
    u.ground_range = 0.1
    u.armor = 0.0
    u.armor_upgrade_level = 0
    u.bonus_damage = None
    u.real_speed = 3.94
    u.distance_to = lambda other, _p=Point2((x, y)): _p.distance_to(
        other if isinstance(other, Point2) else other.position
    )
    return u


def _roach(*, tag: int, x: float, y: float, health: float = 145.0):
    u = MagicMock()
    u.tag = tag
    u.type_id = UnitTypeId.ROACH
    u.is_structure = False
    u.is_worker = False
    u.is_light = False
    u.is_armored = True
    u.is_biological = True
    u.position = Point2((x, y))
    u.health = health
    u.health_max = 145.0
    u.shield = 0.0
    u.shield_max = 0.0
    u.ground_dps = 11.2
    u.ground_range = 4.0
    u.armor = 1.0
    u.armor_upgrade_level = 0
    u.bonus_damage = None
    u.real_speed = 2.95
    u.distance_to = lambda other, _p=Point2((x, y)): _p.distance_to(
        other if isinstance(other, Point2) else other.position
    )
    return u


def _hatch(*, tag: int, x: float, y: float, health: float = 800.0):
    u = MagicMock()
    u.tag = tag
    u.type_id = UnitTypeId.HATCHERY
    u.is_structure = True
    u.is_worker = False
    u.position = Point2((x, y))
    u.health = health
    u.health_max = 1500.0
    u.shield = 0.0
    u.shield_max = 0.0
    u.ground_dps = 0.0
    u.ground_range = 0.0
    u.armor = 1.0
    u.armor_upgrade_level = 0
    u.bonus_damage = None
    u.distance_to = lambda other, _p=Point2((x, y)): _p.distance_to(
        other if isinstance(other, Point2) else other.position
    )
    return u


def _spine(*, tag: int, x: float, y: float, health: float = 300.0):
    u = MagicMock()
    u.tag = tag
    u.type_id = UnitTypeId.SPINECRAWLER
    u.is_structure = True
    u.is_worker = False
    u.position = Point2((x, y))
    u.health = health
    u.health_max = 300.0
    u.shield = 0.0
    u.shield_max = 0.0
    u.ground_dps = 0.0
    u.ground_range = 0.0
    u.armor = 1.0
    u.armor_upgrade_level = 0
    u.bonus_damage = None
    u.distance_to = lambda other, _p=Point2((x, y)): _p.distance_to(
        other if isinstance(other, Point2) else other.position
    )
    return u


def _broodling(*, tag: int, x: float, y: float):
    u = MagicMock()
    u.tag = tag
    u.type_id = UnitTypeId.BROODLING
    u.is_structure = False
    u.is_worker = False
    u.is_light = True
    u.position = Point2((x, y))
    u.health = 30.0
    u.health_max = 30.0
    u.shield = 0.0
    u.ground_dps = 4.0
    u.ground_range = 0.1
    u.armor = 0.0
    u.armor_upgrade_level = 0
    u.bonus_damage = None
    u.real_speed = 3.37
    u.attack = MagicMock(return_value="atk")
    u.move = MagicMock(return_value="move")
    u.distance_to = lambda other, _p=Point2((x, y)): _p.distance_to(
        other if isinstance(other, Point2) else other.position
    )
    return u


def _stalker(*, tag: int, x: float, y: float, health: float = 80.0, shield: float = 80.0):
    u = MagicMock()
    u.tag = tag
    u.type_id = UnitTypeId.STALKER
    u.is_structure = False
    u.is_worker = False
    u.is_light = False
    u.is_armored = True
    u.position = Point2((x, y))
    u.health = health
    u.health_max = 80.0
    u.shield = shield
    u.shield_max = 80.0
    u.ground_dps = 9.7
    u.ground_range = 6.0
    u.armor = 1.0
    u.armor_upgrade_level = 0
    u.bonus_damage = None
    u.real_speed = 4.13
    u.distance_to = lambda other, _p=Point2((x, y)): _p.distance_to(
        other if isinstance(other, Point2) else other.position
    )
    return u


def _nexus(*, tag: int, x: float, y: float, health: float = 1000.0, shield: float = 1000.0):
    u = MagicMock()
    u.tag = tag
    u.type_id = UnitTypeId.NEXUS
    u.is_structure = True
    u.is_worker = False
    u.position = Point2((x, y))
    u.health = health
    u.health_max = 1000.0
    u.shield = shield
    u.shield_max = 1000.0
    u.ground_dps = 0.0
    u.ground_range = 0.0
    u.armor = 1.0
    u.armor_upgrade_level = 0
    u.bonus_damage = None
    u.distance_to = lambda other, _p=Point2((x, y)): _p.distance_to(
        other if isinstance(other, Point2) else other.position
    )
    return u


def _bot(units, enemies, structures=None, home=Point2((10.0, 10.0))):
    th = SimpleNamespace(position=home)
    townhalls = MagicMock()
    townhalls.exists = True
    townhalls.first = th
    return SimpleNamespace(
        units=units,
        enemy_units=enemies,
        enemy_structures=structures or [],
        townhalls=townhalls,
        start_location=home,
        has_creep=lambda p: True,
        do=MagicMock(),
    )


def test_detachment_size_worker_is_small():
    lings = [_ling(tag=i, x=50.0 + 0.2 * i, y=50.0) for i in range(1, 13)]
    probe = _probe(tag=99, x=55.0, y=50.0)
    assert detachment_size_for_target(probe, lings) == 4


def test_detachment_size_stalker_is_modest():
    lings = [_ling(tag=i, x=50.0 + 0.2 * i, y=50.0) for i in range(1, 17)]
    stalker = _stalker(tag=99, x=55.0, y=50.0)
    n = detachment_size_for_target(stalker, lings)
    assert 6 <= n <= 8


def test_objective_ignores_buildings_when_combat_nearby():
    """Nearby Stalker/Roach → fight army, do not hard-target the Nexus."""
    ready = [_ling(tag=1, x=50.0, y=50.0)]
    nexus = _nexus(tag=10, x=60.0, y=50.0, health=200.0, shield=0.0)
    stalker = _stalker(tag=11, x=55.0, y=50.0)
    assert nearby_enemy_combat_threats([stalker, nexus], ready)
    assert select_objective_focus([stalker, nexus], ready) is stalker


def test_objective_sieges_damaged_nexus_when_only_workers_nearby():
    ready = [_ling(tag=1, x=50.0, y=50.0)]
    nexus = _nexus(tag=10, x=60.0, y=50.0, health=200.0, shield=0.0)
    probe = _probe(tag=11, x=55.0, y=50.0)
    assert not nearby_enemy_combat_threats([probe, nexus], ready)
    assert select_objective_focus([probe, nexus], ready) is nexus


def test_objective_prefers_outer_building_closest_to_home():
    """No army nearby → outer rim building toward our base, not the deep Hatch."""
    ready = [_ling(tag=1, x=55.0, y=50.0)]
    home = Point2((10.0, 50.0))
    hatch = _hatch(tag=10, x=70.0, y=50.0, health=1500.0)
    spine = _spine(tag=11, x=58.0, y=50.0, health=300.0)
    assert (
        select_objective_focus([hatch, spine], ready, home=home) is spine
    )


def test_objective_finishes_damaged_hatch_over_outer_full_hp():
    ready = [_ling(tag=1, x=55.0, y=50.0)]
    home = Point2((10.0, 50.0))
    hatch = _hatch(tag=10, x=70.0, y=50.0, health=400.0)
    spine = _spine(tag=11, x=58.0, y=50.0, health=300.0)
    assert (
        select_objective_focus([hatch, spine], ready, home=home) is hatch
    )


def test_army_sieges_outer_spine_not_idle_on_deep_hatch():
    lings = [_ling(tag=i, x=54.0 + 0.2 * i, y=50.0) for i in range(1, 9)]
    hatch = _hatch(tag=10, x=72.0, y=50.0, health=1500.0)
    spine = _spine(tag=11, x=58.0, y=50.0, health=300.0)
    bot = _bot(lings, [], structures=[hatch, spine], home=Point2((10.0, 50.0)))
    ctrl = StubCombatController()
    cmd = Command(command_type=CommandType.ATTACK, target_pos=Point2((100.0, 100.0)))
    ctrl.apply(bot, cmd)

    assert ctrl._focus_tag == 11
    assert any(ling.attack.call_args == ((spine,),) for ling in lings)


def test_broodlings_trigger_pullback_not_a_fight():
    lings = [_ling(tag=i, x=58.0 + 0.2 * i, y=50.0) for i in range(1, 9)]
    broodlings = [_broodling(tag=90 + i, x=60.0, y=50.0 + 0.3 * i) for i in range(4)]
    spine = _spine(tag=11, x=66.0, y=50.0)
    bot = _bot(lings, broodlings, structures=[spine], home=Point2((10.0, 50.0)))
    ctrl = StubCombatController()
    cmd = Command(command_type=CommandType.ATTACK, target_pos=Point2((100.0, 100.0)))
    ctrl.apply(bot, cmd)

    assert nearby_broodlings(broodlings + [spine], lings)
    assert all(not ling.attack.called for ling in lings)
    assert any(ling.move.called for ling in lings)


def test_after_broodlings_gone_siege_resumes_on_building():
    lings = [_ling(tag=i, x=58.0 + 0.2 * i, y=50.0) for i in range(1, 9)]
    spine = _spine(tag=11, x=62.0, y=50.0)
    bot = _bot(lings, [], structures=[spine], home=Point2((10.0, 50.0)))
    ctrl = StubCombatController()
    cmd = Command(command_type=CommandType.ATTACK, target_pos=Point2((100.0, 100.0)))
    ctrl.apply(bot, cmd)

    assert ctrl._focus_tag == 11
    assert any(ling.attack.call_args == ((spine,),) for ling in lings)


def test_harass_picks_probe_while_sieging_nexus():
    ready = [_ling(tag=i, x=50.0 + 0.2 * i, y=50.0) for i in range(1, 5)]
    nexus = _nexus(tag=10, x=60.0, y=50.0)
    probe = _probe(tag=11, x=55.0, y=50.0)
    assert select_harass_target([nexus, probe], ready, nexus) is probe


def test_assign_peels_few_onto_probe_rest_on_nexus():
    lings = [_ling(tag=i, x=50.0 + 0.2 * i, y=50.0) for i in range(1, 13)]
    nexus = _nexus(tag=10, x=70.0, y=50.0)
    probe = _probe(tag=11, x=52.0, y=50.0)
    assigns = assign_attack_targets(lings, primary=nexus, harass=probe)
    on_probe = sum(1 for t in assigns.values() if t is probe)
    on_nexus = sum(1 for t in assigns.values() if t is nexus)
    assert on_probe == 4
    assert on_nexus == 8


def test_army_keeps_sieging_nexus_when_probe_appears():
    lings = [_ling(tag=i, x=50.0 + 0.2 * i, y=50.0) for i in range(1, 13)]
    nexus = _nexus(tag=10, x=58.0, y=50.0, health=400.0, shield=200.0)
    probe = _probe(tag=11, x=52.0, y=50.0)
    bot = _bot(lings, [probe], structures=[nexus])
    ctrl = StubCombatController()
    cmd = Command(command_type=CommandType.ATTACK, target_pos=Point2((100.0, 100.0)))
    ctrl.apply(bot, cmd)

    assert ctrl._focus_tag == 10
    on_probe = sum(1 for ling in lings if ling.attack.call_args == ((probe,),))
    on_nexus = sum(1 for ling in lings if ling.attack.call_args == ((nexus,),))
    assert on_probe == 4
    assert on_nexus == 8


def _scv(*, tag: int, x: float, y: float):
    u = MagicMock()
    u.tag = tag
    u.type_id = UnitTypeId.SCV
    u.is_structure = False
    u.is_worker = True
    u.is_light = True
    u.position = Point2((x, y))
    u.health = 45.0
    u.health_max = 45.0
    u.shield = 0.0
    u.shield_max = 0.0
    u.ground_dps = 0.0
    u.ground_range = 0.1
    u.armor = 0.0
    u.armor_upgrade_level = 0
    u.bonus_damage = None
    u.real_speed = 3.94
    u.distance_to = lambda other, _p=Point2((x, y)): _p.distance_to(
        other if isinstance(other, Point2) else other.position
    )
    return u


def _depot(*, tag: int, x: float, y: float):
    u = MagicMock()
    u.tag = tag
    u.type_id = UnitTypeId.SUPPLYDEPOT
    u.is_structure = True
    u.is_worker = False
    u.position = Point2((x, y))
    u.health = 400.0
    u.health_max = 400.0
    u.shield = 0.0
    u.shield_max = 0.0
    u.ground_dps = 0.0
    u.ground_range = 0.0
    u.armor = 1.0
    u.armor_upgrade_level = 0
    u.bonus_damage = None
    u.distance_to = lambda other, _p=Point2((x, y)): _p.distance_to(
        other if isinstance(other, Point2) else other.position
    )
    return u


def test_small_pack_all_fights_scvs_not_two_on_building():
    """Do not leave a 2-ling tip on a depot while the rest fights SCVs."""
    lings = [_ling(tag=i, x=50.0 + 0.2 * i, y=50.0) for i in range(1, 7)]
    depot = _depot(tag=10, x=62.0, y=50.0)
    scvs = [_scv(tag=20 + i, x=55.0 + 0.4 * i, y=50.0) for i in range(4)]
    assigns = assign_attack_targets(
        lings,
        primary=depot,
        harass=scvs[0],
        workers=scvs,
        ref=Point2((10.0, 50.0)),
    )
    assert all(t in scvs for t in assigns.values())
    assert depot not in assigns.values()

    bot = _bot(lings, scvs, structures=[depot], home=Point2((10.0, 50.0)))
    ctrl = StubCombatController()
    cmd = Command(command_type=CommandType.ATTACK, target_pos=Point2((100.0, 100.0)))
    ctrl.apply(bot, cmd)

    on_depot = sum(1 for ling in lings if ling.attack.call_args == ((depot,),))
    on_scv = sum(
        1
        for ling in lings
        if ling.attack.called and ling.attack.call_args[0][0] in scvs
    )
    assert on_depot == 0
    assert on_scv == len(lings)


def test_army_focuses_nearby_stalker_not_nexus():
    """Combat in range → whole pack on the Stalker, Nexus ignored."""
    lings = [_ling(tag=i, x=64.0 + 0.15 * i, y=50.0) for i in range(1, 17)]
    nexus = _nexus(tag=10, x=66.0, y=50.0, health=300.0, shield=100.0)
    stalker = _stalker(tag=11, x=60.0, y=50.0)
    bot = _bot(lings, [stalker], structures=[nexus])
    ctrl = StubCombatController()
    cmd = Command(command_type=CommandType.ATTACK, target_pos=Point2((100.0, 100.0)))
    ctrl.apply(bot, cmd)

    assert ctrl._focus_tag == 11
    on_stalker = sum(1 for ling in lings if ling.attack.call_args == ((stalker,),))
    on_nexus = sum(1 for ling in lings if ling.attack.call_args == ((nexus,),))
    assert on_stalker == len(lings)
    assert on_nexus == 0


def test_army_fights_roach_beside_hatch_not_the_building():
    lings = [_ling(tag=i, x=58.0 + 0.2 * i, y=50.0) for i in range(1, 13)]
    hatch = _hatch(tag=10, x=66.0, y=50.0, health=400.0)
    roach = _roach(tag=11, x=62.0, y=50.0)
    bot = _bot(lings, [roach], structures=[hatch])
    ctrl = StubCombatController()
    cmd = Command(command_type=CommandType.ATTACK, target_pos=Point2((100.0, 100.0)))
    ctrl.apply(bot, cmd)

    assert ctrl._focus_tag == 11
    assert all(ling.attack.call_args == ((roach,),) for ling in lings)


def test_harass_prefers_drone_at_hatch_over_isolated_far_drone():
    ready = [_ling(tag=i, x=58.0 + 0.2 * i, y=50.0) for i in range(1, 5)]
    hatch = _hatch(tag=10, x=60.0, y=50.0, health=400.0)
    mineral_drone = _drone(tag=11, x=63.0, y=52.0)
    far_drone = _drone(tag=12, x=45.0, y=50.0)  # isolated, farther from hatch
    picked = select_harass_target(
        [hatch, mineral_drone, far_drone], ready, hatch
    )
    assert picked is mineral_drone


def test_local_acquire_fights_enemy_ling_instead_of_walking_to_hatch():
    ling = _ling(tag=1, x=50.0, y=50.0)
    enemy = _ling(tag=2, x=53.0, y=50.0)
    hatch = _hatch(tag=10, x=70.0, y=50.0, health=400.0)
    assert select_local_acquire_target(ling, [enemy, hatch], assigned=hatch) is enemy


def test_local_acquire_ignores_workers_leave_to_harass_peel():
    ling = _ling(tag=1, x=60.0, y=50.0)
    drone = _drone(tag=11, x=62.5, y=50.0)
    hatch = _hatch(tag=10, x=65.0, y=50.0, health=400.0)
    assert select_local_acquire_target(ling, [drone, hatch], assigned=hatch) is None


def test_siege_does_not_walk_past_contact_enemy_ling():
    """Nearby enemy combatant becomes the focus — Hatch is ignored."""
    lings = [_ling(tag=i, x=50.0 + 0.15 * i, y=50.0) for i in range(1, 9)]
    lings[0] = _ling(tag=1, x=55.0, y=50.0)
    hatch = _hatch(tag=10, x=70.0, y=50.0, health=500.0)
    enemy = _ling(tag=99, x=57.5, y=50.0)
    bot = _bot(lings, [enemy], structures=[hatch])
    ctrl = StubCombatController()
    cmd = Command(command_type=CommandType.ATTACK, target_pos=Point2((100.0, 100.0)))
    ctrl.apply(bot, cmd)

    assert ctrl._focus_tag == 99
    assert lings[0].attack.call_args == ((enemy,),)
    assert all(
        ling.attack.call_args != ((hatch,),) for ling in lings if ling.attack.called
    )


def test_army_peels_onto_mineral_drones_while_sieging_hatch():
    lings = [_ling(tag=i, x=58.0 + 0.2 * i, y=50.0) for i in range(1, 13)]
    hatch = _hatch(tag=10, x=66.0, y=50.0, health=400.0)
    drones = [_drone(tag=20 + i, x=64.0, y=48.0 + 0.5 * i) for i in range(4)]
    far = _drone(tag=30, x=40.0, y=50.0)
    bot = _bot(lings, drones + [far], structures=[hatch], home=Point2((10.0, 50.0)))
    ctrl = StubCombatController()
    cmd = Command(command_type=CommandType.ATTACK, target_pos=Point2((100.0, 100.0)))
    ctrl.apply(bot, cmd)

    assert ctrl._focus_tag == 10
    on_drone = sum(
        1
        for ling in lings
        if ling.attack.called and ling.attack.call_args[0][0] in drones
    )
    on_hatch = sum(1 for ling in lings if ling.attack.call_args == ((hatch,),))
    on_far = sum(1 for ling in lings if ling.attack.call_args == ((far,),))
    # Half stay on Hatch; peel splits across mineral-line drones (not the far scout).
    assert on_hatch >= 6
    assert on_drone >= 4
    assert on_hatch + on_drone == len(lings)
    assert on_far == 0
    targeted = {
        ling.attack.call_args[0][0]
        for ling in lings
        if ling.attack.called and ling.attack.call_args[0][0] in drones
    }
    assert len(targeted) >= 2


def test_worker_squads_split_across_outer_drones():
    lings = [_ling(tag=i, x=50.0 + 0.2 * i, y=50.0) for i in range(1, 13)]
    # Outer drones toward home (x=10); one deeper in the line.
    outer_a = _drone(tag=20, x=55.0, y=48.0)
    outer_b = _drone(tag=21, x=56.0, y=52.0)
    deep = _drone(tag=22, x=68.0, y=50.0)
    home = Point2((10.0, 50.0))
    assigns = assign_worker_squads(
        lings, [deep, outer_a, outer_b], ref=home, squad_size=3
    )
    assert len(assigns) == 12
    counts: dict = {}
    for t in assigns.values():
        counts[t.tag] = counts.get(t.tag, 0) + 1
    # Outer workers first; leftover lings spill onto the first outer, not only deep.
    assert counts.get(20, 0) >= 3
    assert counts.get(21, 0) == 3
    assert counts.get(22, 0) == 3
    assert counts[20] + counts[21] + counts[22] == 12


def test_only_drones_left_splits_squads_not_one_blob():
    lings = [_ling(tag=i, x=50.0 + 0.2 * i, y=50.0) for i in range(1, 13)]
    drones = [
        _drone(tag=20, x=58.0, y=48.0),
        _drone(tag=21, x=59.0, y=50.0),
        _drone(tag=22, x=60.0, y=52.0),
        _drone(tag=23, x=70.0, y=50.0),
    ]
    bot = _bot(lings, drones, structures=[], home=Point2((10.0, 50.0)))
    ctrl = StubCombatController()
    cmd = Command(command_type=CommandType.ATTACK, target_pos=Point2((100.0, 100.0)))
    ctrl.apply(bot, cmd)

    targets = [
        ling.attack.call_args[0][0]
        for ling in lings
        if ling.attack.called
    ]
    assert len(targets) == len(lings)
    distinct = {t.tag for t in targets}
    assert len(distinct) >= 3
    # Prefer outer drones (closer to home) over the deep one.
    assert 23 not in distinct or distinct != {23}


def test_melee_prefers_outer_rim_of_clump_not_core():
    ready = [_ling(tag=1, x=50.0, y=50.0)]
    # Tight clump: near-rim toward pack vs damaged core further in.
    rim = MagicMock()
    rim.tag = 10
    rim.type_id = UnitTypeId.ZERGLING
    rim.is_structure = False
    rim.is_worker = False
    rim.position = Point2((56.0, 50.0))
    rim.health = 35.0
    rim.health_max = 35.0
    rim.shield = 0.0
    rim.ground_dps = 7.0
    rim.ground_range = 0.1
    rim.distance_to = lambda other, _p=Point2((56.0, 50.0)): _p.distance_to(
        other if isinstance(other, Point2) else other.position
    )
    core = MagicMock()
    core.tag = 11
    core.type_id = UnitTypeId.ZERGLING
    core.is_structure = False
    core.is_worker = False
    core.position = Point2((60.0, 50.0))
    core.health = 5.0
    core.health_max = 35.0
    core.shield = 0.0
    core.ground_dps = 7.0
    core.ground_range = 0.1
    core.distance_to = lambda other, _p=Point2((60.0, 50.0)): _p.distance_to(
        other if isinstance(other, Point2) else other.position
    )
    buddy = MagicMock()
    buddy.tag = 12
    buddy.type_id = UnitTypeId.ZERGLING
    buddy.is_structure = False
    buddy.is_worker = False
    buddy.position = Point2((60.5, 50.5))
    buddy.health = 35.0
    buddy.health_max = 35.0
    buddy.shield = 0.0
    buddy.ground_dps = 7.0
    buddy.ground_range = 0.1
    buddy.distance_to = lambda other, _p=Point2((60.5, 50.5)): _p.distance_to(
        other if isinstance(other, Point2) else other.position
    )
    focus = select_squad_focus_target([rim, core, buddy], ready)
    assert focus is rim


def test_six_lings_crush_single_roach_without_fleeing():
    lings = [
        _ling(tag=i, x=50.0 + 0.2 * i, y=50.0, real_speed=5.82) for i in range(1, 7)
    ]
    roach = _roach(tag=99, x=53.0, y=50.0)
    assert has_crushing_melee_surround(lings, [roach])
    bot = _bot(lings, [roach])
    ctrl = StubCombatController()
    cmd = Command(command_type=CommandType.ATTACK, target_pos=Point2((100.0, 100.0)))
    ctrl.apply(bot, cmd)
    assert ctrl._fight_committed is True
    assert ctrl._focus_tag == 99
    for ling in lings:
        ling.attack.assert_called_with(roach)
        ling.attack.reset_mock()
        ling.move.reset_mock()

    # Advantage latch tries to peel — stay committed anyway.
    ctrl._fragile_disengaging = True
    ctrl._disengaging = True
    ctrl.apply(bot, cmd)
    assert ctrl._fight_committed is True
    assert any(ling.attack.call_args == ((roach,),) for ling in lings)

    # Leaving the engage bubble must not clear the commit (no attack/flee loop).
    for ling in lings:
        ling.position = Point2((30.0, 50.0))
        ling.distance_to = lambda other, _p=Point2((30.0, 50.0)): _p.distance_to(
            other if isinstance(other, Point2) else other.position
        )
        ling.attack.reset_mock()
        ling.move.reset_mock()
    ctrl.apply(bot, cmd)
    assert ctrl._fight_committed is True
    assert ctrl._focus_tag == 99
    assert any(ling.attack.call_args == ((roach,),) for ling in lings)
