"""Squad focus fire + pack cohesion for StubCombatController."""

from types import SimpleNamespace
from unittest.mock import MagicMock

from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2

from src.agent.commands import Command, CommandType
from src.runtime.stub_combat_controller import (
    StubCombatController,
    enough_army_to_engage,
    enemy_neighbor_count,
    front_pack_anchor,
    is_screened_by_peers,
    local_enemy_combatants,
    prefer_baneling_target,
    required_wave_size,
    select_local_acquire_target,
    select_objective_focus,
    select_squad_focus_target,
    unit_needs_regroup,
    wave_rebuild_ready,
)


def _ling(
    *,
    tag: int,
    x: float,
    y: float,
    ground_range: float = 0.1,
    ground_dps: float = 7.14,
):
    u = MagicMock()
    u.tag = tag
    u.type_id = UnitTypeId.ZERGLING
    u.is_structure = False
    u.is_worker = False
    u.position = Point2((x, y))
    u.health = 35.0
    u.health_max = 35.0
    u.shield = 0.0
    u.ground_dps = ground_dps
    u.ground_range = ground_range
    u.armor = 0.0
    u.armor_upgrade_level = 0
    u.bonus_damage = None
    u.attack = MagicMock(return_value="atk")
    u.move = MagicMock(return_value="move")
    u.distance_to = lambda other, _p=Point2((x, y)): _p.distance_to(
        other if isinstance(other, Point2) else other.position
    )
    return u


def _enemy(
    *,
    tag: int,
    type_id,
    x: float,
    y: float,
    health: float = 45.0,
    structure: bool = False,
    ground_range: float = 5.0,
    ground_dps: float = 6.97,
):
    u = MagicMock()
    u.tag = tag
    u.type_id = type_id
    u.is_structure = structure
    u.is_worker = False
    u.position = Point2((x, y))
    u.health = health
    u.health_max = health
    u.shield = 0.0
    u.ground_dps = ground_dps
    u.ground_range = ground_range
    u.armor = 0.0
    u.armor_upgrade_level = 0
    u.bonus_damage = None
    u.distance_to = lambda other, _p=Point2((x, y)): _p.distance_to(
        other if isinstance(other, Point2) else other.position
    )
    return u


def _bot(units, enemies, home=Point2((10.0, 10.0))):
    th = SimpleNamespace(position=home)
    townhalls = MagicMock()
    townhalls.exists = True
    townhalls.first = th
    return SimpleNamespace(
        units=units,
        enemy_units=enemies,
        enemy_structures=[],
        townhalls=townhalls,
        start_location=home,
        has_creep=lambda p: True,
        do=MagicMock(),
    )


def test_melee_prefers_marine_over_hellion_screened_behind():
    """Hellion behind Marauder/Marines must not be the dive target."""
    ready = [_ling(tag=i, x=50.0 + 0.15 * i, y=50.0) for i in range(1, 13)]
    marauder = _enemy(
        tag=10, type_id=UnitTypeId.MARAUDER, x=58.0, y=50.0, health=125.0
    )
    marine_a = _enemy(tag=11, type_id=UnitTypeId.MARINE, x=58.5, y=48.5)
    marine_b = _enemy(tag=12, type_id=UnitTypeId.MARINE, x=58.5, y=51.5)
    hellion = _enemy(
        tag=13, type_id=UnitTypeId.HELLION, x=64.0, y=50.0, health=90.0
    )
    peers = [marauder, marine_a, marine_b, hellion]
    anchor = Point2((52.0, 50.0))
    assert is_screened_by_peers(hellion, peers, anchor)
    assert not is_screened_by_peers(marauder, peers, anchor)
    focus = select_squad_focus_target(peers, ready)
    assert focus is not hellion
    assert focus in (marauder, marine_a, marine_b)


def test_two_lings_do_not_open_vs_bio_ball():
    lings = [_ling(tag=i, x=55.0 + 0.2 * i, y=50.0) for i in range(1, 3)]
    bio = [
        _enemy(tag=10, type_id=UnitTypeId.MARAUDER, x=60.0, y=50.0, health=125.0),
        _enemy(tag=11, type_id=UnitTypeId.MARINE, x=61.0, y=49.0),
        _enemy(tag=12, type_id=UnitTypeId.MARINE, x=61.0, y=51.0),
        _enemy(tag=13, type_id=UnitTypeId.HELLION, x=62.0, y=50.0, health=90.0),
    ]
    assert enough_army_to_engage(lings, bio, toward=Point2((60.0, 50.0))) is False
    bot = _bot(lings, bio)
    ctrl = StubCombatController()
    cmd = Command(command_type=CommandType.ATTACK, target_pos=Point2((100.0, 100.0)))
    ctrl.apply(bot, cmd)
    assert all(not ling.attack.called for ling in lings)
    assert any(ling.move.called for ling in lings)


def test_required_wave_scales_with_enemy_count():
    assert required_wave_size(0) == 12
    assert required_wave_size(1) == 12
    assert required_wave_size(8) == 16
    assert required_wave_size(30) == 40  # capped


def test_wave_rebuild_waits_for_power_not_just_headcount():
    weak = [_ling(tag=i, x=10.0 + 0.2 * i, y=50.0) for i in range(16)]
    # Remembered bio ball power higher than 16 fresh lings can cover at 1.35×.
    assert wave_rebuild_ready(weak, threat_count=8, threat_power=50_000.0) is False
    assert wave_rebuild_ready(weak, threat_count=8, threat_power=1.0) is True


def test_after_failed_wave_holds_home_until_rebuild():
    """Survivors / newborns must not trickle back in after a wiped attack."""
    home = Point2((10.0, 50.0))
    survivors = [_ling(tag=i, x=40.0 + 0.2 * i, y=50.0) for i in range(1, 5)]
    marine = _enemy(tag=99, type_id=UnitTypeId.MARINE, x=70.0, y=50.0)
    bot = _bot(survivors, [marine], home=home)
    ctrl = StubCombatController()
    ctrl._holding_for_wave = True
    ctrl._wave_threat_count = 1
    ctrl._wave_threat_power = 1.0
    cmd = Command(command_type=CommandType.ATTACK, target_pos=Point2((100.0, 100.0)))
    ctrl.apply(bot, cmd)

    assert ctrl._holding_for_wave is True
    assert all(not ling.attack.called for ling in survivors)
    for ling in survivors:
        assert ling.move.called
        dest = ling.move.call_args[0][0]
        assert float(Point2((dest.x, dest.y)).distance_to(home)) < 1.0

    # Rebuild to a full wave → release and march.
    wave = [_ling(tag=100 + i, x=12.0 + 0.2 * i, y=50.0) for i in range(12)]
    bot.units = wave
    for ling in wave:
        ling.attack.reset_mock()
        ling.move.reset_mock()
    ctrl.apply(bot, cmd)
    assert ctrl._holding_for_wave is False
    assert any(ling.attack.called for ling in wave)


def test_wave_hold_releases_when_only_buildings_visible():
    """Do not park a large army at home when the enemy army is gone — siege."""
    home = Point2((10.0, 50.0))
    army = [_ling(tag=i, x=12.0 + 0.2 * i, y=50.0) for i in range(20)]
    hatch = _enemy(
        tag=99,
        type_id=UnitTypeId.HATCHERY,
        x=90.0,
        y=50.0,
        health=1500.0,
        structure=True,
        ground_range=0.0,
        ground_dps=0.0,
    )
    bot = _bot(army, [hatch], home=home)
    bot.enemy_structures = [hatch]
    ctrl = StubCombatController()
    ctrl._holding_for_wave = True
    ctrl._wave_threat_count = 20
    ctrl._wave_threat_power = 50_000.0  # would never clear via power alone
    cmd = Command(command_type=CommandType.ATTACK, target_pos=Point2((100.0, 100.0)))
    ctrl.apply(bot, cmd)

    assert ctrl._holding_for_wave is False
    assert any(ling.attack.called for ling in army)
    for ling in army:
        if ling.attack.called:
            assert ling.attack.call_args[0][0] is hatch


def test_focus_death_vs_buildings_keeps_sieging():
    """Killing the sticky focus must not start a home hold when only buildings remain."""
    home = Point2((10.0, 50.0))
    army = [_ling(tag=i, x=80.0 + 0.15 * i, y=50.0) for i in range(16)]
    hatch = _enemy(
        tag=200,
        type_id=UnitTypeId.HATCHERY,
        x=95.0,
        y=50.0,
        health=1500.0,
        structure=True,
        ground_range=0.0,
        ground_dps=0.0,
    )
    bot = _bot(army, [hatch], home=home)
    bot.enemy_structures = [hatch]
    ctrl = StubCombatController()
    ctrl._fight_committed = True
    ctrl._focus_tag = 199  # previous marine — gone
    ctrl._holding_for_wave = False
    cmd = Command(command_type=CommandType.ATTACK, target_pos=Point2((100.0, 100.0)))
    ctrl.apply(bot, cmd)

    assert ctrl._holding_for_wave is False
    assert any(ling.attack.called for ling in army)


def test_after_failed_wave_waits_longer_vs_larger_enemy():
    """8 visible bio → need ~16 lings; 12 is not enough to leave home."""
    home = Point2((10.0, 50.0))
    bio = [
        _enemy(tag=50 + i, type_id=UnitTypeId.MARINE, x=70.0 + 0.3 * i, y=50.0)
        for i in range(8)
    ]
    for m in bio:
        m.health = 45.0
        m.health_max = 45.0
        m.shield = 0.0
        m.ground_dps = 6.97
        m.ground_range = 5.0
        m.armor = 0.0
        m.armor_upgrade_level = 0
        m.bonus_damage = None
        m.real_speed = 3.15

    twelve = [_ling(tag=i, x=12.0 + 0.2 * i, y=50.0) for i in range(12)]
    for ling in twelve:
        ling.shield = 0.0
        ling.ground_dps = 7.14
        ling.ground_range = 0.1
        ling.armor = 0.0
        ling.armor_upgrade_level = 0
        ling.bonus_damage = None
        ling.real_speed = 5.82

    bot = _bot(twelve, bio, home=home)
    ctrl = StubCombatController()
    ctrl._begin_wave_hold(bio)
    assert ctrl._wave_threat_count == 8
    assert required_wave_size(8) == 16
    cmd = Command(command_type=CommandType.ATTACK, target_pos=Point2((100.0, 100.0)))
    ctrl.apply(bot, cmd)
    assert ctrl._holding_for_wave is True
    assert all(not ling.attack.called for ling in twelve)

    sixteen = [
        _ling(tag=200 + i, x=12.0 + 0.2 * i, y=50.0) for i in range(16)
    ]
    for ling in sixteen:
        ling.shield = 0.0
        ling.ground_dps = 7.14
        ling.ground_range = 0.1
        ling.armor = 0.0
        ling.armor_upgrade_level = 0
        ling.bonus_damage = None
        ling.real_speed = 5.82
    bot.units = sixteen
    ctrl.apply(bot, cmd)
    assert ctrl._holding_for_wave is False
    assert any(ling.attack.called for ling in sixteen)


def test_melee_prefers_near_face_over_far_isolated():
    """Hit the near rim first — do not path past a ball to a far isolated unit."""
    ready = [_ling(tag=i, x=50.0 + 0.2 * i, y=50.0) for i in range(1, 5)]
    clump = [
        _enemy(tag=10, type_id=UnitTypeId.MARINE, x=58.0, y=50.0),
        _enemy(tag=11, type_id=UnitTypeId.MARINE, x=58.5, y=50.0),
        _enemy(tag=12, type_id=UnitTypeId.MARINE, x=59.0, y=50.0),
    ]
    isolated = _enemy(tag=13, type_id=UnitTypeId.MARINE, x=70.0, y=50.0)
    focus = select_squad_focus_target([*clump, isolated], ready)
    assert focus in clump
    assert focus is not isolated
    assert enemy_neighbor_count(clump[0], [*clump, isolated]) >= 2


def test_ranged_prefers_lowest_hp_for_focus_fire():
    # Hydra-like ranged pack.
    ready = [
        _ling(tag=i, x=50.0 + 0.2 * i, y=50.0, ground_range=5.0, ground_dps=12.0)
        for i in range(1, 4)
    ]
    full = _enemy(tag=10, type_id=UnitTypeId.MARINE, x=55.0, y=50.0, health=45.0)
    weak = _enemy(tag=11, type_id=UnitTypeId.MARINE, x=56.0, y=50.0, health=10.0)
    focus = select_squad_focus_target([full, weak], ready)
    assert focus is weak


def test_sticky_focus_keeps_same_tag_while_alive():
    ready = [_ling(tag=i, x=50.0 + 0.2 * i, y=50.0) for i in range(1, 5)]
    # Near-face sticky must hold even when a juicier peer appears beside it.
    a = _enemy(tag=10, type_id=UnitTypeId.MARINE, x=55.0, y=50.0, health=40.0)
    b = _enemy(tag=11, type_id=UnitTypeId.MARINE, x=56.0, y=52.0, health=5.0)
    stuck = select_squad_focus_target([a, b], ready, sticky_tag=10)
    assert stuck is a


def test_sticky_screened_hellion_is_dropped():
    ready = [_ling(tag=i, x=50.0 + 0.15 * i, y=50.0) for i in range(1, 9)]
    marine = _enemy(tag=10, type_id=UnitTypeId.MARINE, x=58.0, y=50.0)
    hellion = _enemy(tag=11, type_id=UnitTypeId.HELLION, x=64.0, y=50.0)
    focus = select_squad_focus_target(
        [marine, hellion], ready, sticky_tag=11
    )
    assert focus is marine


def test_pack_attacks_same_focus_not_nearest_per_unit():
    """Whole pack hard-targets the shared focus, not each unit's nearest foe."""
    pack = [_ling(tag=i, x=50.0 + 0.3 * i, y=50.0) for i in range(1, 9)]
    marine_a = _enemy(tag=100, type_id=UnitTypeId.MARINE, x=50.0, y=80.0, health=20.0)
    marine_b = _enemy(tag=101, type_id=UnitTypeId.MARINE, x=70.0, y=80.0, health=45.0)
    buddy = _enemy(tag=102, type_id=UnitTypeId.MARINE, x=70.5, y=80.0, health=45.0)

    bot = _bot(pack, [marine_a, marine_b, buddy])
    ctrl = StubCombatController()
    cmd = Command(command_type=CommandType.ATTACK, target_pos=Point2((100.0, 100.0)))
    ctrl.apply(bot, cmd)

    assert ctrl._focus_tag == 100
    for u in pack:
        u.attack.assert_called_once_with(marine_a)
        u.move.assert_not_called()


def test_approach_march_pulls_stragglers_to_the_tip():
    """Rear newborns catch the tip; the vanguard keeps pushing."""
    front = [_ling(tag=i, x=60.0 + 0.2 * i, y=50.0) for i in range(1, 9)]
    rear = [_ling(tag=20 + i, x=20.0 + 0.2 * i, y=50.0) for i in range(4)]
    marine = _enemy(tag=7, type_id=UnitTypeId.MARINE, x=100.0, y=50.0)

    bot = _bot(front + rear, [marine])
    ctrl = StubCombatController()
    cmd = Command(command_type=CommandType.ATTACK, target_pos=Point2((120.0, 50.0)))
    ctrl.apply(bot, cmd)

    for u in front:
        u.attack.assert_called_once_with(marine)
        u.move.assert_not_called()
    assert any(u.move.called for u in rear)


def test_front_anchor_ignores_rear_stragglers():
    toward = Point2((100.0, 50.0))
    front = [_ling(tag=i, x=60.0 + i, y=50.0) for i in range(1, 5)]
    rear = [_ling(tag=20, x=10.0, y=50.0)]
    anchor = front_pack_anchor(front + rear, toward)
    assert anchor is not None
    # Anchor should sit with the tip, not halfway back to the straggler.
    assert anchor.x > 55.0


def test_only_rear_units_need_regroup():
    toward = Point2((100.0, 50.0))
    tip = _ling(tag=1, x=70.0, y=50.0)
    mid = _ling(tag=2, x=65.0, y=50.0)
    rear = _ling(tag=3, x=40.0, y=50.0)
    anchor = front_pack_anchor([tip, mid, rear], toward)
    assert unit_needs_regroup(tip, anchor, toward=toward) is False
    assert unit_needs_regroup(rear, anchor, toward=toward) is True


def test_rear_straggler_regroups_in_local_fight():
    """In a local fight, late units catch up to the front tip; tip keeps attacking."""
    pack = [_ling(tag=i, x=50.0 + 0.2 * i, y=50.0) for i in range(1, 10)]
    straggler = _ling(tag=99, x=25.0, y=50.0)
    # Weak local marine so fight-power commits; within engage radius of pack.
    marine = _enemy(
        tag=7,
        type_id=UnitTypeId.MARINE,
        x=55.0,
        y=50.0,
        health=10.0,
        ground_dps=1.0,
    )

    bot = _bot(pack + [straggler], [marine])
    ctrl = StubCombatController()
    cmd = Command(command_type=CommandType.ATTACK, target_pos=Point2((100.0, 100.0)))
    ctrl.apply(bot, cmd)

    straggler.move.assert_called()
    straggler.attack.assert_not_called()
    for u in pack:
        u.attack.assert_called_once_with(marine)
        u.move.assert_not_called()


def test_collapsed_wave_latches_hold_and_army_crushed():
    """Losing most of a 20-ling ball must rally home — no trickle re-engage."""
    home = Point2((10.0, 50.0))
    survivors = [_ling(tag=i, x=40.0 + 0.2 * i, y=50.0) for i in range(1, 6)]
    marine = _enemy(tag=99, type_id=UnitTypeId.MARINE, x=70.0, y=50.0)
    bot = _bot(survivors, [marine], home=home)
    ctrl = StubCombatController()
    ctrl._attack_peak_ready = 20
    cmd = Command(command_type=CommandType.ATTACK, target_pos=Point2((100.0, 100.0)))
    ctrl.apply(bot, cmd)

    assert ctrl._holding_for_wave is True
    assert ctrl.army_crushed is True
    assert all(not ling.attack.called for ling in survivors)
    for ling in survivors:
        assert ling.move.called


def test_timing_wave_tip_leftovers_rally_home():
    """After a 6-ling timing push, 2 survivors must not keep diving."""
    home = Point2((10.0, 50.0))
    survivors = [
        _ling(tag=1, x=70.0, y=50.0),
        _ling(tag=2, x=70.5, y=50.0),
    ]
    bio = [
        _enemy(tag=50 + i, type_id=UnitTypeId.MARINE, x=75.0 + 0.3 * i, y=50.0)
        for i in range(6)
    ]
    bot = _bot(survivors, bio, home=home)
    ctrl = StubCombatController()
    ctrl._attack_peak_ready = 6
    ctrl._fight_committed = True
    ctrl._focus_tag = 50
    cmd = Command(command_type=CommandType.ATTACK, target_pos=Point2((100.0, 100.0)))
    ctrl.apply(bot, cmd)

    assert ctrl._holding_for_wave is True
    assert ctrl.army_crushed is True
    assert ctrl._fight_committed is False
    assert all(not ling.attack.called for ling in survivors)
    for ling in survivors:
        assert ling.move.called
        dest = ling.move.call_args[0][0]
        assert float(Point2((dest.x, dest.y)).distance_to(home)) < 1.0


def test_timing_wave_of_six_commits_through_screen():
    """Opening 6-ling pack must engage army — not peel home on first contact."""
    home = Point2((10.0, 50.0))
    lings = [
        _ling(tag=i + 1, x=70.0 + 0.2 * i, y=50.0) for i in range(6)
    ]
    # Marines count as local combatants (Zealots are skipped for ling runbys).
    screen = [
        _enemy(
            tag=50 + i,
            type_id=UnitTypeId.MARINE,
            x=78.0 + 0.3 * i,
            y=50.0,
            health=45.0,
            ground_range=5.0,
            ground_dps=6.97,
        )
        for i in range(3)
    ]
    bot = _bot(lings, screen, home=home)
    ctrl = StubCombatController()
    ctrl._attack_peak_ready = 6
    cmd = Command(command_type=CommandType.ATTACK, target_pos=Point2((100.0, 100.0)))
    ctrl.apply(bot, cmd)

    assert ctrl._holding_for_wave is False
    assert any(ling.attack.called for ling in lings)
    assert all(
        not (
            ling.move.called
            and float(
                Point2(
                    (
                        ling.move.call_args[0][0].x,
                        ling.move.call_args[0][0].y,
                    )
                ).distance_to(home)
            )
            < 1.0
        )
        for ling in lings
        if ling.move.called and not ling.attack.called
    )


def test_newborn_two_ling_pack_does_not_dribble_into_army():
    """After the timing left, 2 fresh morphs must not tip-dive the army alone."""
    home = Point2((10.0, 50.0))
    newborns = [
        _ling(tag=1, x=12.0, y=50.0),
        _ling(tag=2, x=12.5, y=50.0),
    ]
    bio = [
        _enemy(tag=50 + i, type_id=UnitTypeId.MARINE, x=75.0 + 0.3 * i, y=50.0)
        for i in range(6)
    ]
    bot = _bot(newborns, bio, home=home)
    ctrl = StubCombatController()
    # Wave already peaked and left; these two just finished morphing at home.
    ctrl._attack_peak_ready = 8
    ctrl._fight_committed = False
    cmd = Command(command_type=CommandType.ATTACK, target_pos=Point2((100.0, 100.0)))
    ctrl.apply(bot, cmd)

    assert all(not ling.attack.called for ling in newborns)
    for ling in newborns:
        assert ling.move.called
        dest = ling.move.call_args[0][0]
        assert float(Point2((dest.x, dest.y)).distance_to(home)) < 1.0
    assert ctrl._holding_for_wave is True


def test_wave_hold_forward_army_sieges_when_combat_gone():
    """Forward rebound army must finish the base — not walk home for a rally."""
    home = Point2((10.0, 50.0))
    army = [_ling(tag=i, x=88.0 + 0.15 * i, y=50.0) for i in range(20)]
    hatch = _enemy(
        tag=99,
        type_id=UnitTypeId.HATCHERY,
        x=95.0,
        y=50.0,
        health=1500.0,
        structure=True,
        ground_range=0.0,
        ground_dps=0.0,
    )
    bot = _bot(army, [hatch], home=home)
    bot.enemy_structures = [hatch]
    ctrl = StubCombatController()
    ctrl._holding_for_wave = True
    ctrl._wave_threat_count = 20
    ctrl._wave_threat_power = 50_000.0
    cmd = Command(command_type=CommandType.ATTACK, target_pos=Point2((100.0, 100.0)))
    ctrl.apply(bot, cmd)

    assert ctrl._holding_for_wave is False
    assert ctrl._wave_threat_count == 0
    assert any(ling.attack.called for ling in army)
    for ling in army:
        if ling.attack.called:
            assert ling.attack.call_args[0][0] is hatch


def test_wave_threat_decays_when_enemies_die():
    """Live refresh must shrink remembered threat; dead units leave the snapshot."""
    home = Point2((10.0, 50.0))
    # Below rebuild floor so the hold stays while we assert the decayed snapshot.
    army = [_ling(tag=i, x=12.0 + 0.2 * i, y=50.0) for i in range(8)]
    marine = _enemy(tag=99, type_id=UnitTypeId.MARINE, x=70.0, y=50.0)
    bot = _bot(army, [marine], home=home)
    ctrl = StubCombatController()
    ctrl._holding_for_wave = True
    ctrl._wave_threat_count = 20
    ctrl._wave_threat_power = 50_000.0
    cmd = Command(command_type=CommandType.ATTACK, target_pos=Point2((100.0, 100.0)))
    ctrl.apply(bot, cmd)

    assert ctrl._wave_threat_count == 1
    assert ctrl._wave_threat_power < 50_000.0
    assert ctrl._holding_for_wave is True


def test_baneling_prefers_marine_over_building():
    bane = MagicMock()
    bane.position = Point2((50.0, 50.0))
    bane.type_id = UnitTypeId.BANELING
    marine = _enemy(tag=1, type_id=UnitTypeId.MARINE, x=55.0, y=50.0)
    cc = _enemy(
        tag=2,
        type_id=UnitTypeId.COMMANDCENTER,
        x=52.0,
        y=50.0,
        health=1500.0,
        structure=True,
        ground_range=0.0,
        ground_dps=0.0,
    )
    picked = prefer_baneling_target([cc, marine], bane, fallback=cc)
    assert picked is marine


def test_baneling_prefers_hellion_then_scv_over_cc():
    """L47: Hellion/Hellbat before SCV; both before the townhall."""
    bane = MagicMock()
    bane.position = Point2((50.0, 50.0))
    bane.type_id = UnitTypeId.BANELING
    hellion = _enemy(tag=1, type_id=UnitTypeId.HELLION, x=60.0, y=50.0)
    hellbat = _enemy(tag=2, type_id=UnitTypeId.HELLIONTANK, x=62.0, y=50.0)
    scv = _enemy(tag=3, type_id=UnitTypeId.SCV, x=54.0, y=50.0)
    scv.is_worker = True
    cc = _enemy(
        tag=4,
        type_id=UnitTypeId.COMMANDCENTER,
        x=52.0,
        y=50.0,
        health=1500.0,
        structure=True,
        ground_range=0.0,
        ground_dps=0.0,
    )
    picked = prefer_baneling_target(
        [cc, scv, hellion, hellbat], bane, fallback=cc
    )
    assert picked in (hellion, hellbat)
    picked_workers = prefer_baneling_target([cc, scv], bane, fallback=cc)
    assert picked_workers is scv


def test_baneling_local_acquire_hits_scv():
    """L47: Baneling bump-acquire must include SCVs (not skip as workers)."""
    bane = MagicMock()
    bane.tag = 1
    bane.position = Point2((50.0, 50.0))
    bane.type_id = UnitTypeId.BANELING
    bane.ground_range = 0.25
    bane.distance_to = lambda other, _p=Point2((50.0, 50.0)): _p.distance_to(
        other if isinstance(other, Point2) else other.position
    )
    scv = _enemy(tag=3, type_id=UnitTypeId.SCV, x=51.0, y=50.0, health=45.0)
    scv.is_worker = True
    cc = _enemy(
        tag=4,
        type_id=UnitTypeId.COMMANDCENTER,
        x=52.0,
        y=50.0,
        health=1500.0,
        structure=True,
        ground_range=0.0,
        ground_dps=0.0,
    )
    local = select_local_acquire_target(bane, [scv, cc], assigned=cc)
    assert local is scv


def test_speed_lings_prefer_workers_over_zealots():
    """Timing rush: run by Zealots and kill the mineral line."""
    pack = [_ling(tag=i, x=50.0 + 0.2 * i, y=50.0) for i in range(1, 9)]
    zealot = _enemy(tag=10, type_id=UnitTypeId.ZEALOT, x=58.0, y=50.0, health=150.0)
    probe = _enemy(tag=11, type_id=UnitTypeId.PROBE, x=70.0, y=50.0, health=40.0)
    probe.is_worker = True
    focus = select_objective_focus(
        [zealot, probe], pack, home=Point2((10.0, 50.0))
    )
    assert focus is probe
    local = local_enemy_combatants([zealot, probe], pack)
    assert zealot not in local


def test_speed_lings_prefer_workers_over_townhall_without_zealot():
    """No Zealot screen: still kill probes instead of sieging the Nexus."""
    pack = [_ling(tag=i, x=50.0 + 0.2 * i, y=50.0) for i in range(1, 9)]
    nexus = _enemy(
        tag=10,
        type_id=UnitTypeId.NEXUS,
        x=65.0,
        y=50.0,
        health=1000.0,
        structure=True,
        ground_range=0.0,
        ground_dps=0.0,
    )
    probe = _enemy(tag=11, type_id=UnitTypeId.PROBE, x=70.0, y=50.0, health=40.0)
    probe.is_worker = True
    focus = select_objective_focus(
        [nexus, probe], pack, home=Point2((10.0, 50.0))
    )
    assert focus is probe


def test_lings_do_not_local_acquire_zealots():
    ling = _ling(tag=1, x=50.0, y=50.0)
    zealot = _enemy(tag=10, type_id=UnitTypeId.ZEALOT, x=52.0, y=50.0, health=150.0)
    assert select_local_acquire_target(ling, [zealot]) is None


def test_ling_pack_attacks_probes_not_zealot_screen():
    pack = [_ling(tag=i, x=50.0 + 0.2 * i, y=50.0) for i in range(1, 9)]
    zealot = _enemy(tag=10, type_id=UnitTypeId.ZEALOT, x=58.0, y=50.0, health=150.0)
    probes = [
        _enemy(tag=20 + i, type_id=UnitTypeId.PROBE, x=72.0 + 0.3 * i, y=50.0)
        for i in range(4)
    ]
    for p in probes:
        p.is_worker = True
    bot = _bot(pack, [zealot] + probes)
    ctrl = StubCombatController()
    cmd = Command(command_type=CommandType.ATTACK, target_pos=Point2((100.0, 50.0)))
    ctrl.apply(bot, cmd)
    assert all(not u.attack.called or u.attack.call_args[0][0] is not zealot for u in pack)
    assert any(
        u.attack.called and u.attack.call_args[0][0] in probes for u in pack
    )
