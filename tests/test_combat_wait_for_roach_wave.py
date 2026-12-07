"""After ling → roach transition: tip Lings rally home until the Roach attack."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2

from src.agent.commands import Command, CommandType
from src.runtime.mining_controller import NoOpMiningController
from src.runtime.stub_combat_controller import StubCombatController
from src.teacher.executor import TeacherExecutor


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


def _roach(*, tag: int, x: float, y: float):
    u = MagicMock()
    u.tag = tag
    u.type_id = UnitTypeId.ROACH
    u.is_structure = False
    u.is_worker = False
    u.position = Point2((x, y))
    u.health = 145.0
    u.health_max = 145.0
    u.shield = 0.0
    u.ground_dps = 11.2
    u.ground_range = 4.0
    u.air_dps = 0.0
    u.is_flying = False
    u.armor = 1.0
    u.armor_upgrade_level = 0
    u.bonus_damage = None
    u.weapon_cooldown = 0.0
    u.real_speed = 3.15
    u.attack = MagicMock(return_value="atk")
    u.move = MagicMock(return_value="move")
    u.distance_to = lambda other, _p=Point2((x, y)): _p.distance_to(
        other if isinstance(other, Point2) else other.position
    )
    return u


def _marine(*, tag: int, x: float, y: float):
    u = MagicMock()
    u.tag = tag
    u.type_id = UnitTypeId.MARINE
    u.is_structure = False
    u.is_worker = False
    u.position = Point2((x, y))
    u.health = 45.0
    u.health_max = 45.0
    u.shield = 0.0
    u.ground_dps = 6.97
    u.ground_range = 5.0
    u.air_dps = 0.0
    u.is_flying = False
    u.armor = 0.0
    u.armor_upgrade_level = 0
    u.bonus_damage = None
    u.distance_to = lambda other, _p=Point2((x, y)): _p.distance_to(
        other if isinstance(other, Point2) else other.position
    )
    return u


def _bot(units, enemies, *, home=Point2((10.0, 50.0))):
    th = SimpleNamespace(position=home)
    townhalls = MagicMock()
    townhalls.exists = True
    townhalls.first = th
    townhalls.__iter__ = lambda self: iter([th])
    return SimpleNamespace(
        units=units,
        workers=[],
        enemy_units=enemies,
        enemy_structures=[],
        townhalls=townhalls,
        start_location=home,
        has_creep=lambda p: True,
        do=MagicMock(),
    )


def test_no_combat_command_rallies_tip_lings_home():
    """Waiting for Roach attack: leftover Lings must walk home, not feed."""
    home = Point2((10.0, 50.0))
    lings = [
        _ling(tag=1, x=70.0, y=50.0),
        _ling(tag=2, x=71.0, y=50.0),
    ]
    marine = _marine(tag=9, x=75.0, y=50.0)
    bot = _bot(lings, [marine], home=home)
    ctrl = StubCombatController()
    ctrl._attack_peak_ready = 8
    ctrl._fight_committed = True
    ctrl._focus_tag = 9

    ctrl.apply(bot, None)

    assert ctrl._fight_committed is False
    assert ctrl._holding_for_wave is True
    assert all(not ling.attack.called for ling in lings)
    for ling in lings:
        assert ling.move.called
        dest = ling.move.call_args[0][0]
        assert float(Point2((dest.x, dest.y)).distance_to(home)) < 1.0


def test_executor_clears_stale_attack_between_ling_and_roach_wave():
    """Standing without ATTACK must clear sticky combat so Lings stop diving."""

    async def _run():
        home = Point2((10.0, 50.0))
        lings = [
            _ling(tag=1, x=70.0, y=50.0),
            _ling(tag=2, x=71.0, y=50.0),
        ]
        marine = _marine(tag=9, x=75.0, y=50.0)
        bot = _bot(lings, [marine], home=home)
        ex = TeacherExecutor(mining=NoOpMiningController())
        # Simulate prior ling-rush ATTACK still latched on the executor.
        ex._standing_combat = Command(
            command_type=CommandType.ATTACK,
            target_pos=Point2((100.0, 100.0)),
        )
        ex.combat._attack_peak_ready = 8
        ex.combat._fight_committed = True

        # Roach transition frame: mine only — attack goal not ready yet.
        mine = Command(command_type=CommandType.MINE, target_pos=home)
        await ex.apply(bot, macro=None, standing=[mine])

        assert ex._standing_combat is None
        assert all(not ling.attack.called for ling in lings)
        assert any(ling.move.called for ling in lings)

    import asyncio

    asyncio.run(_run())


def test_roach_wave_attacks_together_with_leftover_lings():
    """Once ATTACK is issued again, Roaches + leftover Lings commit jointly."""
    home = Point2((10.0, 50.0))
    lings = [
        _ling(tag=i, x=12.0 + 0.2 * i, y=50.0) for i in range(1, 4)
    ]
    roaches = [
        _roach(tag=10 + i, x=14.0 + 0.2 * i, y=50.0) for i in range(8)
    ]
    stalkers = [
        _marine(tag=90 + i, x=55.0 + 0.3 * i, y=50.0) for i in range(2)
    ]
    # Rename marine helpers used as stalker stand-ins — enough for engage.
    for s in stalkers:
        s.type_id = UnitTypeId.STALKER
        s.ground_dps = 9.7
        s.ground_range = 6.0
        s.health = 80.0
        s.health_max = 80.0
        s.shield = 80.0
        s.shield_max = 80.0

    bot = _bot(lings + roaches, stalkers, home=home)
    ctrl = StubCombatController()
    ctrl.army_crushed = True
    ctrl._holding_for_wave = False
    ctrl._attack_peak_ready = 8
    ctrl._wave_threat_power = 1.0  # weak memory — live pack is superior
    cmd = Command(command_type=CommandType.ATTACK, target_pos=Point2((100.0, 100.0)))
    ctrl.apply(bot, cmd)

    assert any(r.attack.called for r in roaches)
    assert any(ling.attack.called for ling in lings)


def test_crushed_wave_lings_never_attack_even_with_stale_attack_cmd():
    """
    After the timing wipe, leftover / newborn Lings must not tip-dive even if
    ling_rush still issues ATTACK (ZERGLING:6) for a frame — wait for Roaches.
    """
    home = Point2((10.0, 50.0))
    lings = [_ling(tag=i, x=12.0 + 0.2 * i, y=50.0) for i in range(1, 10)]
    marine = _marine(tag=9, x=80.0, y=50.0)
    bot = _bot(lings, [marine], home=home)
    ctrl = StubCombatController()
    ctrl.army_crushed = True
    ctrl._holding_for_wave = True
    ctrl._attack_peak_ready = 8
    ctrl._wave_threat_power = 500.0
    cmd = Command(command_type=CommandType.ATTACK, target_pos=Point2((100.0, 50.0)))
    ctrl.apply(bot, cmd)

    assert all(not ling.attack.called for ling in lings)
    assert any(ling.move.called for ling in lings)
    for ling in lings:
        if ling.move.called:
            dest = ling.move.call_args[0][0]
            assert float(Point2((dest.x, dest.y)).distance_to(home)) < 1.0


def test_crushed_wave_fog_does_not_release_ling_tips():
    """Empty threat snapshot after crush must not clear the hold for Lings."""
    home = Point2((10.0, 50.0))
    lings = [_ling(tag=i, x=12.0 + 0.2 * i, y=50.0) for i in range(1, 10)]
    bot = _bot(lings, [], home=home)  # fog / no visible army
    ctrl = StubCombatController()
    ctrl.army_crushed = True
    ctrl._holding_for_wave = True
    ctrl._attack_peak_ready = 8
    ctrl._wave_threat_count = 4
    ctrl._wave_threat_power = 400.0
    cmd = Command(command_type=CommandType.ATTACK, target_pos=Point2((100.0, 50.0)))
    ctrl.apply(bot, cmd)

    assert ctrl._holding_for_wave is True
    assert ctrl._all_in is False
    assert all(not ling.attack.called for ling in lings)


def test_crushed_wave_tip_roaches_do_not_dive_alone():
    """1–2 Roaches after the ling wipe must form up, not trickle across the map."""
    home = Point2((10.0, 50.0))
    tips = [
        _roach(tag=1, x=70.0, y=50.0),
        _roach(tag=2, x=71.0, y=50.0),
    ]
    stalkers = [
        _marine(tag=90, x=80.0, y=50.0),
        _marine(tag=91, x=81.0, y=50.0),
        _marine(tag=92, x=82.0, y=50.0),
    ]
    for s in stalkers:
        s.type_id = UnitTypeId.STALKER
        s.ground_dps = 9.7
        s.ground_range = 6.0
        s.health = 80.0
        s.health_max = 80.0
        s.shield = 80.0
        s.shield_max = 80.0

    bot = _bot(tips, stalkers, home=home)
    ctrl = StubCombatController()
    ctrl.army_crushed = True
    ctrl._wave_threat_power = 5000.0
    cmd = Command(command_type=CommandType.ATTACK, target_pos=Point2((100.0, 100.0)))
    ctrl.apply(bot, cmd)

    assert all(not r.attack.called for r in tips)
    assert any(r.move.called for r in tips)


def test_crushed_wave_waits_until_pack_is_clustered():
    """Spread rebound army must close up before attacking."""
    from src.runtime.stub_combat_controller import pack_is_clustered

    home = Point2((10.0, 50.0))
    # 8 Roaches but half still at home, half mid-map — not one ball.
    home_roaches = [_roach(tag=i, x=12.0 + 0.3 * i, y=50.0) for i in range(1, 5)]
    forward = [_roach(tag=10 + i, x=60.0 + 0.3 * i, y=50.0) for i in range(4)]
    army = home_roaches + forward
    assert pack_is_clustered(army) is False

    stalker = _marine(tag=90, x=70.0, y=50.0)
    stalker.type_id = UnitTypeId.STALKER
    stalker.ground_dps = 9.7
    stalker.ground_range = 6.0
    stalker.health = 80.0
    stalker.health_max = 80.0
    stalker.shield = 80.0
    stalker.shield_max = 80.0

    bot = _bot(army, [stalker], home=home)
    ctrl = StubCombatController()
    ctrl.army_crushed = True
    ctrl._wave_threat_power = 1.0
    cmd = Command(command_type=CommandType.ATTACK, target_pos=Point2((100.0, 100.0)))
    ctrl.apply(bot, cmd)

    assert all(not r.attack.called for r in army)
    assert any(r.move.called for r in army)
