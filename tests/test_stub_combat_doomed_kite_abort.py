"""Abort mid-map underdog kite → crush hold + rally home (no idle dance)."""

from types import SimpleNamespace
from unittest.mock import MagicMock

from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2

from src.agent.commands import Command, CommandType
from src.runtime.stub_combat_controller import StubCombatController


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


def _adept(*, tag: int, x: float, y: float):
    u = MagicMock()
    u.tag = tag
    u.type_id = UnitTypeId.ADEPT
    u.is_structure = False
    u.is_worker = False
    u.position = Point2((x, y))
    u.health = 70.0
    u.health_max = 70.0
    u.shield = 70.0
    u.shield_max = 70.0
    u.ground_dps = 6.74
    u.ground_range = 4.0
    u.air_dps = 0.0
    u.is_flying = False
    u.armor = 1.0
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


def test_heavily_outmatched_lings_abort_kite_and_crush():
    """
    8 Lings vs 8 Adepts mid-map: do not idle/disengage forever — latch crush
    and walk home so the teacher can switch to Roaches.
    """
    from src.runtime.stub_combat_controller import _DOOMED_KITE_FRAMES

    home = Point2((10.0, 50.0))
    # Spread slightly so tip engage gate also fails (not one clustered ball).
    lings = [_ling(tag=i, x=55.0 + 0.4 * i, y=50.0) for i in range(1, 9)]
    adepts = [_adept(tag=100 + i, x=62.0 + 0.3 * i, y=50.0) for i in range(8)]
    bot = _bot(lings, adepts, home=home)
    ctrl = StubCombatController()
    ctrl._attack_peak_ready = 8
    cmd = Command(command_type=CommandType.ATTACK, target_pos=Point2((100.0, 50.0)))
    # Sustained refuse+underdog — one frame must not crush (advantage latch).
    for _ in range(_DOOMED_KITE_FRAMES):
        ctrl.apply(bot, cmd)

    assert ctrl.army_crushed is True
    assert ctrl._holding_for_wave is True
    assert all(not ling.attack.called for ling in lings)
    assert any(ling.move.called for ling in lings)
    for ling in lings:
        if ling.move.called:
            dest = ling.move.call_args[0][0]
            assert float(Point2((dest.x, dest.y)).distance_to(home)) < 1.0


def test_favored_fight_still_commits():
    """Many Lings vs one Adept must still attack — abort only when outmatched."""
    home = Point2((10.0, 50.0))
    lings = [_ling(tag=i, x=50.0 + 0.2 * i, y=50.0) for i in range(1, 17)]
    adept = _adept(tag=99, x=55.0, y=50.0)
    bot = _bot(lings, [adept], home=home)
    ctrl = StubCombatController()
    ctrl._attack_peak_ready = 16
    cmd = Command(command_type=CommandType.ATTACK, target_pos=Point2((100.0, 50.0)))
    ctrl.apply(bot, cmd)

    assert ctrl.army_crushed is False
    assert any(ling.attack.called for ling in lings)


def test_heavily_outmatched_without_commit_aborts_home():
    """Regression: keep the outmatched+no-commit abort (iter1 no-advantage was too broad)."""
    from src.runtime.stub_combat_controller import _DOOMED_KITE_FRAMES

    home = Point2((10.0, 50.0))
    lings = [_ling(tag=i, x=55.0 + 0.4 * i, y=50.0) for i in range(1, 9)]
    adepts = [_adept(tag=100 + i, x=62.0 + 0.3 * i, y=50.0) for i in range(8)]
    bot = _bot(lings, adepts, home=home)
    ctrl = StubCombatController()
    ctrl._attack_peak_ready = 8
    cmd = Command(command_type=CommandType.ATTACK, target_pos=Point2((100.0, 50.0)))
    for _ in range(_DOOMED_KITE_FRAMES):
        ctrl.apply(bot, cmd)

    assert ctrl.army_crushed is True
    assert any(ling.move.called for ling in lings)
