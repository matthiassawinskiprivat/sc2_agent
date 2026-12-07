"""Tunneling Claws: burrow + fall back 5 behind lines instead of home creep."""

from types import SimpleNamespace
from unittest.mock import MagicMock

from sc2.ids.ability_id import AbilityId
from sc2.ids.unit_typeid import UnitTypeId
from sc2.ids.upgrade_id import UpgradeId
from sc2.position import Point2

from src.agent.commands import Command, CommandType
from src.runtime.stub_combat_controller import (
    REJOIN_HP_FRAC,
    RETREAT_HP_FRAC,
    StubCombatController,
    select_burrow_fallback_point,
)


class _FakeRoach:
    def __init__(
        self,
        *,
        tag: int,
        health: float,
        health_max: float = 145.0,
        x: float = 50.0,
        y: float = 50.0,
        burrowed: bool = False,
    ):
        self.tag = tag
        self.type_id = UnitTypeId.ROACHBURROWED if burrowed else UnitTypeId.ROACH
        self.is_burrowed = burrowed
        self.is_structure = False
        self.is_worker = False
        self.position = Point2((x, y))
        self.health = health
        self.health_max = health_max
        self.shield = 0.0
        self.ground_dps = 11.2
        self.ground_range = 4.0
        self.air_dps = 0.0
        self.is_flying = False
        self.armor = 1.0
        self.armor_upgrade_level = 0
        self.bonus_damage = None
        self.weapon_cooldown = 0.0
        self.real_speed = 3.15
        self.attack = MagicMock(return_value="atk")
        self.move = MagicMock(return_value="move")
        self.ability_calls = []

    def __call__(self, ability):
        self.ability_calls.append(ability)
        return ("ability", ability)


def _bot(units, *, home=Point2((10.0, 50.0)), enemies=None, upgrades=None):
    th = SimpleNamespace(position=home)
    townhalls = MagicMock()
    townhalls.exists = True
    townhalls.first = th
    townhalls.__iter__ = lambda self: iter([th])
    state = SimpleNamespace(upgrades=set(upgrades or ()))
    return SimpleNamespace(
        units=units,
        workers=[],
        enemy_units=enemies or [],
        enemy_structures=[],
        townhalls=townhalls,
        start_location=home,
        has_creep=lambda p: True,
        state=state,
        do=MagicMock(),
    )


def test_fallback_point_steps_from_unit_toward_home():
    home = Point2((10.0, 50.0))
    # Already behind the pack → keep stepping from current pos.
    pack = [
        SimpleNamespace(position=Point2((70.0, 50.0))),
        SimpleNamespace(position=Point2((72.0, 50.0))),
    ]
    here = Point2((50.0, 50.0))
    dest = select_burrow_fallback_point(
        here, pack, home=home, toward=Point2((100.0, 50.0))
    )
    assert dest.x < here.x
    assert abs(float(here.distance_to(dest)) - 5.0) < 0.15


def test_fallback_snaps_behind_pack_when_ahead():
    home = Point2((10.0, 50.0))
    pack = [
        SimpleNamespace(position=Point2((60.0, 50.0))),
        SimpleNamespace(position=Point2((62.0, 50.0))),
    ]
    # Ahead of the line (closer to enemy / farther from home).
    ahead = Point2((80.0, 50.0))
    dest = select_burrow_fallback_point(ahead, pack, home=home)
    assert dest.x < 61.0  # behind centroid (~61)


def test_low_hp_roach_burrows_instead_of_walking_home():
    home = Point2((10.0, 50.0))
    roach = _FakeRoach(tag=1, health=145.0 * RETREAT_HP_FRAC - 1.0, x=60.0, y=50.0)
    friends = [
        _FakeRoach(tag=2, health=145.0, x=58.0, y=50.0),
        _FakeRoach(tag=3, health=145.0, x=59.0, y=50.0),
    ]
    bot = _bot(
        [roach] + friends,
        home=home,
        upgrades={UpgradeId.TUNNELINGCLAWS, UpgradeId.BURROW},
    )
    ctrl = StubCombatController()
    cmd = Command(command_type=CommandType.ATTACK, target_pos=Point2((100.0, 50.0)))
    ctrl.apply(bot, cmd)

    assert 1 in ctrl._retreating_tags
    assert AbilityId.BURROWDOWN_ROACH in roach.ability_calls
    assert roach.move.called
    dest = roach.move.call_args[0][0]
    assert float(Point2((dest.x, dest.y)).distance_to(home)) > 20.0
    roach.attack.assert_not_called()


def test_burrowed_roach_keeps_falling_back_while_healing():
    """Each frame while burrowed+low steps another 5 toward home — until dead or healed."""
    home = Point2((10.0, 50.0))
    roach = _FakeRoach(
        tag=1,
        health=40.0,
        x=60.0,
        y=50.0,
        burrowed=True,
    )
    bot = _bot([roach], home=home, upgrades={UpgradeId.TUNNELINGCLAWS})
    ctrl = StubCombatController()
    ctrl._retreating_tags.add(1)
    cmd = Command(command_type=CommandType.ATTACK, target_pos=Point2((100.0, 50.0)))

    ctrl.apply(bot, cmd)
    first = roach.move.call_args[0][0]
    assert first.x < 60.0

    roach.position = Point2((float(first.x), float(first.y)))
    roach.move.reset_mock()
    ctrl.apply(bot, cmd)
    second = roach.move.call_args[0][0]
    assert second.x < first.x
    assert 1 in ctrl._retreating_tags


def test_burrowed_roach_unburrows_when_healed():
    home = Point2((10.0, 50.0))
    roach = _FakeRoach(
        tag=1,
        health=145.0 * REJOIN_HP_FRAC + 1.0,
        x=55.0,
        y=50.0,
        burrowed=True,
    )
    bot = _bot([roach], home=home, upgrades={UpgradeId.TUNNELINGCLAWS})
    ctrl = StubCombatController()
    ctrl._retreating_tags.add(1)
    cmd = Command(command_type=CommandType.ATTACK, target_pos=Point2((100.0, 50.0)))
    ctrl.apply(bot, cmd)

    assert 1 not in ctrl._retreating_tags
    assert AbilityId.BURROWUP_ROACH in roach.ability_calls


def test_burrow_cycle_repeats_after_rejoin():
    """Heal → unburrow → fight → low again → burrow again (until death)."""
    home = Point2((10.0, 50.0))
    roach = _FakeRoach(
        tag=1,
        health=145.0 * REJOIN_HP_FRAC + 1.0,
        x=55.0,
        y=50.0,
        burrowed=True,
    )
    bot = _bot([roach], home=home, upgrades={UpgradeId.TUNNELINGCLAWS})
    ctrl = StubCombatController()
    ctrl._retreating_tags.add(1)
    cmd = Command(command_type=CommandType.ATTACK, target_pos=Point2((100.0, 50.0)))

    ctrl.apply(bot, cmd)
    assert 1 not in ctrl._retreating_tags
    assert AbilityId.BURROWUP_ROACH in roach.ability_calls

    # Surface again, then take damage — must re-burrow.
    roach.type_id = UnitTypeId.ROACH
    roach.is_burrowed = False
    roach.health = 145.0 * RETREAT_HP_FRAC - 1.0
    roach.ability_calls.clear()
    roach.move.reset_mock()
    ctrl.apply(bot, cmd)

    assert 1 in ctrl._retreating_tags
    assert AbilityId.BURROWDOWN_ROACH in roach.ability_calls
    assert roach.move.called


def test_without_tunneling_claws_still_walks_home():
    home = Point2((10.0, 50.0))
    roach = _FakeRoach(tag=1, health=10.0, x=60.0, y=50.0)
    bot = _bot([roach], home=home, upgrades=set())
    ctrl = StubCombatController()
    cmd = Command(command_type=CommandType.ATTACK, target_pos=Point2((100.0, 50.0)))
    ctrl.apply(bot, cmd)

    assert 1 in ctrl._retreating_tags
    assert roach.ability_calls == []
    assert roach.move.called
    dest = roach.move.call_args[0][0]
    assert float(Point2((dest.x, dest.y)).distance_to(home)) < 1.0
