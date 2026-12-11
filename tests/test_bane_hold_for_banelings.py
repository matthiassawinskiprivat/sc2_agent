"""L40/L41: emergency Banelings start while bio is on our half, and defense holds."""

from types import SimpleNamespace

from sc2.position import Point2

from src.runtime.stub_combat_controller import (
    bane_defense_should_hold,
    enemy_combat_on_our_half,
)


def _unit(x: float, y: float) -> SimpleNamespace:
    return SimpleNamespace(position=Point2((x, y)))


def test_enemy_combat_on_our_half_starts_before_close_commit():
    own = Point2((124.5, 159.5))
    enemy = Point2((124.5, 48.5))
    approaching = [_unit(88.0, 110.0), _unit(87.0, 112.0), _unit(89.0, 108.0)]
    assert enemy_combat_on_our_half(
        approaching, own_start=own, enemy_start=enemy
    )
    still_away = [_unit(107.8, 58.7), _unit(108.0, 59.0), _unit(106.0, 57.0)]
    assert not enemy_combat_on_our_half(
        still_away, own_start=own, enemy_start=enemy
    )
    assert not enemy_combat_on_our_half(
        approaching[:2], own_start=own, enemy_start=enemy
    )


def test_bane_defense_holds_for_banelings_until_bio_enters_main():
    marine = _unit(87.0, 126.0)
    assert bane_defense_should_hold(
        hold_for_banelings=True,
        threats=[marine],
        base_threats=[],
    )
    assert not bane_defense_should_hold(
        hold_for_banelings=True,
        threats=[marine],
        base_threats=[marine],
    )
    assert not bane_defense_should_hold(
        hold_for_banelings=False,
        threats=[marine],
        base_threats=[],
    )
    assert not bane_defense_should_hold(
        hold_for_banelings=True,
        threats=[],
        base_threats=[],
    )
