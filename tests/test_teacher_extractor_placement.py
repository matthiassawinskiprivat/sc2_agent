"""Home-base extractor geyser selection (back geyser first)."""

from types import SimpleNamespace
from unittest.mock import MagicMock

from sc2.position import Point2

from src.teacher.executor import (
    geyser_has_vespene,
    select_home_extractor_geyser,
    select_next_extractor_geyser,
)


def _geyser(x: float, y: float, tag: int = 1, vespene: float = 2250.0):
    return SimpleNamespace(
        position=Point2((x, y)),
        tag=tag,
        x=x,
        y=y,
        vespene_contents=vespene,
    )


def test_selects_local_geyser_not_enemy_side():
    hatch = Point2((20.0, 20.0))
    entrance = Point2((30.0, 20.0))  # ramp toward the right
    home_back = _geyser(10.0, 20.0, tag=1)  # further from entrance
    home_front = _geyser(25.0, 20.0, tag=2)
    enemy = _geyser(150.0, 150.0, tag=3)

    picked = select_home_extractor_geyser(
        [enemy, home_front, home_back],
        hatch=hatch,
        entrance=entrance,
    )
    assert picked is home_back


def test_prefers_geyser_further_from_entrance():
    hatch = Point2((50.0, 50.0))
    entrance = Point2((50.0, 40.0))  # south ramp
    north = _geyser(50.0, 58.0, tag=1)  # further from entrance
    south = _geyser(50.0, 45.0, tag=2)  # closer to entrance

    picked = select_home_extractor_geyser(
        [south, north],
        hatch=hatch,
        entrance=entrance,
    )
    assert picked is north


def test_skips_already_occupied_geyser():
    hatch = Point2((20.0, 20.0))
    entrance = Point2((30.0, 20.0))
    back = _geyser(10.0, 20.0, tag=1)
    front = _geyser(25.0, 20.0, tag=2)
    extractor_on_back = SimpleNamespace(position=Point2((10.0, 20.0)))

    picked = select_home_extractor_geyser(
        [back, front],
        hatch=hatch,
        entrance=entrance,
        gas_buildings=[extractor_on_back],
    )
    assert picked is front


def test_skips_depleted_geyser():
    hatch = Point2((20.0, 20.0))
    entrance = Point2((30.0, 20.0))
    dry = _geyser(10.0, 20.0, tag=1, vespene=0.0)
    wet = _geyser(25.0, 20.0, tag=2, vespene=800.0)
    assert geyser_has_vespene(dry) is False
    picked = select_home_extractor_geyser(
        [dry, wet],
        hatch=hatch,
        entrance=entrance,
    )
    assert picked is wet


def test_returns_none_when_no_local_geyser():
    hatch = Point2((20.0, 20.0))
    entrance = Point2((30.0, 20.0))
    far = _geyser(150.0, 150.0, tag=9)
    assert (
        select_home_extractor_geyser([far], hatch=hatch, entrance=entrance) is None
    )


def test_select_next_prefers_natural_when_main_saturated():
    main = SimpleNamespace(position=Point2((20.0, 20.0)))
    natural = SimpleNamespace(position=Point2((40.0, 60.0)))
    bot = SimpleNamespace(
        townhalls=[main, natural],
        start_location=Point2((20.0, 20.0)),
        main_base_ramp=None,
        game_info=MagicMock(map_center=Point2((100.0, 100.0))),
    )
    main_back = _geyser(10.0, 20.0, tag=1)
    main_front = _geyser(25.0, 20.0, tag=2)
    nat_a = _geyser(35.0, 60.0, tag=3)
    nat_b = _geyser(45.0, 60.0, tag=4)
    # Both main geysers already have extractors (possibly depleted).
    gas = [
        SimpleNamespace(position=Point2((10.0, 20.0))),
        SimpleNamespace(position=Point2((25.0, 20.0))),
    ]
    picked = select_next_extractor_geyser(
        bot,
        [main_back, main_front, nat_a, nat_b],
        gas_buildings=gas,
    )
    assert picked in (nat_a, nat_b)


def test_select_next_skips_depleted_occupied_main_for_natural():
    main = SimpleNamespace(position=Point2((20.0, 20.0)))
    natural = SimpleNamespace(position=Point2((40.0, 60.0)))
    bot = SimpleNamespace(
        townhalls=[main, natural],
        start_location=Point2((20.0, 20.0)),
        main_base_ramp=None,
        game_info=MagicMock(map_center=Point2((100.0, 100.0))),
    )
    dry = _geyser(10.0, 20.0, tag=1, vespene=0.0)
    free_main = _geyser(25.0, 20.0, tag=2, vespene=0.0)  # also dry
    nat = _geyser(40.0, 65.0, tag=3, vespene=2000.0)
    gas = [SimpleNamespace(position=Point2((10.0, 20.0)))]
    picked = select_next_extractor_geyser(
        bot,
        [dry, free_main, nat],
        gas_buildings=gas,
    )
    assert picked is nat
