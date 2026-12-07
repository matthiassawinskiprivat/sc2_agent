"""L5: enemy FE detection must count townhall instances and latch."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2

from src.teacher.scout import ScoutBlackboard, update_scout_from_bot


def _struct(type_id, x: float, y: float):
    return SimpleNamespace(
        type_id=type_id,
        position=Point2((x, y)),
        is_townhall=True,
    )


def _bot(*, structures, enemy_start=(100.0, 100.0), natural=(80.0, 50.0)):
    return SimpleNamespace(
        enemy_race=MagicMock(name="Protoss"),
        enemy_start_locations=[Point2(enemy_start)],
        enemy_structures=structures,
        enemy_units=[],
        units=[],
        workers=[],
        game_info=SimpleNamespace(map_ramps=[]),
        expansion_locations_list=[Point2(enemy_start), Point2(natural)],
        is_visible=lambda _p: True,
    )


def test_enemy_expanded_counts_two_same_type_townhalls():
    """Two NEXUS must count as expanded — not unique type-name set size 1."""
    scout = ScoutBlackboard(enemy_race="Protoss")
    bot = _bot(
        structures=[
            _struct(UnitTypeId.NEXUS, 100.0, 100.0),
            _struct(UnitTypeId.NEXUS, 80.0, 50.0),
        ]
    )
    update_scout_from_bot(scout, bot)
    assert scout.enemy_expanded is True


def test_enemy_expanded_latches_through_fow():
    scout = ScoutBlackboard(enemy_race="Protoss")
    bot = _bot(
        structures=[
            _struct(UnitTypeId.NEXUS, 100.0, 100.0),
            _struct(UnitTypeId.NEXUS, 80.0, 50.0),
        ]
    )
    update_scout_from_bot(scout, bot)
    assert scout.enemy_expanded is True

    bot.enemy_structures = []  # FoW drop
    update_scout_from_bot(scout, bot)
    assert scout.enemy_expanded is True


def test_enemy_expanded_from_natural_townhall_alone():
    """Main fogged but Nexus on natural → still FE."""
    scout = ScoutBlackboard(enemy_race="Protoss")
    natural = Point2((80.0, 50.0))
    bot = _bot(structures=[_struct(UnitTypeId.NEXUS, 80.0, 50.0)])
    with patch(
        "src.teacher.scout.enemy_natural_location", return_value=natural
    ):
        update_scout_from_bot(scout, bot)
    assert scout.enemy_expanded is True


def test_single_main_townhall_is_not_expanded():
    scout = ScoutBlackboard(enemy_race="Protoss")
    bot = _bot(structures=[_struct(UnitTypeId.NEXUS, 100.0, 100.0)])
    with patch(
        "src.teacher.scout.enemy_natural_location",
        return_value=Point2((80.0, 50.0)),
    ):
        update_scout_from_bot(scout, bot)
    assert scout.enemy_expanded is False
