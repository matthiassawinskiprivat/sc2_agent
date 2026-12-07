"""Combat must leave Baneling morphs alone (ability id + name)."""

from unittest.mock import MagicMock

from sc2.ids.ability_id import AbilityId
from sc2.ids.unit_typeid import UnitTypeId

from src.runtime.stub_combat_controller import _is_morphing_baneling


def test_cocoon_is_morphing():
    u = MagicMock()
    u.type_id = UnitTypeId.BANELINGCOCOON
    u.orders = []
    assert _is_morphing_baneling(u) is True


def test_morph_ability_id_4121():
    order = MagicMock()
    order.ability = AbilityId.MORPHTOBANELING_BANELING
    u = MagicMock()
    u.type_id = UnitTypeId.ZERGLING
    u.orders = [order]
    assert _is_morphing_baneling(u) is True


def test_morph_ability_name_tokens():
    ability = MagicMock()
    ability.name = "MorphToBaneling"
    ability.exact_id = None
    ability.id = None
    ability.value = None
    order = MagicMock()
    order.ability = ability
    u = MagicMock()
    u.type_id = UnitTypeId.ZERGLING
    u.orders = [order]
    assert _is_morphing_baneling(u) is True


def test_plain_zergling_not_morphing():
    order = MagicMock()
    order.ability = AbilityId.ATTACK_ATTACK
    u = MagicMock()
    u.type_id = UnitTypeId.ZERGLING
    u.orders = [order]
    assert _is_morphing_baneling(u) is False
