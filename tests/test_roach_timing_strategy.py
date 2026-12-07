"""Roach timing BO: expand→pool→warren→claws→roaches; upgrades never starve army."""

from src.agent.commands import CommandType
from src.teacher.kernel import TeacherKernel
from src.teacher.strategy import make_switcher
from src.teacher.world_state import WorldState


def _base(**kwargs):
    defaults = dict(
        minerals=500,
        vespene=200,
        supply_left=20,
        larva=5,
        unit_counts={"DRONE": 16, "QUEEN": 2},
        structure_counts={
            "HATCHERY": 2,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 2,
            "ROACHWARREN": 1,
            "LAIR": 1,
        },
        townhall_count=2,
        expansion_slots=8,
        enemy_expansion_slots=1,
        game_loop=3000,
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        queen_max_energy=0.0,
    )
    defaults.update(kwargs)
    return WorldState(**defaults)


def test_roach_timing_loads():
    switcher = make_switcher("roach_timing")
    assert switcher.active_name == "roach_timing"


def test_natural_before_pool():
    switcher = make_switcher("roach_timing")
    kernel = TeacherKernel(switcher=switcher)
    world = WorldState(
        minerals=300,
        larva=3,
        supply_left=10,
        unit_counts={"DRONE": 12},
        structure_counts={"HATCHERY": 1},
        townhall_count=1,
        expansion_slots=8,
        game_loop=100,
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
    )
    result = kernel.step(world)
    assert result.macro is not None
    assert result.macro.command_type in (CommandType.BUILD, CommandType.EXPAND)
    assert result.macro.unit_type_id.name == "HATCHERY"


def test_no_third_base_expand():
    """Do-or-die: never emit expand_map once on two bases."""
    switcher = make_switcher("roach_timing")
    kernel = TeacherKernel(switcher=switcher)
    world = _base(
        minerals=2000,
        vespene=0,
        larva=0,
        unit_counts={"DRONE": 38, "QUEEN": 2, "ROACH": 20},
        upgrades={"BURROW", "GLIALRECONSTITUTION", "TUNNELINGCLAWS"},
    )
    result = kernel.step(world)
    if result.macro is not None:
        assert result.macro.command_type != CommandType.EXPAND
        assert not (
            result.macro.command_type == CommandType.BUILD
            and result.macro.unit_type_id
            and result.macro.unit_type_id.name == "HATCHERY"
        )


def test_roaches_before_evo_when_larva_available():
    switcher = make_switcher("roach_timing")
    kernel = TeacherKernel(switcher=switcher)
    world = _base(
        minerals=2000,
        vespene=1000,
        larva=20,
        unit_counts={"DRONE": 38, "QUEEN": 2, "ROACH": 4},
        pending_upgrades={"TUNNELINGCLAWS"},
        upgrades={"BURROW", "GLIALRECONSTITUTION"},
    )
    result = kernel.step(world)
    assert result.macro is not None
    assert result.macro.command_type == CommandType.TRAIN
    assert result.macro.unit_type_id.name == "ROACH"


def test_evo_when_larva_empty():
    switcher = make_switcher("roach_timing")
    kernel = TeacherKernel(switcher=switcher)
    world = _base(
        minerals=200,
        vespene=0,
        larva=0,
        unit_counts={"DRONE": 38, "QUEEN": 2, "ROACH": 10},
        upgrades={"BURROW", "GLIALRECONSTITUTION", "TUNNELINGCLAWS"},
    )
    result = kernel.step(world)
    assert result.macro is not None
    assert result.macro.command_type == CommandType.BUILD
    assert result.macro.unit_type_id.name == "EVOLUTIONCHAMBER"


def test_attack_after_claws_and_eight_roaches():
    switcher = make_switcher("roach_timing")
    kernel = TeacherKernel(switcher=switcher)
    world = _base(
        minerals=50,
        vespene=25,
        larva=0,
        unit_counts={"DRONE": 38, "QUEEN": 2, "ROACH": 8},
        upgrades={"BURROW", "GLIALRECONSTITUTION", "TUNNELINGCLAWS"},
    )
    result = kernel.step(world)
    assert any(c.command_type == CommandType.ATTACK for c in result.standing)


def test_no_attack_before_claws():
    switcher = make_switcher("roach_timing")
    kernel = TeacherKernel(switcher=switcher)
    world = _base(
        unit_counts={"DRONE": 38, "QUEEN": 2, "ROACH": 12},
        upgrades={"BURROW", "GLIALRECONSTITUTION"},
        pending_upgrades={"TUNNELINGCLAWS"},
    )
    result = kernel.step(world)
    assert all(c.command_type != CommandType.ATTACK for c in result.standing)


def test_glial_before_tunneling_claws():
    switcher = make_switcher("roach_timing")
    kernel = TeacherKernel(switcher=switcher)
    world = _base(
        minerals=200,
        vespene=200,
        larva=0,
        unit_counts={"DRONE": 30, "QUEEN": 2},
        upgrades={"BURROW"},
    )
    result = kernel.step(world)
    assert result.macro is not None
    assert result.macro.command_type == CommandType.RESEARCH
    assert result.macro.upgrade_id.name == "GLIALRECONSTITUTION"
