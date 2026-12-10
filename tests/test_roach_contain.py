"""Protoss 1-base contain → roach_contain switch, goals, DEFEND target."""

from types import SimpleNamespace
from unittest.mock import MagicMock

from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2

from src.agent.commands import CommandType
from src.teacher.goals import gaps_from_strategy
from src.teacher.kernel import TeacherKernel
from src.teacher.modules.commands_from_gaps import commands_from_standing_gaps
from src.teacher.priority import select_gaps
from src.teacher.scout import (
    ScoutBlackboard,
    _enemy_natural_scouted_empty,
    update_scout_from_bot,
)
from src.teacher.strategy import load_strategies, make_switcher
from src.teacher.world_state import WorldState


def test_enemy_natural_empty_latches_when_scouted_without_nexus(monkeypatch):
    natural = Point2((80.0, 50.0))
    ol = MagicMock()
    ol.position = Point2((82.0, 50.0))
    bot = SimpleNamespace(
        enemy_race=None,
        enemy_structures=[],
        enemy_units=[],
        units=[ol],
        workers=[],
        is_visible=lambda p: False,
    )
    monkeypatch.setattr(
        "src.teacher.scout.enemy_natural_location", lambda _b: natural
    )
    assert _enemy_natural_scouted_empty(bot) is True
    scout = ScoutBlackboard()
    update_scout_from_bot(scout, bot)
    assert scout.enemy_natural_empty is True


def test_enemy_natural_empty_false_when_nexus_at_natural(monkeypatch):
    natural = Point2((80.0, 50.0))
    nexus = MagicMock()
    nexus.type_id = UnitTypeId.NEXUS
    nexus.position = Point2((81.0, 50.0))
    nexus.is_townhall = True
    ol = MagicMock()
    ol.position = Point2((82.0, 50.0))
    bot = SimpleNamespace(
        enemy_race=None,
        enemy_structures=[nexus],
        enemy_units=[],
        units=[ol],
        workers=[],
        is_visible=lambda p: True,
    )
    monkeypatch.setattr(
        "src.teacher.scout.enemy_natural_location", lambda _b: natural
    )
    assert _enemy_natural_scouted_empty(bot) is False
    scout = ScoutBlackboard()
    update_scout_from_bot(scout, bot)
    assert scout.enemy_natural_empty is False


def test_enemy_natural_empty_via_visibility_without_unit(monkeypatch):
    natural = Point2((80.0, 50.0))
    bot = SimpleNamespace(
        enemy_race=None,
        enemy_structures=[],
        enemy_units=[],
        units=[],
        workers=[],
        is_visible=lambda p: float(p.distance_to(natural)) < 1.0,
    )
    monkeypatch.setattr(
        "src.teacher.scout.enemy_natural_location", lambda _b: natural
    )
    assert _enemy_natural_scouted_empty(bot) is True


def test_protoss_empty_natural_alone_does_not_abort_ling_dive():
    """OL empty-natural vision must not skip the main dive into contain."""
    switcher = make_switcher("ling_rush")
    scout = ScoutBlackboard(
        enemy_race="Protoss",
        enemy_natural_empty=True,
    )
    kernel = TeacherKernel(switcher=switcher, scout=scout)
    result = kernel.step(WorldState(game_loop=1000, unit_counts={"DRONE": 16}))
    assert result.switched_to is None
    assert result.strategy == "ling_rush"


def test_protoss_empty_natural_plus_hard_defense_switches_to_roach_contain():
    switcher = make_switcher("ling_rush")
    scout = ScoutBlackboard(
        enemy_race="Protoss",
        enemy_natural_empty=True,
        enemy_hard_defense=True,
    )
    kernel = TeacherKernel(switcher=switcher, scout=scout)
    result = kernel.step(WorldState(game_loop=1000, unit_counts={"DRONE": 16}))
    assert result.switched_to == "roach_contain"
    assert result.strategy == "roach_contain"


def test_protoss_crush_without_empty_natural_still_roach_transition():
    switcher = make_switcher("ling_rush")
    scout = ScoutBlackboard(
        enemy_race="Protoss",
        army_crushed=True,
        timing_wave_sent=True,
        enemy_natural_empty=False,
    )
    kernel = TeacherKernel(switcher=switcher, scout=scout)
    result = kernel.step(WorldState(game_loop=1000))
    assert result.switched_to == "roach_transition"


def test_roach_contain_goals_tech_econ_attack():
    goals = load_strategies()["roach_contain"].goals
    by_id = {g.id: g for g in goals}

    # Drone / gas saturation owned by economy_planner (no YAML drone gates).
    assert "drones_main" not in by_id
    assert "drones_two_base" not in by_id
    assert "drones_saturate" not in by_id
    assert by_id["warren"].after.get("ready", {}).get("DRONE") is None
    assert by_id["lair"].after.get("ready", {}).get("DRONE") is None

    assert by_id["glial"].upgrade == "GLIALRECONSTITUTION"
    assert by_id["glial"].when.get("townhall_gte") == 2
    assert by_id["burrow"].upgrade == "BURROW"
    assert by_id["burrow"].when["upgrade_started"] == "GLIALRECONSTITUTION"
    assert by_id["tunneling_claws"].upgrade == "TUNNELINGCLAWS"
    assert by_id["tunneling_claws"].when.get("upgrade") == "GLIALRECONSTITUTION"

    assert by_id["extractors_three"].count == 3
    assert by_id["mine_gas"].worker_count == 3

    assert by_id["army"].units == ("ROACH",)
    assert by_id["attack"].when.get("ready", {}).get("ROACH") == 40

    # No ling compose.
    compose = [g for g in goals if g.type.name == "COMPOSE"]
    assert all("ZERGLING" not in (g.units or ()) for g in compose)


def test_roach_contain_leftover_lings_dive_until_strong_army():
    """Contain after ling rush: leftover Lings dive workers, not 2+ramp tip."""
    switcher = make_switcher("roach_contain")
    kernel = TeacherKernel(switcher=switcher)
    world = WorldState(
        minerals=200,
        vespene=50,
        supply_left=10,
        unit_counts={"DRONE": 16, "ZERGLING": 6},
        structure_counts={"HATCHERY": 1, "SPAWNINGPOOL": 1, "EXTRACTOR": 1},
        townhall_count=1,
        game_loop=2000,
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        enemy_natural=(80.0, 50.0),
        enemy_third=(70.0, 90.0),
    )
    result = kernel.step(world)
    assert result.army_intent is not None
    assert result.army_intent.reason == "ling_worker_pressure"
    assert result.army_intent.force_forward is True
    atk = [c for c in result.standing if c.command_type == CommandType.ATTACK]
    assert len(atk) == 1
    assert atk[0].force_forward is True
    # Dive the main for workers, not the natural.
    assert float(atk[0].target_pos.x) == 100.0


def test_roach_contain_tip_split_after_zealot_not_suicide_dive():
    switcher = make_switcher("roach_contain")
    kernel = TeacherKernel(switcher=switcher)
    kernel.army_situation = None
    world = WorldState(
        minerals=200,
        vespene=50,
        supply_left=10,
        unit_counts={"DRONE": 16, "ZERGLING": 6},
        structure_counts={"HATCHERY": 1, "SPAWNINGPOOL": 1, "EXTRACTOR": 1},
        townhall_count=1,
        game_loop=2000,
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        enemy_natural=(80.0, 50.0),
        enemy_third=(55.0, 95.0),
        enemy_army_counts={"ZEALOT": 1},
    )
    kernel.scout.enemy_army_counts = {"ZEALOT": 1}
    result = kernel.step(world)
    assert result.army_intent is not None
    assert result.army_intent.reason == "ling_runby_split"
    assert result.army_intent.rest_forward is True
    assert float(result.army_intent.target_pos.x) == 80.0
    assert float(result.army_intent.target_pos.y) == 50.0
    assert float(result.army_intent.hold_pos.x) == 55.0
    assert 28.0 <= float(
        result.army_intent.hold_pos.distance_to(Point2((100.0, 100.0)))
    ) <= 55.0


def test_defend_command_uses_enemy_natural():
    from src.teacher.goals import Gap

    standing = [
        Gap(goal_id="contain", kind="DEFEND", deficit=0, priority=50),
    ]
    world = WorldState(
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        enemy_natural=(80.0, 50.0),
    )
    cmds = commands_from_standing_gaps(standing, world)
    assert len(cmds) == 1
    assert cmds[0].command_type == CommandType.DEFEND
    assert float(cmds[0].target_pos.x) == 80.0


def test_attack_prefers_over_defend_when_both():
    from src.teacher.goals import Gap

    standing = [
        Gap(goal_id="contain", kind="DEFEND", deficit=0, priority=50),
        Gap(goal_id="attack", kind="ATTACK", deficit=0, priority=70),
    ]
    world = WorldState(
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        enemy_natural=(80.0, 50.0),
    )
    cmds = commands_from_standing_gaps(standing, world)
    assert len(cmds) == 1
    assert cmds[0].command_type == CommandType.ATTACK
    assert float(cmds[0].target_pos.x) == 100.0


def test_roach_contain_expand_gap_beats_queens_on_one_base_with_larva():
    """E5 demotion is 2+ bases only — 1-base natural stays ahead of queens."""
    goals = load_strategies()["roach_contain"].goals
    world = WorldState(
        minerals=400,
        vespene=120,
        larva=5,
        supply_left=20,
        unit_counts={"DRONE": 14},
        structure_counts={
            "HATCHERY": 1,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
        },
        townhall_count=1,
        expansion_slots=8,
        enemy_expansion_slots=1,
    )
    sel = select_gaps(gaps_from_strategy(world, goals))
    assert sel.macro is not None
    assert sel.macro.kind == "EXPAND"
    assert sel.macro.goal_id == "expand_natural"


def test_roach_contain_planner_expands_before_warren_on_one_base():
    """1-base with bank → EXPAND primary; never warren/gas first."""
    from src.teacher.economy_planner import MacroPreference
    from src.agent.commands import CommandType

    switcher = make_switcher("roach_contain")
    kernel = TeacherKernel(switcher=switcher)
    world = WorldState(
        minerals=400,
        vespene=120,
        larva=5,
        supply_left=20,
        unit_counts={"DRONE": 14},
        structure_counts={
            "HATCHERY": 1,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
        },
        townhall_count=1,
        expansion_slots=8,
        game_loop=100,
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
    )
    result = kernel.step(world)
    assert result.economy_intent is not None
    assert result.economy_intent.primary_id == "expand_natural"
    assert result.economy_intent.gas_workers == 0
    assert result.economy_intent.macro_preference == MacroPreference.PRIMARY
    assert result.macro is not None
    if result.macro.command_type == CommandType.BUILD:
        assert result.macro.unit_type_id.name == "HATCHERY"
    else:
        assert result.macro.command_type == CommandType.EXPAND
    gas = [c for c in result.standing if c.command_type == CommandType.MINE_GAS]
    assert gas and gas[0].worker_count == 0


def test_roach_contain_post_switch_pauses_drones_then_banks():
    """After switch at ~10 drones: make up to 12, gas=0, then bank (no 13th)."""
    from src.teacher.economy_planner import MacroPreference
    from src.agent.commands import CommandType

    switcher = make_switcher("roach_contain")
    kernel = TeacherKernel(switcher=switcher)
    under = WorldState(
        minerals=150,
        vespene=80,
        larva=4,
        supply_left=12,
        unit_counts={"DRONE": 10, "QUEEN": 1, "ZERGLING": 10},
        structure_counts={
            "HATCHERY": 1,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
        },
        townhall_count=1,
        expansion_slots=8,
        game_loop=2000,
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
    )
    r0 = kernel.step(under)
    assert r0.economy_intent is not None
    assert r0.economy_intent.drone_cap == 12
    assert r0.economy_intent.gas_workers == 0
    assert r0.economy_intent.macro_preference == MacroPreference.DRONE

    at_cap = WorldState(
        minerals=220,
        vespene=80,
        larva=4,
        supply_left=12,
        unit_counts={"DRONE": 12, "QUEEN": 1, "ZERGLING": 10},
        structure_counts={
            "HATCHERY": 1,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
        },
        townhall_count=1,
        expansion_slots=8,
        game_loop=2100,
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
    )
    r1 = kernel.step(at_cap)
    assert r1.economy_intent is not None
    assert r1.economy_intent.drone_cap == 12
    assert r1.economy_intent.gas_workers == 0
    assert r1.economy_intent.macro_preference == MacroPreference.NONE
    gas = [c for c in r1.standing if c.command_type == CommandType.MINE_GAS]
    assert gas and gas[0].worker_count == 0
    # Phase lock still pushes expand while banking.
    assert r1.macro is not None
    assert r1.macro.unit_type_id.name == "HATCHERY"


def test_roach_contain_warren_only_after_mineral_saturate():
    """2-base mid-saturate → drones, not warren; gas stays 0."""
    from src.teacher.economy_planner import MacroPreference
    from src.agent.commands import CommandType

    switcher = make_switcher("roach_contain")
    kernel = TeacherKernel(switcher=switcher)
    world = WorldState(
        minerals=400,
        vespene=120,
        larva=5,
        supply_left=20,
        unit_counts={"DRONE": 18, "QUEEN": 2},
        structure_counts={
            "HATCHERY": 2,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
        },
        townhall_count=2,
        game_loop=2000,
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
    )
    result = kernel.step(world)
    assert result.economy_intent is not None
    assert result.economy_intent.primary_id == "saturate"
    assert result.economy_intent.gas_workers == 0
    assert result.economy_intent.drone_cap == 20
    assert result.economy_intent.macro_preference == MacroPreference.DRONE
    if result.macro is not None and result.macro.command_type == CommandType.BUILD:
        assert result.macro.unit_type_id.name != "ROACHWARREN"


def test_roach_contain_expand_gap_before_warren_on_one_base():
    """YAML expand opens on 1-base; warren stays gated on townhall_gte 2."""
    goals = load_strategies()["roach_contain"].goals
    world = WorldState(
        minerals=400,
        vespene=100,
        larva=5,
        supply_left=20,
        unit_counts={"DRONE": 14},
        structure_counts={
            "HATCHERY": 1,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
        },
        townhall_count=1,
        expansion_slots=8,
        enemy_expansion_slots=1,
        upgrades=set(),
        pending_upgrades=set(),
    )
    gaps = gaps_from_strategy(world, goals)
    assert any(g.goal_id == "expand_natural" for g in gaps if g.kind == "EXPAND")
    assert not any(g.unit == "ROACHWARREN" for g in gaps)
    assert not any(g.unit == "DRONE" for g in gaps)
    sel = select_gaps(gaps)
    assert sel.macro is not None
    assert sel.macro.kind == "EXPAND"

    world2 = WorldState(
        minerals=400,
        vespene=100,
        larva=5,
        supply_left=20,
        unit_counts={"DRONE": 30, "ROACH": 20},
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
        upgrades=set(),
        pending_upgrades=set(),
    )
    gaps2 = gaps_from_strategy(world2, goals)
    assert any(
        g.kind == "RESEARCH" and g.upgrade == "GLIALRECONSTITUTION" for g in gaps2
    )
    assert any(g.goal_id == "expand_third" for g in gaps2 if g.kind == "EXPAND")

    # expand_third must not open on pending warren alone / without 20 Roaches.
    early = WorldState(
        minerals=400,
        vespene=100,
        larva=5,
        supply_left=20,
        unit_counts={"DRONE": 32},
        structure_counts={
            "HATCHERY": 2,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
        },
        pending_counts={"ROACHWARREN": 1},
        townhall_count=2,
        expansion_slots=8,
        enemy_expansion_slots=1,
    )
    gaps_early = gaps_from_strategy(early, goals)
    assert not any(
        g.goal_id == "expand_third" for g in gaps_early if g.kind == "EXPAND"
    )


def test_roach_contain_planner_drones_then_army_at_cap():
    """Under cap → DRONE; at cap with modest bank → ARMY; stranded bank → EXPAND."""
    from src.teacher.economy_planner import MacroPreference

    switcher = make_switcher("roach_contain")
    kernel = TeacherKernel(switcher=switcher)
    under = WorldState(
        minerals=500,
        vespene=200,
        larva=10,
        supply_left=40,
        # Ball complete (≥20) so normal dual-gas cap applies (not rush eco stop).
        unit_counts={"DRONE": 40, "ROACH": 20, "QUEEN": 3},
        structure_counts={
            "HATCHERY": 2,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 3,
            "ROACHWARREN": 1,
            "LAIR": 1,
        },
        townhall_count=3,
        upgrades={"GLIALRECONSTITUTION", "BURROW", "TUNNELINGCLAWS"},
        game_loop=5000,
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
    )
    r1 = kernel.step(under)
    assert r1.economy_intent is not None
    # cap = 16*3 + 3*3 = 57; drones 40 → DRONE
    assert r1.economy_intent.macro_preference == MacroPreference.DRONE
    assert r1.macro is not None
    assert r1.macro.unit_type_id.name == "DRONE"

    # Scaled max_ext = 2*3 bases = 6 — fill extractors so want_extractor does
    # not steal the army macro. drone_cap = 16*3 + 3*6 = 66.
    at_cap = WorldState(
        minerals=400,
        vespene=200,
        larva=10,
        supply_left=40,
        unit_counts={"DRONE": 66, "ROACH": 20},
        structure_counts={
            "HATCHERY": 2,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 6,
            "ROACHWARREN": 1,
            "LAIR": 1,
        },
        townhall_count=3,
        upgrades={"GLIALRECONSTITUTION", "BURROW", "TUNNELINGCLAWS"},
        game_loop=5000,
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
    )
    r2 = kernel.step(at_cap)
    assert r2.economy_intent is not None
    assert r2.economy_intent.macro_preference == MacroPreference.ARMY
    assert r2.macro is not None
    assert r2.macro.unit_type_id.name == "ROACH"

    banked = WorldState(
        minerals=800,
        vespene=200,
        larva=0,  # E7: with larva army wins; expand when larva-starved (E1/E5)
        supply_left=40,
        unit_counts={"DRONE": 66, "ROACH": 40},
        structure_counts={
            "HATCHERY": 2,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 6,
            "ROACHWARREN": 1,
            "LAIR": 1,
        },
        townhall_count=3,
        upgrades={"GLIALRECONSTITUTION", "BURROW", "TUNNELINGCLAWS"},
        game_loop=5000,
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        expansion_slots=10,
        enemy_expansion_slots=3,
    )
    r3 = kernel.step(banked)
    assert r3.economy_intent is not None
    assert r3.economy_intent.macro_preference == MacroPreference.EXPAND_BANK
    assert r3.macro is not None
    assert r3.macro.command_type.name == "EXPAND"
