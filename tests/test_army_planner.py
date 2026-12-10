"""Contract tests for army mode planner (target + engage decision)."""

from sc2.position import Point2

from src.agent.commands import Command, CommandType
from src.teacher.army_planner import (
    ArmyMode,
    ArmySituation,
    VisibleExpo,
    apply_army_intent,
    can_defeat_enemy_army,
    command_for_army_intent,
    plan_army,
    strategy_uses_army_planner,
)
from src.teacher.kernel import TeacherKernel
from src.teacher.scout import ScoutBlackboard
from src.teacher.strategy import make_switcher
from src.teacher.world_state import WorldState


def test_strategies_registered():
    assert strategy_uses_army_planner("roach_transition")
    assert strategy_uses_army_planner("roach_contain")
    assert strategy_uses_army_planner("bane_transition")
    assert strategy_uses_army_planner("ling_rush")


def test_can_defeat_requires_margin_vs_visible():
    assert can_defeat_enemy_army(100.0, 50.0) is True
    assert can_defeat_enemy_army(100.0, 90.0) is False  # 100 < 90 * 1.25
    assert can_defeat_enemy_army(100.0, 0.0, remembered_power=90.0) is False


def test_no_mop_up_when_main_not_cleared():
    sit = ArmySituation(
        enemy_main_cleared=False,
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        own_army_power=200.0,
        enemy_army_power=10.0,
    )
    intent = plan_army(sit, attack_gate_open=True)
    assert intent.mode != ArmyMode.MOP_UP


def test_mop_up_when_main_cleared():
    sit = ArmySituation(
        enemy_main_cleared=True,
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        enemy_natural=(90.0, 70.0),
        mop_waypoint=(90.0, 70.0),
        own_army_power=50.0,
    )
    intent = plan_army(sit, attack_gate_open=True)
    assert intent.mode == ArmyMode.MOP_UP
    assert intent.target_pos is not None
    assert float(intent.target_pos.x) == 90.0


def test_mop_up_prefers_known_building_over_search_waypoint():
    """L24: already-detected buildings beat empty expansion search."""
    sit = ArmySituation(
        enemy_main_cleared=True,
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        enemy_natural=(90.0, 70.0),
        mop_waypoint=(90.0, 70.0),  # empty natural search pad
        known_enemy_buildings=((40.0, 90.0),),  # third-base hatch already seen
        own_army_power=50.0,
    )
    intent = plan_army(sit, attack_gate_open=True)
    assert intent.mode == ArmyMode.MOP_UP
    assert intent.reason == "known_enemy_building"
    assert intent.target_pos is not None
    assert float(intent.target_pos.x) == 40.0
    assert float(intent.target_pos.y) == 90.0


def test_harass_unprotected_expo():
    """Expo tip-12 is Roach-era pre-attack-gate pressure only (L56)."""
    sit = ArmySituation(
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        own_army_power=80.0,
        enemy_army_power=200.0,  # not superior vs main army
        own_roach_count=12,
        own_ling_count=20,
        unprotected_expos=(
            VisibleExpo(x=90.0, y=70.0, defender_power=5.0),
        ),
    )
    intent = plan_army(sit, attack_gate_open=False)
    assert intent.mode == ArmyMode.HARASS_EXPO
    assert intent.reason == "unprotected_expo"
    assert intent.engage_army is False
    assert float(intent.target_pos.x) == 90.0


def test_ling_pack_full_floods_unprotected_expo_not_tip12():
    """L56: ZvT ling attack must not tip-12 while rest sit on the ramp."""
    sit = ArmySituation(
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        own_army_power=60.0,
        enemy_army_power=200.0,
        own_roach_count=0,
        own_ling_count=16,
        unprotected_expos=(
            VisibleExpo(x=90.0, y=70.0, defender_power=5.0),
        ),
    )
    intent = plan_army(sit, attack_gate_open=False)
    assert intent.mode == ArmyMode.HARASS_EXPO
    assert intent.reason == "ling_flood_expo"
    assert intent.detachment_size is None
    assert intent.force_forward is True
    assert intent.engage_army is True


def test_harass_expo_tip12_requires_roach_home():
    """L56: tip-12 needs a small Roach ball home — not a pure ling pack."""
    from src.teacher.army_planner import HARASS_EXPO_DETACHMENT

    sit = ArmySituation(
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        own_army_power=80.0,
        enemy_army_power=200.0,
        own_roach_count=10,
        own_ling_count=24,
        unprotected_expos=(
            VisibleExpo(x=90.0, y=70.0, defender_power=5.0),
        ),
    )
    intent = plan_army(sit, attack_gate_open=False)
    assert intent.reason == "unprotected_expo"
    assert intent.detachment_size == HARASS_EXPO_DETACHMENT


def test_attack_gate_beats_unprotected_expo_harass():
    """Attack gate must full-push — tip-12 expo must not block the Roach wave."""
    sit = ArmySituation(
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        enemy_natural=(80.0, 50.0),
        own_army_power=200.0,
        enemy_army_power=50.0,
        own_roach_count=40,
        unprotected_expos=(
            VisibleExpo(x=80.0, y=50.0, defender_power=5.0),
        ),
    )
    intent = plan_army(sit, attack_gate_open=True, defend_gate_open=True)
    assert intent.mode == ArmyMode.PUSH_MAIN
    assert intent.reason == "superior_push_main"
    assert intent.detachment_size is None
    assert intent.engage_army is True
    assert float(intent.target_pos.x) == 100.0


def test_roach_ball_suppresses_tip12_expo_harass():
    """L20: ≥20 Roaches with gate still closed → contain tip / HOLD, never tip-12."""
    sit = ArmySituation(
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        enemy_natural=(80.0, 50.0),
        own_army_power=120.0,
        enemy_army_power=80.0,
        own_roach_count=25,
        unprotected_expos=(
            VisibleExpo(x=80.0, y=50.0, defender_power=5.0),
        ),
    )
    intent = plan_army(sit, attack_gate_open=False, defend_gate_open=True)
    assert intent.reason != "unprotected_expo"
    assert intent.mode != ArmyMode.HARASS_EXPO
    assert intent.detachment_size != 12


def test_post_crush_inferior_stays_defensive():
    """L54: crushed + superior enemy → hold home, no tip-12 while rebuilding."""
    sit = ArmySituation(
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        enemy_natural=(80.0, 50.0),
        own_army_power=20.0,
        enemy_army_power=120.0,
        remembered_enemy_power=120.0,
        own_roach_count=5,
        army_crushed=True,
        unprotected_expos=(
            VisibleExpo(x=80.0, y=50.0, defender_power=5.0),
        ),
    )
    intent = plan_army(sit, attack_gate_open=False, defend_gate_open=True)
    assert intent.mode == ArmyMode.DEFEND
    assert intent.reason == "post_crush_rebuild"
    assert intent.detachment_size is None


def test_attack_gate_timing_push_beats_expo_when_weaker():
    sit = ArmySituation(
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        enemy_natural=(80.0, 50.0),
        own_army_power=40.0,
        enemy_army_power=100.0,
        remembered_enemy_power=100.0,
        unprotected_expos=(
            VisibleExpo(x=80.0, y=50.0, defender_power=5.0),
        ),
    )
    intent = plan_army(sit, attack_gate_open=True, defend_gate_open=True)
    assert intent.mode == ArmyMode.PUSH_MAIN
    assert intent.reason == "timing_push_main"
    assert intent.detachment_size is None
    assert intent.engage_army is True


def test_push_main_when_superior_no_expo():
    sit = ArmySituation(
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        own_army_power=200.0,
        enemy_army_power=50.0,
    )
    intent = plan_army(sit, attack_gate_open=True)
    assert intent.mode == ArmyMode.PUSH_MAIN
    assert intent.engage_army is True
    assert float(intent.target_pos.x) == 100.0


def test_timing_push_when_weaker_no_contain():
    """Attack gate without contain watch → commit push even if weaker (L19)."""
    sit = ArmySituation(
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        own_army_power=40.0,
        enemy_army_power=100.0,
        remembered_enemy_power=100.0,
    )
    intent = plan_army(sit, attack_gate_open=True)
    assert intent.mode == ArmyMode.PUSH_MAIN
    assert intent.reason == "timing_push_main"
    assert intent.engage_army is True
    assert float(intent.target_pos.x) == 100.0


def test_defend_home_under_threat():
    sit = ArmySituation(
        under_threat=True,
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        own_army_power=10.0,
        unprotected_expos=(VisibleExpo(90.0, 70.0, 0.0),),
        enemy_main_cleared=True,  # threat still wins
        own_roach_count=0,  # thin army — still recall
    )
    intent = plan_army(sit, attack_gate_open=True)
    assert intent.mode == ArmyMode.DEFEND
    assert intent.engage_army is True
    assert float(intent.target_pos.x) == 10.0


def test_ground_only_push_ignores_muta_home_raid():
    """L34: Roach ball with attack gate open keeps PUSH despite Mutas at home."""
    sit = ArmySituation(
        under_threat=True,
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        own_army_power=200.0,
        enemy_army_power=40.0,
        own_roach_count=40,
        own_hydra_count=0,
        enemy_army_counts={"MUTALISK": 8},
    )
    intent = plan_army(sit, attack_gate_open=True)
    assert intent.mode == ArmyMode.PUSH_MAIN
    assert intent.reason in ("superior_push_main", "timing_push_main")
    assert float(intent.target_pos.x) == 100.0


def test_ground_only_push_recalls_home_once_hydras_ready():
    """With enough Hydras we can answer air — home DEFEND is fine."""
    sit = ArmySituation(
        under_threat=True,
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        own_army_power=200.0,
        own_roach_count=40,
        own_hydra_count=8,
    )
    intent = plan_army(sit, attack_gate_open=True)
    assert intent.reason == "home_under_attack"
    assert float(intent.target_pos.x) == 10.0


def test_contain_defend_when_not_superior():
    """Contain tip only while attack gate is still closed."""
    sit = ArmySituation(
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        enemy_natural=(80.0, 50.0),
        own_army_power=40.0,
        enemy_army_power=120.0,
    )
    intent = plan_army(
        sit, attack_gate_open=False, defend_gate_open=True
    )
    assert intent.mode == ArmyMode.DEFEND
    assert float(intent.target_pos.x) == 80.0
    assert intent.detachment_size == 2  # contain scout tip
    assert intent.engage_army is False
    assert intent.hold_pos is None  # combat parks remainder on ramp
    assert intent.rest_forward is False


def test_ling_runby_all_lings_pressure_workers_before_zealot():
    sit = ArmySituation(
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        enemy_natural=(80.0, 50.0),
        enemy_third=(70.0, 90.0),
        own_army_power=40.0,
        enemy_army_power=10.0,
        ling_runby=True,
        enemy_army_counts={},
    )
    intent = plan_army(
        sit, attack_gate_open=False, defend_gate_open=True
    )
    assert intent.reason == "ling_worker_pressure"
    assert intent.detachment_size is None
    assert intent.engage_army is False
    assert intent.force_forward is True
    # Dive the main for probes — not the natural (razed expos stalled there).
    assert float(intent.target_pos.x) == 100.0
    cmd = command_for_army_intent(intent)
    assert cmd is not None
    assert cmd.command_type == CommandType.ATTACK
    assert cmd.detachment_size is None
    assert cmd.force_forward is True


def test_ling_runby_dives_main_until_anti_ling_scouted():
    sit = ArmySituation(
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        enemy_natural=(80.0, 50.0),
        enemy_third=(70.0, 90.0),
        own_army_power=40.0,
        enemy_army_power=10.0,
        ling_runby=True,
        ling_commit_dive=True,
        enemy_army_counts={},
    )
    intent = plan_army(sit, attack_gate_open=False, defend_gate_open=True)
    assert intent.reason == "ling_worker_pressure"
    assert intent.force_forward is True
    assert float(intent.target_pos.x) == 100.0


def test_ling_runby_tip_splits_after_zealot_or_adept():
    """Zealot/Adept → run-by peel (2 tip scout, rest off-path), not a suicide dive."""
    from src.teacher.runby_geometry import dist_point_to_segment

    own = Point2((10.0, 10.0))
    enemy = Point2((100.0, 100.0))
    for counts in ({"ZEALOT": 1}, {"ADEPT": 1}, {"MARINE": 3}, {"ROACH": 2}):
        sit = ArmySituation(
            own_start=(10.0, 10.0),
            enemy_start=(100.0, 100.0),
            enemy_natural=(80.0, 50.0),
            # ≥40 from main so L15 accepts the third as rest park.
            enemy_third=(55.0, 95.0),
            own_army_power=40.0,
            enemy_army_power=10.0,
            ling_runby=True,
            ling_commit_dive=False,
            enemy_army_counts=counts,
        )
        intent = plan_army(sit, attack_gate_open=False, defend_gate_open=True)
        assert intent.reason == "ling_runby_split", counts
        assert intent.detachment_size == 2
        assert intent.rest_forward is True
        assert intent.force_forward is False
        # Off-path third preferred when clear of leave paths + near main.
        assert float(intent.hold_pos.x) == 55.0
        assert float(intent.hold_pos.y) == 95.0
        assert 28.0 <= float(intent.hold_pos.distance_to(enemy)) <= 55.0
        # Tip at the enemy natural; rest off-path near main.
        assert float(intent.target_pos.x) == 80.0
        assert float(intent.target_pos.y) == 50.0
        assert dist_point_to_segment(intent.hold_pos, own, enemy) >= 20.0


def test_ling_runby_tip_split_without_enemy_natural():
    """No expo scouted — still peel; rest off-path, tip nearer the leave path."""
    from src.teacher.runby_geometry import dist_point_to_segment

    sit = ArmySituation(
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        enemy_natural=None,
        enemy_third=(55.0, 95.0),
        own_army_power=40.0,
        enemy_army_power=10.0,
        ling_runby=True,
        ling_commit_dive=False,
        enemy_army_counts={"ZEALOT": 1},
    )
    intent = plan_army(sit, attack_gate_open=False, defend_gate_open=True)
    assert intent.reason == "ling_runby_split"
    assert intent.rest_forward is True
    assert intent.detachment_size == 2
    own = Point2((10.0, 10.0))
    enemy = Point2((100.0, 100.0))
    assert dist_point_to_segment(intent.hold_pos, own, enemy) >= 20.0
    assert 28.0 <= float(intent.hold_pos.distance_to(enemy)) <= 55.0


def test_ling_runby_keeps_diving_when_enemy_expanded_despite_zealot():
    """L5: FE → full-pack flood onto natural — never tip-2 peel."""
    sit = ArmySituation(
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        enemy_natural=(80.0, 50.0),
        enemy_third=(70.0, 90.0),
        own_army_power=40.0,
        enemy_army_power=30.0,
        ling_runby=True,
        ling_commit_dive=False,
        anti_ling_peel_latched=True,
        enemy_expanded=True,
        enemy_army_counts={"ZEALOT": 1},
        # Natural still has a TH — stay on the FE.
        unprotected_expos=(VisibleExpo(x=80.0, y=50.0, defender_power=5.0),),
        known_enemy_buildings=((80.0, 50.0),),
    )
    intent = plan_army(sit, attack_gate_open=True, defend_gate_open=False)
    assert intent.reason == "ling_flood_expanded"
    assert intent.force_forward is True
    assert intent.flood_expanded is True
    assert intent.engage_army is True
    assert intent.detachment_size is None
    assert intent.rest_forward is False
    assert float(intent.target_pos.x) == 80.0
    assert float(intent.target_pos.y) == 50.0


def test_ling_flood_continues_to_main_after_fe_cleared():
    """L26: empty natural + latched FE → push main, do not camp the pad."""
    sit = ArmySituation(
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        enemy_natural=(80.0, 50.0),
        own_army_power=40.0,
        enemy_army_power=0.0,
        ling_runby=True,
        enemy_expanded=True,
        # Main CC still up; natural wiped.
        known_enemy_buildings=((100.0, 100.0),),
        unprotected_expos=(),
    )
    intent = plan_army(sit, attack_gate_open=False, defend_gate_open=False)
    assert intent.reason == "ling_flood_continue_main"
    assert intent.flood_expanded is True
    assert intent.force_forward is True
    assert float(intent.target_pos.x) == 100.0
    assert float(intent.target_pos.y) == 100.0


def test_ling_runby_peel_latch_holds_without_visible_adept():
    sit = ArmySituation(
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        enemy_natural=(80.0, 50.0),
        enemy_third=(70.0, 90.0),
        own_army_power=40.0,
        enemy_army_power=0.0,
        ling_runby=True,
        ling_commit_dive=True,
        anti_ling_peel_latched=True,
        enemy_expanded=False,
        enemy_army_counts={},
    )
    intent = plan_army(sit, attack_gate_open=False, defend_gate_open=True)
    assert intent.reason == "ling_runby_split"
    assert intent.force_forward is False


def test_planner_runby_overrides_home_under_attack():
    """L3: latched peel keeps tip/rest forward when their army hits our base."""
    from src.teacher.runby_geometry import dist_point_to_segment

    sit = ArmySituation(
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        enemy_natural=(80.0, 50.0),
        enemy_third=(70.0, 90.0),
        own_army_power=40.0,
        enemy_army_power=30.0,
        under_threat=True,
        ling_runby=True,
        ling_commit_dive=False,
        anti_ling_peel_latched=True,
        enemy_expanded=False,
        enemy_army_counts={},
    )
    intent = plan_army(sit, attack_gate_open=False, defend_gate_open=True)
    assert intent.reason == "ling_runby_split"
    assert intent.rest_forward is True
    assert intent.force_forward is False
    assert intent.detachment_size == 2
    assert float(intent.target_pos.x) != 10.0 or float(intent.target_pos.y) != 10.0
    own = Point2((10.0, 10.0))
    enemy = Point2((100.0, 100.0))
    assert dist_point_to_segment(intent.hold_pos, own, enemy) >= 20.0
    assert 28.0 <= float(intent.hold_pos.distance_to(enemy)) <= 55.0


def test_home_under_attack_still_recalls_without_ling_runby():
    sit = ArmySituation(
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        enemy_natural=(80.0, 50.0),
        own_army_power=40.0,
        enemy_army_power=30.0,
        under_threat=True,
        ling_runby=False,
    )
    intent = plan_army(sit, attack_gate_open=True, defend_gate_open=True)
    assert intent.reason == "home_under_attack"
    assert float(intent.target_pos.x) == 10.0
    assert float(intent.target_pos.y) == 10.0


def test_ling_runby_peels_to_runby_even_when_already_in_main():
    """1-base Zealot mid mineral-line → tip/run-by, never stay to fight."""
    sit = ArmySituation(
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        enemy_natural=(80.0, 50.0),
        enemy_third=(70.0, 90.0),
        own_army_power=40.0,
        enemy_army_power=15.0,
        ling_runby=True,
        ling_commit_dive=False,
        enemy_expanded=False,
        enemy_army_counts={"ZEALOT": 1},
    )
    intent = plan_army(sit, attack_gate_open=False, defend_gate_open=True)
    assert intent.reason == "ling_runby_split"
    assert intent.force_forward is False
    assert intent.detachment_size == 2
    assert intent.rest_forward is True


def test_ling_runby_keeps_diving_vs_two_marines():
    """A light Marine screen must not tip-split the worker dive."""
    sit = ArmySituation(
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        enemy_natural=(80.0, 50.0),
        enemy_third=(70.0, 90.0),
        own_army_power=40.0,
        enemy_army_power=10.0,
        ling_runby=True,
        enemy_army_counts={"MARINE": 2},
    )
    intent = plan_army(
        sit, attack_gate_open=False, defend_gate_open=True
    )
    assert intent.reason == "ling_worker_pressure"
    assert intent.force_forward is True


def test_ling_runby_never_hold_to_ramp_without_strong_army():
    """Attack gate + not superior must not park lings on own ramp mid-scout."""
    sit = ArmySituation(
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        enemy_natural=(80.0, 50.0),
        own_army_power=20.0,
        enemy_army_power=200.0,
        ling_runby=True,
        enemy_army_counts={},
    )
    intent = plan_army(
        sit, attack_gate_open=True, defend_gate_open=True
    )
    assert intent.mode != ArmyMode.HOLD
    assert intent.reason == "ling_worker_pressure"


def test_post_expand_switch_keeps_ling_dive_not_tip_home():
    """roach_transition after enemy_expanded must still dive, not 2+ramp."""
    sit = ArmySituation(
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        enemy_natural=(80.0, 50.0),
        enemy_third=(70.0, 90.0),
        own_army_power=40.0,
        enemy_army_power=15.0,
        ling_runby=True,  # kernel keeps this True until army_crushed
        enemy_army_counts={},
    )
    # No YAML combat gate after the eco switch — dive must still fire.
    intent = plan_army(
        sit, attack_gate_open=False, defend_gate_open=False
    )
    assert intent.reason == "ling_worker_pressure"
    assert intent.force_forward is True
    assert intent.detachment_size is None
    assert intent.hold_pos is None


def test_kernel_roach_transition_keeps_ling_dive_until_crushed():
    """enemy_expanded → roach_transition must not clear combat mid-scout."""
    switcher = make_switcher("roach_transition")
    kernel = TeacherKernel(switcher=switcher)
    kernel.army_situation = ArmySituation(
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        enemy_natural=(80.0, 50.0),
        enemy_third=(70.0, 90.0),
        own_army_power=40.0,
        enemy_army_power=15.0,
        enemy_army_counts={},
    )
    world = WorldState(
        minerals=300,
        vespene=0,
        larva=4,
        supply_left=20,
        unit_counts={"DRONE": 12, "ZERGLING": 12},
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

    kernel.scout.army_crushed = True
    crushed = kernel.step(world)
    assert crushed.army_intent is not None
    assert crushed.army_intent.reason != "ling_worker_pressure"
    assert crushed.army_intent.force_forward is False


def test_kernel_peels_to_runby_when_zealot_appears_mid_dive():
    """1-base Zealot while diving → tip/run-by (distract then leave, no army fight)."""
    switcher = make_switcher("ling_rush")
    kernel = TeacherKernel(switcher=switcher)
    kernel.scout.enemy_army_counts = {"ZEALOT": 1}
    kernel.army_situation = ArmySituation(
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        enemy_natural=(80.0, 50.0),
        enemy_third=(70.0, 90.0),
        own_army_power=40.0,
        enemy_army_power=15.0,
        enemy_army_counts={"ZEALOT": 1},
    )
    world = WorldState(
        minerals=100,
        vespene=50,
        larva=3,
        supply_left=10,
        unit_counts={"DRONE": 14, "ZERGLING": 12},
        structure_counts={"HATCHERY": 1, "SPAWNINGPOOL": 1, "EXTRACTOR": 1},
        townhall_count=1,
        game_loop=1500,
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        enemy_natural=(80.0, 50.0),
        enemy_third=(70.0, 90.0),
    )
    result = kernel.step(world)
    assert result.army_intent is not None
    assert result.army_intent.reason == "ling_runby_split"
    assert result.army_intent.force_forward is False


def test_kernel_keeps_runby_when_adept_leaves_vision():
    """L3 latch: FoW after Adept must not re-enable full-pack dive."""
    switcher = make_switcher("roach_contain")
    kernel = TeacherKernel(switcher=switcher)
    kernel.scout.enemy_hard_defense = True
    kernel.scout.enemy_army_counts = {}  # Adept left vision
    kernel.army_situation = ArmySituation(
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        enemy_natural=(80.0, 50.0),
        enemy_third=(70.0, 90.0),
        own_army_power=40.0,
        enemy_army_power=0.0,
        enemy_army_counts={},
        ling_runby=True,
        ling_commit_dive=True,  # would dive without latch
    )
    world = WorldState(
        minerals=200,
        vespene=50,
        larva=3,
        supply_left=10,
        unit_counts={"DRONE": 16, "ZERGLING": 8},
        structure_counts={"HATCHERY": 1, "SPAWNINGPOOL": 1, "EXTRACTOR": 1},
        townhall_count=1,
        game_loop=2000,
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        enemy_natural=(80.0, 50.0),
        enemy_third=(70.0, 90.0),
        enemy_army_counts={},
    )
    result = kernel.step(world)
    assert result.army_intent is not None
    assert result.army_intent.reason == "ling_runby_split"
    assert result.army_intent.force_forward is False


def test_kernel_roach_contain_tip_splits_vs_zealot():
    """Contain leftovers peel to tip/3rd on Zealot — do not suicide-dive."""
    switcher = make_switcher("roach_contain")
    kernel = TeacherKernel(switcher=switcher)
    kernel.scout.enemy_army_counts = {"ZEALOT": 1}
    kernel.army_situation = ArmySituation(
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        enemy_natural=(80.0, 50.0),
        enemy_third=(55.0, 95.0),
        own_army_power=40.0,
        enemy_army_power=30.0,
        enemy_army_counts={"ZEALOT": 1},
    )
    world = WorldState(
        minerals=300,
        vespene=50,
        larva=4,
        supply_left=20,
        unit_counts={"DRONE": 16, "ZERGLING": 12},
        structure_counts={"HATCHERY": 1, "SPAWNINGPOOL": 1, "EXTRACTOR": 1},
        townhall_count=1,
        game_loop=2000,
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        enemy_natural=(80.0, 50.0),
        enemy_third=(55.0, 95.0),
    )
    result = kernel.step(world)
    assert result.army_intent is not None
    assert result.army_intent.reason == "ling_runby_split"
    assert result.army_intent.rest_forward is True
    # Tip at the enemy natural; rest near main off leave path.
    assert float(result.army_intent.target_pos.x) == 80.0
    assert float(result.army_intent.target_pos.y) == 50.0
    assert float(result.army_intent.hold_pos.x) == 55.0
    assert 28.0 <= float(
        result.army_intent.hold_pos.distance_to(Point2((100.0, 100.0)))
    ) <= 55.0


def test_harass_expo_sends_at_least_twelve():
    from src.teacher.army_planner import HARASS_EXPO_DETACHMENT, VisibleExpo

    sit = ArmySituation(
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        own_army_power=80.0,
        enemy_army_power=200.0,
        own_roach_count=12,
        own_ling_count=20,
        unprotected_expos=(VisibleExpo(x=90.0, y=70.0, defender_power=5.0),),
    )
    intent = plan_army(sit, attack_gate_open=False)
    assert intent.mode == ArmyMode.HARASS_EXPO
    assert intent.detachment_size == HARASS_EXPO_DETACHMENT
    assert intent.detachment_size >= 12


def test_apply_army_intent_sets_engage_flag():
    standing = [
        Command(
            command_type=CommandType.ATTACK,
            target_pos=Point2((100.0, 100.0)),
        )
    ]
    intent = plan_army(
        ArmySituation(
            own_start=(10.0, 10.0),
            enemy_start=(100.0, 100.0),
            own_army_power=200.0,
            enemy_army_power=20.0,
        ),
        attack_gate_open=True,
    )
    out = apply_army_intent(intent, standing)
    atk = [c for c in out if c.command_type == CommandType.ATTACK]
    assert len(atk) == 1
    assert atk[0].engage_army is True


def test_kernel_contain_upgrades_open_gate_at_20():
    """L20: contain + L19 upgrades + ≥20 Roaches full-pushes (not tip-12)."""
    switcher = make_switcher("roach_contain")
    kernel = TeacherKernel(switcher=switcher)
    kernel.army_situation = ArmySituation(
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        enemy_natural=(80.0, 50.0),
        own_army_power=250.0,
        enemy_army_power=60.0,
        own_roach_count=22,
        unprotected_expos=(
            VisibleExpo(x=80.0, y=50.0, defender_power=5.0),
        ),
    )
    world = WorldState(
        minerals=800,
        vespene=400,
        larva=4,
        supply_left=40,
        supply_used=120,
        unit_counts={"DRONE": 40, "QUEEN": 2, "ROACH": 22},
        structure_counts={
            "HATCHERY": 2,
            "LAIR": 1,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 2,
            "ROACHWARREN": 1,
        },
        townhall_count=2,
        upgrades={
            "GLIALRECONSTITUTION",
            "BURROW",
            "TUNNELINGCLAWS",
        },
        game_loop=9000,
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        enemy_natural=(80.0, 50.0),
    )
    result = kernel.step(world)
    assert result.army_intent is not None
    assert result.army_intent.mode == ArmyMode.PUSH_MAIN
    assert result.army_intent.reason != "unprotected_expo"
    assert result.army_intent.detachment_size is None
    assert result.army_intent.engage_army is True
    assert kernel.scout.roach_push_latched is True


def test_kernel_contain_rebuild_after_crush_pushes_with_upgrades():
    """L20: after crush clears latch, upgrades + ≥20 rebuild must re-push."""
    switcher = make_switcher("roach_contain")
    kernel = TeacherKernel(switcher=switcher)
    kernel.scout.roach_push_latched = False
    kernel.scout.army_crushed = True
    kernel.army_situation = ArmySituation(
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        enemy_natural=(80.0, 50.0),
        own_army_power=220.0,
        enemy_army_power=90.0,
        own_roach_count=22,
        unprotected_expos=(
            VisibleExpo(x=80.0, y=50.0, defender_power=5.0),
        ),
    )
    world = WorldState(
        minerals=2000,
        vespene=500,
        larva=4,
        supply_left=50,
        supply_used=110,
        unit_counts={"DRONE": 45, "QUEEN": 2, "ROACH": 22},
        structure_counts={
            "HATCHERY": 2,
            "LAIR": 1,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 2,
            "ROACHWARREN": 1,
        },
        townhall_count=2,
        upgrades={
            "GLIALRECONSTITUTION",
            "BURROW",
            "TUNNELINGCLAWS",
        },
        game_loop=11000,
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        enemy_natural=(80.0, 50.0),
    )
    result = kernel.step(world)
    assert result.army_intent is not None
    assert result.army_intent.mode == ArmyMode.PUSH_MAIN
    assert result.army_intent.reason != "unprotected_expo"
    assert kernel.scout.roach_push_latched is True


def test_kernel_contain_attack_gate_at_40_roaches():
    """L20: contain opens full push at 40 Roaches (not tip-12 expo)."""
    switcher = make_switcher("roach_contain")
    kernel = TeacherKernel(switcher=switcher)
    kernel.army_situation = ArmySituation(
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        enemy_natural=(80.0, 50.0),
        own_army_power=400.0,
        enemy_army_power=50.0,
        own_roach_count=40,
        unprotected_expos=(
            VisibleExpo(x=80.0, y=50.0, defender_power=5.0),
        ),
    )
    world = WorldState(
        minerals=2000,
        vespene=200,
        larva=4,
        supply_left=20,
        supply_used=160,
        unit_counts={"DRONE": 40, "QUEEN": 2, "ROACH": 40},
        structure_counts={
            "HATCHERY": 2,
            "LAIR": 1,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 2,
            "ROACHWARREN": 1,
        },
        townhall_count=2,
        game_loop=9000,
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        enemy_natural=(80.0, 50.0),
    )
    result = kernel.step(world)
    assert result.army_intent is not None
    assert result.army_intent.mode == ArmyMode.PUSH_MAIN
    assert result.army_intent.detachment_size is None
    assert result.army_intent.engage_army is True


def test_kernel_contain_attack_gate_when_supply_blocked():
    """L20: 200/200 with ≥20 Roaches must full-push (old 60 gate never fired)."""
    switcher = make_switcher("roach_contain")
    kernel = TeacherKernel(switcher=switcher)
    kernel.army_situation = ArmySituation(
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        enemy_natural=(80.0, 50.0),
        own_army_power=300.0,
        enemy_army_power=80.0,
        unprotected_expos=(
            VisibleExpo(x=80.0, y=50.0, defender_power=5.0),
        ),
    )
    world = WorldState(
        minerals=5000,
        vespene=50,
        larva=0,
        supply_left=0,
        supply_used=200,
        supply_cap=200,
        unit_counts={"DRONE": 60, "QUEEN": 3, "ROACH": 55},
        structure_counts={
            "HATCHERY": 2,
            "LAIR": 1,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 3,
            "ROACHWARREN": 1,
        },
        townhall_count=3,
        game_loop=12000,
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        enemy_natural=(80.0, 50.0),
    )
    result = kernel.step(world)
    assert result.army_intent is not None
    assert result.army_intent.mode == ArmyMode.PUSH_MAIN
    assert result.army_intent.detachment_size is None
    assert result.army_intent.engage_army is True


def test_kernel_transition_attack_gate_when_supply_blocked():
    """L20: roach_transition must not HOLD at home through Claws while maxed."""
    switcher = make_switcher("roach_transition")
    kernel = TeacherKernel(switcher=switcher)
    kernel.army_situation = ArmySituation(
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        enemy_natural=(80.0, 50.0),
        own_army_power=300.0,
        enemy_army_power=80.0,
        own_roach_count=40,
    )
    # Upgrades incomplete — previously transition waited forever at 200/200.
    world = WorldState(
        minerals=5000,
        vespene=400,
        larva=0,
        supply_left=0,
        supply_used=200,
        supply_cap=200,
        unit_counts={"DRONE": 50, "QUEEN": 3, "ROACH": 40},
        structure_counts={
            "HATCHERY": 3,
            "LAIR": 1,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 2,
            "ROACHWARREN": 1,
        },
        townhall_count=3,
        upgrades={"GLIALRECONSTITUTION"},  # missing Burrow + Claws
        game_loop=12000,
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        enemy_natural=(80.0, 50.0),
    )
    result = kernel.step(world)
    assert result.army_intent is not None
    assert result.army_intent.mode == ArmyMode.PUSH_MAIN
    assert result.army_intent.engage_army is True
    assert kernel.scout.roach_push_latched is True


def test_world_ready_roach_counts_burrowed():
    world = WorldState(unit_counts={"ROACH": 10, "ROACHBURROWED": 5})
    assert world.ready("ROACH") == 15


def test_kernel_roach_push_latch_survives_roach_dip():
    """L20: after gate opens, dipping below 40 must not revive tip-12."""
    switcher = make_switcher("roach_contain")
    kernel = TeacherKernel(switcher=switcher)
    kernel.army_situation = ArmySituation(
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        enemy_natural=(80.0, 50.0),
        own_army_power=400.0,
        enemy_army_power=50.0,
        unprotected_expos=(
            VisibleExpo(x=80.0, y=50.0, defender_power=5.0),
        ),
    )
    base = dict(
        minerals=2000,
        vespene=200,
        larva=4,
        supply_left=20,
        supply_used=160,
        structure_counts={
            "HATCHERY": 2,
            "LAIR": 1,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 2,
            "ROACHWARREN": 1,
        },
        townhall_count=2,
        game_loop=9000,
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        enemy_natural=(80.0, 50.0),
    )
    opened = kernel.step(
        WorldState(
            **base,
            unit_counts={"DRONE": 40, "QUEEN": 2, "ROACH": 42},
        )
    )
    assert opened.army_intent is not None
    assert opened.army_intent.mode == ArmyMode.PUSH_MAIN
    assert kernel.scout.roach_push_latched is True

    dipped = kernel.step(
        WorldState(
            **base,
            unit_counts={"DRONE": 40, "QUEEN": 2, "ROACH": 28},
        )
    )
    assert dipped.army_intent is not None
    assert dipped.army_intent.mode == ArmyMode.PUSH_MAIN
    assert dipped.army_intent.detachment_size is None
    assert dipped.army_intent.reason != "unprotected_expo"
    assert kernel.scout.roach_push_latched is True


def test_kernel_roach_push_latch_clears_when_wiped():
    switcher = make_switcher("roach_contain")
    kernel = TeacherKernel(switcher=switcher)
    kernel.scout.roach_push_latched = True
    kernel.army_situation = ArmySituation(
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        enemy_natural=(80.0, 50.0),
        own_army_power=10.0,
        enemy_army_power=50.0,
        unprotected_expos=(
            VisibleExpo(x=80.0, y=50.0, defender_power=5.0),
        ),
    )
    result = kernel.step(
        WorldState(
            minerals=500,
            vespene=50,
            larva=2,
            supply_left=50,
            supply_used=80,
            unit_counts={"DRONE": 40, "QUEEN": 2, "ROACH": 3},
            structure_counts={
                "HATCHERY": 2,
                "SPAWNINGPOOL": 1,
                "ROACHWARREN": 1,
            },
            townhall_count=2,
            game_loop=10000,
            own_start=(10.0, 10.0),
            enemy_start=(100.0, 100.0),
            enemy_natural=(80.0, 50.0),
        )
    )
    assert kernel.scout.roach_push_latched is False
    assert result.army_intent is not None
    # Gate cleared → not a full push (expo tip or contain tip / hold).
    assert result.army_intent.mode != ArmyMode.PUSH_MAIN
    assert result.army_intent.engage_army is not True or (
        result.army_intent.detachment_size is not None
    )


def test_kernel_roach_transition_push_after_upgrades():
    """L19: 20 Roaches + Glial/Burrow/Claws → full-army push (not tip/rest)."""
    switcher = make_switcher("roach_transition")
    kernel = TeacherKernel(switcher=switcher)
    kernel.army_situation = ArmySituation(
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        own_army_power=300.0,
        enemy_army_power=20.0,
    )
    world = WorldState(
        minerals=500,
        vespene=200,
        larva=4,
        supply_left=30,
        unit_counts={"DRONE": 35, "QUEEN": 2, "ROACH": 20, "ZERGLING": 4},
        structure_counts={
            "HATCHERY": 2,
            "LAIR": 1,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
            "ROACHWARREN": 1,
        },
        townhall_count=2,
        upgrades={
            "GLIALRECONSTITUTION",
            "BURROW",
            "TUNNELINGCLAWS",
        },
        game_loop=8000,
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
    )
    result = kernel.step(world)
    assert result.army_intent is not None
    assert result.army_intent.mode == ArmyMode.PUSH_MAIN
    assert result.army_intent.reason in (
        "superior_push_main",
        "timing_push_main",
    )
    assert result.army_intent.rest_forward is False
    assert result.army_intent.force_forward is False
    atk = [c for c in result.standing if c.command_type == CommandType.ATTACK]
    assert atk
    assert atk[0].engage_army is True


def test_kernel_roach_transition_keeps_runby_before_upgrades():
    """L19: 20 Roaches without the upgrade suite → leftover lings stay on run-by."""
    switcher = make_switcher("roach_transition")
    kernel = TeacherKernel(switcher=switcher)
    kernel.scout.enemy_hard_defense = True
    kernel.scout.enemy_army_counts = {"ZEALOT": 2}
    kernel.army_situation = ArmySituation(
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        enemy_natural=(80.0, 50.0),
        own_army_power=80.0,
        enemy_army_power=40.0,
        enemy_army_counts={"ZEALOT": 2},
    )
    world = WorldState(
        minerals=400,
        vespene=100,
        larva=4,
        supply_left=30,
        unit_counts={"DRONE": 20, "QUEEN": 2, "ROACH": 20, "ZERGLING": 6},
        structure_counts={
            "HATCHERY": 2,
            "LAIR": 1,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
            "ROACHWARREN": 1,
        },
        townhall_count=2,
        upgrades={"GLIALRECONSTITUTION"},  # missing Burrow + Claws
        game_loop=7000,
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        enemy_natural=(80.0, 50.0),
    )
    result = kernel.step(world)
    assert result.army_intent is not None
    assert result.army_intent.reason == "ling_runby_split"
    assert result.army_intent.rest_forward is True


def test_kernel_timing_push_even_when_weaker():
    """L19: upgrade gate open → commit full push (no superior hold)."""
    switcher = make_switcher("roach_transition")
    kernel = TeacherKernel(switcher=switcher)
    kernel.army_situation = ArmySituation(
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        own_army_power=30.0,
        enemy_army_power=200.0,
        remembered_enemy_power=200.0,
    )
    world = WorldState(
        minerals=500,
        vespene=200,
        larva=4,
        supply_left=30,
        unit_counts={"DRONE": 35, "QUEEN": 2, "ROACH": 20},
        structure_counts={
            "HATCHERY": 2,
            "LAIR": 1,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
            "ROACHWARREN": 1,
        },
        townhall_count=2,
        upgrades={
            "GLIALRECONSTITUTION",
            "BURROW",
            "TUNNELINGCLAWS",
        },
        game_loop=8000,
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
    )
    result = kernel.step(world)
    assert result.army_intent is not None
    assert result.army_intent.mode == ArmyMode.PUSH_MAIN
    assert result.army_intent.reason == "timing_push_main"
    atk = [c for c in result.standing if c.command_type == CommandType.ATTACK]
    assert atk and atk[0].engage_army is True


def test_kernel_bane_holds_attack_before_hooks():
    """L39/L41: before Hooks → tip-home scout, never Baneling push."""
    switcher = make_switcher("bane_transition")
    kernel = TeacherKernel(switcher=switcher)
    kernel.army_situation = ArmySituation(
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        enemy_natural=(80.0, 50.0),
        own_army_power=80.0,
        enemy_army_power=40.0,
        anti_ling_peel_latched=True,
        enemy_army_counts={"MARINE": 6},
    )
    world = WorldState(
        minerals=400,
        vespene=250,
        larva=4,
        supply_left=30,
        unit_counts={
            "DRONE": 19,
            "QUEEN": 1,
            "ZERGLING": 40,
            "BANELING": 20,
        },
        structure_counts={
            "HATCHERY": 2,
            "LAIR": 1,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 1,
            "BANELINGNEST": 1,
        },
        townhall_count=2,
        upgrades={"ZERGLINGMOVEMENTSPEED"},  # no Hooks yet
        game_loop=5000,
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        enemy_natural=(80.0, 50.0),
    )
    result = kernel.step(world)
    assert result.army_intent is not None
    assert result.army_intent.mode != ArmyMode.PUSH_MAIN
    assert result.army_intent.reason == "bane_tip_scout"
    assert result.army_intent.detachment_size == 2


def test_kernel_bane_holds_attack_before_army_size():
    """L39: Hooks done but &lt;60 army bodies → tip-home, not push."""
    switcher = make_switcher("bane_transition")
    kernel = TeacherKernel(switcher=switcher)
    kernel.army_situation = ArmySituation(
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        own_army_power=80.0,
        enemy_army_power=40.0,
    )
    world = WorldState(
        minerals=400,
        vespene=250,
        larva=4,
        supply_left=30,
        unit_counts={
            "DRONE": 22,
            "QUEEN": 2,
            "ZERGLING": 20,
            "BANELING": 10,
        },
        structure_counts={
            "HATCHERY": 2,
            "LAIR": 1,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 2,
            "BANELINGNEST": 1,
        },
        townhall_count=2,
        upgrades={"ZERGLINGMOVEMENTSPEED", "CENTRIFICALHOOKS"},
        game_loop=7000,
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
    )
    result = kernel.step(world)
    assert result.army_intent is not None
    assert result.army_intent.mode != ArmyMode.PUSH_MAIN
    assert result.army_intent.reason == "bane_tip_scout"


def test_kernel_bane_opens_attack_after_hooks_and_army():
    """L39: Hooks + ≥60 Ling/Bane bodies → full push."""
    switcher = make_switcher("bane_transition")
    kernel = TeacherKernel(switcher=switcher)
    kernel.army_situation = ArmySituation(
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        own_army_power=120.0,
        enemy_army_power=40.0,
    )
    world = WorldState(
        minerals=400,
        vespene=250,
        larva=4,
        supply_left=30,
        unit_counts={
            "DRONE": 22,
            "QUEEN": 2,
            "ZERGLING": 50,
            "BANELING": 12,
        },
        structure_counts={
            "HATCHERY": 2,
            "LAIR": 1,
            "SPAWNINGPOOL": 1,
            "EXTRACTOR": 2,
            "BANELINGNEST": 1,
        },
        townhall_count=2,
        upgrades={"ZERGLINGMOVEMENTSPEED", "CENTRIFICALHOOKS"},
        game_loop=7000,
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
    )
    result = kernel.step(world)
    assert result.army_intent is not None
    assert result.army_intent.mode == ArmyMode.PUSH_MAIN
    assert result.army_intent.engage_army is True


def test_bane_wave_rebuilds_when_army_low():
    """L42: Hooks done, Ling+Baneling bodies &lt;10, not superior → rebuild."""
    from src.teacher.army_planner import plan_army

    sit = ArmySituation(
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        own_army_power=10.0,
        enemy_army_power=80.0,
        own_ling_count=4,
        own_baneling_count=2,
        bane_wave_mode=True,
    )
    intent = plan_army(sit, attack_gate_open=True)
    assert intent.reason == "bane_wave_rebuild"
    assert intent.mode == ArmyMode.DEFEND
    assert intent.engage_army is False


def test_bane_wave_stays_when_superior_or_army_ok():
    """L42: superior or ≥10 bodies (incl. 4 Lings + 12 Banelings) → push."""
    from src.teacher.army_planner import plan_army

    thin_but_strong = ArmySituation(
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        own_army_power=100.0,
        enemy_army_power=20.0,
        own_ling_count=4,
        own_baneling_count=2,
        bane_wave_mode=True,
    )
    assert plan_army(thin_but_strong, attack_gate_open=True).mode == ArmyMode.PUSH_MAIN

    fat = ArmySituation(
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        own_army_power=40.0,
        enemy_army_power=80.0,
        own_ling_count=4,
        own_baneling_count=12,
        bane_wave_mode=True,
    )
    assert plan_army(fat, attack_gate_open=True).mode == ArmyMode.PUSH_MAIN


def test_bane_tip_home_intent_refills_two():
    """L41: tip detachment stays size 2 so combat refills dead scouts."""
    from src.teacher.army_planner import _bane_tip_home_intent

    sit = ArmySituation(
        own_start=(10.0, 10.0),
        enemy_start=(100.0, 100.0),
        bane_tip_home=True,
    )
    from sc2.position import Point2

    intent = _bane_tip_home_intent(
        sit, enemy=Point2((100.0, 100.0)), own=Point2((10.0, 10.0))
    )
    assert intent.detachment_size == 2
    assert intent.reason == "bane_tip_scout"
    assert intent.hold_pos is not None
    assert intent.hold_pos.distance_to(Point2((10.0, 10.0))) > 5.0
