#!/usr/bin/env python3
"""
Combat-focused analysis of TeacherBot loss replays (python-sc2 Observer).

Samples army contact, builds engagement windows, reads **in-game chat**
(Teacher combat intent / strategy switches), writes JSON + Markdown reports.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import re
import sys
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Engagement heuristics
SAMPLE_EVERY_LOOPS = 16  # ~1s at faster
COMBAT_SAMPLE_EVERY_LOOPS = 4  # ~0.18s, enough to see weapon cooldown
ECONOMY_SAMPLE_EVERY_LOOPS = 8  # ~0.36s, enough to see cargo pickup and return
ECONOMY_STUCK_S = 4.0
ECONOMY_GATHER_STUCK_S = 6.0
ECONOMY_BASE_RADIUS = 15.0
ECONOMY_LOCAL_PATCH_RADIUS = 12.0
MINERAL_CARRY_AMOUNT = 5
HIGH_YIELD_CARRY_AMOUNT = 7
GAS_CARRY_AMOUNT = 4
CURVE_EVERY_LOOPS = 112  # ~5s
HEAVY_LOSS_HP = 200.0
HEAVY_LOSS_ARMY_DROP = 6
COMBAT_WINDOW_PAD_S = 2.0
COMBAT_CONTACT_TAIL_S = 4.0
COMPOSITION_EVERY_S = 30.0  # own unit census, including workers and structures
MIN_OWN_ARMY = 6
CONTACT_RADIUS = 15.0
ENGAGE_END_GRACE_S = 4.0
STRUCTURE_PROXIMITY = 8.0
UNDERDOG_FRAC = 0.40
SIEGE_WHILE_ARMY_FRAC = 0.30
IDLE_WITH_ARMY_S = 30.0
IDLE_MIN_ARMY = 12
# Soft mineral saturation used by SpeedMiningController (gas separate).
MAX_MINERAL_WORKERS_PER_BASE = 16
# E4: local field nearly empty (matches mining_controller._LOW_MINERAL_FIELD).
LOW_MINERAL_FIELD = 100.0
DEPLETED_NO_EXPAND_S = 45.0
# Flag when average idle workers stay this high for this long.
IDLE_WORKERS_S = 45.0
IDLE_WORKERS_MIN = 6
# Wandering / non-mining workers (move orders still look "busy").
UNPRODUCTIVE_WORKERS_S = 30.0
UNPRODUCTIVE_WORKERS_MIN = 4
SURPLUS_WORKERS_MARGIN = 4  # above 16*bases + gas allowance
# Drones parked at a still-building Hatch while ready mains under-mine (E2).
BUILDING_HATCH_WORKER_RADIUS = 12.0
PREMATURE_EXPAND_MIN_WORKERS = 2
PREMATURE_EXPAND_S = 15.0
# Soft underfill: below this mineral miners per ready base while expo morphs.
PREMATURE_EXPAND_READY_MINERS_PER_BASE = 12
# Bank skew: floating one resource while the other is near empty.
BANK_SKEW_S = 45.0
BANK_HIGH = 400
BANK_LOW = 75
# Dual floating bank (both high) — spending failure; skew flags miss this.
FLOATING_BANK_S = 45.0
FLOATING_BANK_MINERALS = 1500
FLOATING_BANK_GAS = 800
# End-game / peak red flag even without a long sustained window.
FLOATING_BANK_PEAK_MINERALS = 3000
FLOATING_BANK_PEAK_GAS = 1500
# Mid-game tech expected once gas is flowing / army is large.
TECH_CHECK_T = 240.0  # 4:00
NO_ATTACK_ARMY = 12
NO_ATTACK_S = 90.0
SCOUT_HOME_RADIUS = 35.0
NO_SCOUT_S = 120.0
# Post-switch expand-first BO (roach_contain / roach_transition).
_EXPAND_FIRST_SWITCHES = frozenset({"roach_contain", "roach_transition"})
# Keep in sync with milestones.ROACH_TRANSITION_PRE_EXPAND_DRONES.
_PRE_EXPAND_DRONE_CAP = 12
_POST_SWITCH_ONE_BASE_S = 25.0  # still 1-base this long after switch
_POST_SWITCH_DRONES_GAINED = 2  # drones trained on 1-base after switch
_POST_SWITCH_GAS_BEFORE_EXPAND_S = 15.0
# G14 / dual-gas / Claws / home-guard (see GAS_SCENARIOS + COMBAT_SCENARIOS).
_G14_MINERAL_BANK = 500
_G14_GAS_BLEED_S = 30.0
_DUAL_GAS_STALL_S = 45.0
_HOME_RAID_RADIUS = 14.0  # match StubCombatController home-guard contact
_HOME_GUARD_SOFT_LOCK_S = 8.0
_HOME_GUARD_MOVE_ONLY_MIN = 2
# L32 Torches: early ling pack soft-locked on move below enemy ramp under bio.
_APPROACH_MAIN_MIN = 16.0  # outside the mineral line / deep main
_APPROACH_MAIN_MAX = 50.0  # still on the approach / staging ring
_STAGING_SOFT_LOCK_MIN_DIVERS = 4
_STAGING_SOFT_LOCK_S = 6.0
_STAGING_SOFT_LOCK_EARLY_T = 300.0
_STAGING_SOFT_LOCK_OWN_HP = 40.0
_STAGING_SOFT_LOCK_ENEMY_HP_MAX = 5.0
_CLAWS_UNUSED_HP_LOST = 200.0
_CLAWS_UNUSED_MIN_ROACHES = 8
_TIP12_ROACH_WAVE = 20
_L34_PUSH_ROACHES = 12
_L34_AIR_TYPES = frozenset({"MUTALISK", "BROODLORD", "CORRUPTOR", "VIPER"})

DEFAULT_REPLAY_DIR = ROOT / "replays" / "teacher_matrix"
DEFAULT_OUT_DIR = ROOT / "artifacts" / "teacher_matrix" / "combat"

# Replay UI starts at 1x ("Faster"). Each increase steps 1x → 2x → 4x → 8x.
REPLAY_PLAYBACK_SPEED = 8
_REPLAY_SPEED_STEPS = (1, 2, 4, 8)


def replay_speed_increase_count(target: int = REPLAY_PLAYBACK_SPEED) -> int:
    """How many '+' presses raise default 1x playback to ``target`` (2, 4, or 8)."""
    if target not in _REPLAY_SPEED_STEPS:
        raise ValueError(f"Replay playback speed must be one of {_REPLAY_SPEED_STEPS}, got {target}")
    return _REPLAY_SPEED_STEPS.index(target)


def _sc2_hwnd_for_pid(pid: int) -> int:
    """Visible top-level window owned by the analyzer's StarCraft II process."""
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.windll.user32
    found: List[int] = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def _callback(hwnd: int, _lparam: int) -> bool:
        owner = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(owner))
        if int(owner.value) == int(pid) and user32.IsWindowVisible(hwnd):
            found.append(int(hwnd))
            return False
        return True

    user32.EnumWindows(_callback, 0)
    return found[0] if found else 0


def _send_replay_speed_increase() -> None:
    """Press numpad + (layout-independent replay speed-up)."""
    import ctypes
    from ctypes import wintypes

    vk_add = 0x6B
    keyeventf_keyup = 0x0002
    input_keyboard = 1
    ulong_ptr = ctypes.c_ulonglong if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_ulong

    class _MouseInput(ctypes.Structure):
        _fields_ = [
            ("dx", wintypes.LONG),
            ("dy", wintypes.LONG),
            ("mouseData", wintypes.DWORD),
            ("dwFlags", wintypes.DWORD),
            ("time", wintypes.DWORD),
            ("dwExtraInfo", ulong_ptr),
        ]

    class _KeybdInput(ctypes.Structure):
        _fields_ = [
            ("wVk", wintypes.WORD),
            ("wScan", wintypes.WORD),
            ("dwFlags", wintypes.DWORD),
            ("time", wintypes.DWORD),
            ("dwExtraInfo", ulong_ptr),
        ]

    class _HardwareInput(ctypes.Structure):
        _fields_ = [
            ("uMsg", wintypes.DWORD),
            ("wParamL", wintypes.WORD),
            ("wParamH", wintypes.WORD),
        ]

    class _InputUnion(ctypes.Union):
        _fields_ = [("mi", _MouseInput), ("ki", _KeybdInput), ("hi", _HardwareInput)]

    class _Input(ctypes.Structure):
        _fields_ = [("type", wintypes.DWORD), ("union", _InputUnion)]

    scan = ctypes.windll.user32.MapVirtualKeyW(vk_add, 0)
    down = _Input(type=input_keyboard, union=_InputUnion(ki=_KeybdInput(vk_add, scan, 0, 0, 0)))
    up = _Input(
        type=input_keyboard,
        union=_InputUnion(ki=_KeybdInput(vk_add, scan, keyeventf_keyup, 0, 0)),
    )
    ctypes.windll.user32.SendInput(1, ctypes.byref(down), ctypes.sizeof(_Input))
    ctypes.windll.user32.SendInput(1, ctypes.byref(up), ctypes.sizeof(_Input))


def _focus_sc2_window(hwnd: int) -> bool:
    """Bring the analyzer's StarCraft II window to the foreground."""
    import ctypes
    import time
    from ctypes import wintypes

    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32
    user32.ShowWindow(hwnd, 9)  # SW_RESTORE
    if int(user32.GetForegroundWindow()) == int(hwnd):
        return True

    fg = user32.GetForegroundWindow()
    current = kernel32.GetCurrentThreadId()
    fg_thread = user32.GetWindowThreadProcessId(fg, None) if fg else 0
    target_thread = user32.GetWindowThreadProcessId(hwnd, None)
    if fg_thread:
        user32.AttachThreadInput(current, fg_thread, True)
    if target_thread:
        user32.AttachThreadInput(current, target_thread, True)
    user32.BringWindowToTop(hwnd)
    user32.SetForegroundWindow(hwnd)
    if fg_thread:
        user32.AttachThreadInput(current, fg_thread, False)
    if target_thread:
        user32.AttachThreadInput(current, target_thread, False)
    time.sleep(0.05)
    if int(user32.GetForegroundWindow()) == int(hwnd):
        return True

    rect = wintypes.RECT()
    if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
        return False
    user32.SetCursorPos(int(rect.left) + 80, int(rect.top) + 12)
    user32.mouse_event(0x0002, 0, 0, 0, 0)
    user32.mouse_event(0x0004, 0, 0, 0, 0)
    time.sleep(0.08)
    return int(user32.GetForegroundWindow()) == int(hwnd)


def apply_replay_playback_speed(
    pid: Optional[int],
    *,
    target: int = REPLAY_PLAYBACK_SPEED,
) -> bool:
    """
    Set observer playback to ``target`` (default 8x) on the analyzer's SC2 window.

    Returns True once the speed-up keys were sent to that window.
    """
    import sys
    import time

    if sys.platform != "win32" or not pid:
        return False
    presses = replay_speed_increase_count(target)
    if presses <= 0:
        return True

    import ctypes

    hwnd = _sc2_hwnd_for_pid(int(pid))
    if not hwnd:
        return False
    if not _focus_sc2_window(hwnd):
        return False
    if int(ctypes.windll.user32.GetForegroundWindow()) != int(hwnd):
        return False
    for _ in range(presses):
        _send_replay_speed_increase()
        time.sleep(0.08)
    return True

_TECH_STRUCTURES = frozenset(
    {
        "BANELINGNEST",
        "ROACHWARREN",
        "SPAWNINGPOOL",
        "LAIR",
        "HIVE",
        "EVOLUTIONCHAMBER",
        "HYDRALISKDEN",
        "SPIRE",
        "EXTRACTOR",
        "HATCHERY",
    }
)


@dataclass
class Sample:
    t: float
    loop: int
    own_army_n: int
    enemy_combat_n: int
    own_workers: int
    own_bases: int
    idle_workers: int
    own_comp: Dict[str, int]
    enemy_comp: Dict[str, int]
    own_hp: float
    enemy_hp: float
    contact: bool
    local_own: int
    local_enemy: int
    near_structure_own: int
    own_cx: Optional[float]
    own_cy: Optional[float]
    enemy_cx: Optional[float]
    enemy_cy: Optional[float]
    dist_to_enemy_main: Optional[float]
    minerals: int = 0
    vespene: int = 0
    supply_used: int = 0
    supply_cap: int = 0
    structures: Dict[str, int] = field(default_factory=dict)
    overlord_n: int = 0
    overlord_min_dist_enemy: Optional[float] = None
    # Economy saturation / thrash (gas mining effectiveness).
    extractors: int = 0
    workers_on_gas: int = 0
    workers_on_minerals: int = 0
    unproductive_workers: int = 0  # idle + wandering (move, not mining)
    gas_target_switches: int = 0  # vs previous sample
    # Completed upgrade names (UpgradeId.name upper), e.g. TUNNELINGCLAWS.
    upgrades: Tuple[str, ...] = ()
    burrowed_roaches: int = 0
    # Enemy combatants near own townhall / ramp (L18 home raid).
    home_raid_enemies: int = 0
    # Surface Roaches with move-only orders during a home raid (soft-lock).
    home_raid_roaches_move_only: int = 0
    # L32: Lings/Banelings on move-only near enemy main while under fire
    # (staging / ramp soft-lock — Torches HG Marine free-shots).
    approach_dive_move_only_under_fire: int = 0
    # Ready vs still-building townhalls (E2 unfinished-expo mining waste).
    ready_bases: int = 0
    building_bases: int = 0
    workers_at_building_hatch: int = 0
    # Min remaining contents on local mineral patches (E4 depleted-field).
    min_local_minerals: Optional[float] = None


@dataclass
class Engagement:
    start_t: float
    end_t: float
    start_loop: int
    end_loop: int
    own_n_start: int
    own_n_peak: int
    own_n_end: int
    enemy_n_start: int
    enemy_n_peak: int
    own_comp_start: Dict[str, int]
    enemy_comp_start: Dict[str, int]
    own_comp_peak: Dict[str, int]
    enemy_comp_peak: Dict[str, int]
    own_hp_lost: float
    enemy_hp_lost: float
    underdog_frac: float
    siege_while_army_frac: float
    samples: int
    flags: List[str] = field(default_factory=list)


@dataclass
class ChatEvent:
    """One in-game chat line observed during replay playback."""

    t: float
    loop: int
    player_id: int
    message: str


# Teacher combat chat: "ling_rush ATTACK at (130,26) full pack dive — diving …"
_TEACHER_CHAT_RE = re.compile(
    r"^(?P<strategy>\S+)\s+"
    r"(?P<command>ATTACK|DEFEND)\s+"
    r"at\s+\((?P<x>-?\d+),(?P<y>-?\d+)\)"
    r"(?P<bits>.*?)"
    r"(?:—|-)\s*(?P<reason>.+)\s*$",
    re.UNICODE,
)
_TEACHER_SWITCH_RE = re.compile(
    r"^(?:strategy\s+)?switch(?:ed)?\s*(?:→|->|to)\s*(?P<to>\S+)",
    re.IGNORECASE,
)
# One-shot latches from TeacherBot._intent_chat (not combat standing lines).
_TEACHER_INTENT_EVENT_RE = re.compile(
    r"^(?P<kind>"
    r"hard defense\s*→\s*tech switch|"
    r"army crushed\s*→\s*tech switch|"
    r"enemy Roach Warren spotted|"
    r"DT spotted|"
    r"cloak/burrow spotted|"
    r"siege tanks|"
    r"timing wave sent|"
    r"enemy main cleared|"
    r"enemy wall detected"
    r")(?P<details>.*)$",
    re.IGNORECASE,
)
# Executor tech stalls mirrored via TeacherExecutor._intent_warn.
_TEACHER_BUILD_FAIL_RE = re.compile(
    r"^no\s+(?P<fail>placement|builder)\s*(?:→|->)\s*(?P<structure>\S+)\s*$",
    re.IGNORECASE,
)
# BO phase gates ("block HATCHERY 3rd — …") and Baneling morph stalls.
_TEACHER_BO_BLOCK_RE = re.compile(
    r"^block\s+(?P<body>.+?)\s*(?:—|-)\s*(?P<reason>.+)\s*$",
    re.IGNORECASE,
)
_TEACHER_BANELING_MORPH_FAIL_RE = re.compile(
    r"^baneling morph issued 0/(?P<n>\d+).*ability_id=(?P<ability>\d+)",
    re.IGNORECASE,
)


def _parse_tip_size(bits: str) -> Optional[int]:
    tm = re.search(r"\btip\s+(\d+)\b", bits or "")
    return int(tm.group(1)) if tm else None


# Keep in sync with ``src.teacher.bot._COMBAT_REASON_LABELS`` (avoid importing
# python-sc2 / BotAI just to reverse-map chat labels in unit tests).
_COMBAT_REASON_LABEL_TO_KEY = {
    "diving main for workers": "ling_worker_pressure",
    "flooding natural (enemy expanded)": "ling_flood_expanded",
    "flooding main after FE cleared": "ling_flood_continue_main",
    "run-by (2 scout + off-path pack)": "ling_runby_split",
    "defending home": "home_under_attack",
    "drone militia all-in": "drone_militia_defend",
    "mopping up": "enemy_main_cleared",
    "harassing expo": "unprotected_expo",
    "pushing main": "superior_push_main",
    "timing push main": "timing_push_main",
    "holding (not superior)": "attack_gated_not_superior",
    "holding main ramp": "defend_gate_hold_ramp",
    "holding home park": "defend_gate_hold_ramp",
    "no combat gate": "no_combat_gate",
}


def _reason_label_to_key(label: str) -> Optional[str]:
    text = (label or "").strip()
    if not text:
        return None
    mapped = _COMBAT_REASON_LABEL_TO_KEY.get(text)
    if mapped:
        return mapped
    # Fallback: snake-ish from free text.
    key = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return key or None


def parse_teacher_combat_chat(message: str) -> Optional[Dict[str, Any]]:
    """
    Parse Teacher combat-status chat into structured fields, or None.

    Kept in sync with ``format_combat_status_chat`` in ``src/teacher/bot.py``.
    """
    msg = (message or "").strip()
    if not msg:
        return None
    m = _TEACHER_CHAT_RE.match(msg)
    if not m:
        return None
    bits = m.group("bits") or ""
    reason = (m.group("reason") or "").strip()
    return {
        "kind": "combat_status",
        "strategy": m.group("strategy"),
        "command": m.group("command"),
        "x": int(m.group("x")),
        "y": int(m.group("y")),
        "full_pack_dive": "full pack dive" in bits,
        "tip": _parse_tip_size(bits),
        "rest_forward": "rest forward" in bits,
        "reason": reason,
        "reason_key": _reason_label_to_key(reason),
    }


def parse_teacher_switch_chat(message: str) -> Optional[Dict[str, Any]]:
    """Parse optional strategy-switch chat lines."""
    msg = (message or "").strip()
    m = _TEACHER_SWITCH_RE.match(msg)
    if not m:
        return None
    return {"kind": "strategy_switch", "to": m.group("to").strip()}


def parse_teacher_intent_event_chat(message: str) -> Optional[Dict[str, Any]]:
    """Parse one-shot Teacher intent latches (hard defense, crush, wall, …)."""
    msg = (message or "").strip()
    m = _TEACHER_INTENT_EVENT_RE.match(msg)
    if not m:
        return None
    raw_kind = re.sub(r"\s+", " ", m.group("kind").strip().lower())
    kind_map = {
        "hard defense → tech switch": "hard_defense",
        "army crushed → tech switch": "army_crushed",
        "enemy roach warren spotted": "enemy_roach_warren",
        "dt spotted": "enemy_dark_templar",
        "cloak/burrow spotted": "enemy_cloak",
        "siege tanks": "enemy_siege_tanks",
        "timing wave sent": "timing_wave_sent",
        "enemy main cleared": "enemy_main_cleared",
        "enemy wall detected": "enemy_wall",
    }
    kind = kind_map.get(raw_kind, _reason_label_to_key(raw_kind) or "intent_event")
    details = (m.group("details") or "").strip()
    race = None
    rm = re.search(r"race=([A-Za-z]+)", details)
    if rm:
        race = rm.group(1)
    peak = None
    pm = re.search(r"peak_ready=(\d+)", details)
    if pm:
        peak = int(pm.group(1))
    return {
        "kind": "intent_event",
        "event": kind,
        "reason_key": kind,
        "race": race,
        "peak_ready": peak,
        "details": details,
    }


def parse_teacher_build_fail_chat(message: str) -> Optional[Dict[str, Any]]:
    """Parse executor nest/warren placement or builder stall chat lines."""
    msg = (message or "").strip()
    m = _TEACHER_BUILD_FAIL_RE.match(msg)
    if not m:
        return None
    fail = m.group("fail").strip().lower()
    structure = m.group("structure").strip().upper()
    reason_key = f"no_{fail}_{structure.lower()}"
    return {
        "kind": "build_fail",
        "fail": fail,
        "structure": structure,
        "reason_key": reason_key,
    }


def parse_teacher_bo_block_chat(message: str) -> Optional[Dict[str, Any]]:
    """Parse executor BO-phase block / Baneling morph stall chat lines."""
    msg = (message or "").strip()
    m = _TEACHER_BO_BLOCK_RE.match(msg)
    if m:
        body = re.sub(r"\s+", " ", m.group("body").strip())
        reason = (m.group("reason") or "").strip()
        reason_key = _reason_label_to_key(f"block {body} {reason}") or "bo_block"
        return {
            "kind": "bo_block",
            "body": body,
            "reason": reason,
            "reason_key": reason_key,
        }
    m = _TEACHER_BANELING_MORPH_FAIL_RE.match(msg)
    if m:
        return {
            "kind": "bo_block",
            "body": "BANELING_MORPH",
            "reason": f"issued 0/{m.group('n')}",
            "ability_id": int(m.group("ability")),
            "reason_key": "baneling_morph_issued_zero",
        }
    return None


def parse_teacher_chat(message: str) -> Optional[Dict[str, Any]]:
    """Best-effort parse of any Teacher analysis-oriented chat line."""
    return (
        parse_teacher_combat_chat(message)
        or parse_teacher_switch_chat(message)
        or parse_teacher_intent_event_chat(message)
        or parse_teacher_build_fail_chat(message)
        or parse_teacher_bo_block_chat(message)
    )


def collect_state_chat(
    state: Any, *, t: float, loop: int, teacher_player_id: int = 1
) -> List[ChatEvent]:
    """Read ``state.chat`` into ``ChatEvent`` rows (dedupe left to caller)."""
    out: List[ChatEvent] = []
    try:
        raw = list(getattr(state, "chat", None) or [])
    except Exception:
        return out
    for item in raw:
        try:
            pid = int(getattr(item, "player_id", 0) or 0)
            message = str(getattr(item, "message", "") or "")
        except (TypeError, ValueError):
            continue
        if not message:
            continue
        # Prefer Teacher lines; still keep others for context.
        out.append(
            ChatEvent(t=float(t), loop=int(loop), player_id=pid, message=message)
        )
    _ = teacher_player_id  # reserved for filtering if needed later
    return out


def _fmt_chat_time(t: float) -> str:
    m = int(float(t) // 60)
    s = int(float(t) % 60)
    return f"{m:02d}:{s:02d}"


def summarize_chat(
    events: Sequence[ChatEvent], *, teacher_player_id: int = 1
) -> Dict[str, Any]:
    """
    Build a chat timeline + transition summary for the combat report.

    Teacher combat lines are the primary signal; other players' chat is listed
    raw for context.
    """
    timeline: List[Dict[str, Any]] = []
    teacher_parsed: List[Dict[str, Any]] = []
    other: List[Dict[str, Any]] = []
    seen: Set[Tuple[int, int, str]] = set()
    for e in events:
        key = (int(e.loop), int(e.player_id), e.message)
        if key in seen:
            continue
        seen.add(key)
        row = {
            "t": round(float(e.t), 1),
            "t_fmt": _fmt_chat_time(float(e.t)),
            "loop": int(e.loop),
            "player_id": int(e.player_id),
            "message": e.message,
        }
        parsed = parse_teacher_chat(e.message) if int(e.player_id) == int(
            teacher_player_id
        ) else None
        if parsed is not None:
            row.update(parsed)
            teacher_parsed.append(row)
        elif int(e.player_id) == int(teacher_player_id):
            row["kind"] = "teacher_other"
            other.append(row)
        else:
            row["kind"] = "other_player"
            other.append(row)
        timeline.append(row)

    transitions: List[Dict[str, Any]] = []
    prev_key: Optional[str] = None
    for row in teacher_parsed:
        key = str(row.get("reason_key") or row.get("reason") or row.get("kind") or "")
        if prev_key is not None and key != prev_key:
            transitions.append(
                {
                    "t": row["t"],
                    "t_fmt": row["t_fmt"],
                    "from": prev_key,
                    "to": key,
                    "command": row.get("command"),
                    "message": row.get("message"),
                }
            )
        prev_key = key

    reason_counts = Counter(
        str(r.get("reason_key") or r.get("reason") or "?") for r in teacher_parsed
        if r.get("kind") == "combat_status"
    )
    return {
        "event_count": len(timeline),
        "teacher_combat_count": sum(
            1 for r in teacher_parsed if r.get("kind") == "combat_status"
        ),
        "teacher_switch_count": sum(
            1 for r in teacher_parsed if r.get("kind") == "strategy_switch"
        ),
        "reason_counts": dict(reason_counts),
        "transitions": transitions,
        "timeline": timeline,
        "teacher_intent": teacher_parsed,
        "other_chat": other,
    }


def _sample_near_t(samples: Sequence[Sample], t: float) -> Optional[Sample]:
    if not samples:
        return None
    return min(samples, key=lambda s: abs(float(s.t) - float(t)))


def diagnose_chat(
    chat_summary: Dict[str, Any],
    samples: Sequence[Sample],
    engagements: Sequence[Engagement],
) -> List[str]:
    """Flags derived from Teacher combat chat vs army activity."""
    flags: List[str] = []
    intent = list(chat_summary.get("teacher_intent") or [])
    combat_rows = [r for r in intent if r.get("kind") == "combat_status"]
    if engagements and not combat_rows:
        flags.append("chat_missing_during_fights")
    # Redive after run-by on a 1-base peel often means ramp poke / lost pack.
    saw_runby = False
    for row in combat_rows:
        key = str(row.get("reason_key") or "")
        reason = str(row.get("reason") or "").lower()
        is_runby = key == "ling_runby_split" or "run-by" in reason
        is_dive = bool(row.get("full_pack_dive")) or key in (
            "ling_worker_pressure",
            "ling_flood_expanded",
            "ling_flood_continue_main",
        )
        if is_runby:
            saw_runby = True
        elif saw_runby and is_dive:
            flags.append("chat_redive_after_runby")
            break
    # Long army presence with only DEFEND tip/rest and no dive ever — OK for
    # late contain; flag when we never announced a dive but had early army.
    early = [s for s in samples if float(s.t) <= 180.0]
    if early and max(int(s.own_army_n) for s in early) >= 8:
        if combat_rows and not any(
            r.get("full_pack_dive")
            or r.get("reason_key")
            in (
                "ling_worker_pressure",
                "ling_flood_expanded",
                "ling_flood_continue_main",
            )
            for r in combat_rows
        ):
            flags.append("chat_no_early_dive_intent")
    # L20: tip-12 expo harass while the Roach / upgrade attack gate should push.
    for row in combat_rows:
        tip = row.get("tip")
        if tip is None or int(tip) < 12:
            continue
        key = str(row.get("reason_key") or "")
        reason = str(row.get("reason") or "").lower()
        is_expo = key == "unprotected_expo" or "harassing expo" in reason
        if not is_expo:
            continue
        near = _sample_near_t(samples, float(row.get("t") or 0.0))
        if near is None:
            continue
        ups = sample_upgrades(near)
        if (
            roach_count(near.own_comp) >= _TIP12_ROACH_WAVE
            or "TUNNELINGCLAWS" in ups
            or "GLIALRECONSTITUTION" in ups
        ):
            flags.append("chat_tip12_blocks_roach_push")
            break
    # L34: Roach push → home_under_attack while enemy air is up (Ultralove Mutas).
    saw_roach_push = False
    for row in combat_rows:
        key = str(row.get("reason_key") or "")
        if key in (
            "superior_push_main",
            "timing_push_main",
            "crush_push_main",
            "supply_blocked_push",
        ) or key.startswith("superior_push") or key.startswith("timing_push"):
            saw_roach_push = True
            continue
        if not saw_roach_push:
            continue
        if key != "home_under_attack":
            continue
        near = _sample_near_t(samples, float(row.get("t") or 0.0))
        if near is None:
            continue
        if roach_count(near.own_comp) < int(_L34_PUSH_ROACHES):
            continue
        enemy = near.enemy_comp or {}
        if any(int(enemy.get(t, 0) or 0) > 0 for t in _L34_AIR_TYPES):
            flags.append("chat_roach_push_recalled_vs_air")
            break
    # Tech placement / builder stalls from executor intent chat.
    placement_structs = {
        str(r.get("structure") or "").upper()
        for r in intent
        if r.get("kind") == "build_fail" and r.get("fail") == "placement"
    }
    builder_structs = {
        str(r.get("structure") or "").upper()
        for r in intent
        if r.get("kind") == "build_fail" and r.get("fail") == "builder"
    }
    if "BANELINGNEST" in placement_structs:
        flags.append("chat_nest_placement_fail")
    if "ROACHWARREN" in placement_structs:
        flags.append("chat_warren_placement_fail")
    if "BANELINGNEST" in builder_structs:
        flags.append("chat_nest_builder_fail")
    if "ROACHWARREN" in builder_structs:
        flags.append("chat_warren_builder_fail")
    # BO-phase gates mirrored via `_intent_warn` (3rd Hatch / Lair / warren).
    bo_bodies = {
        str(r.get("body") or "").upper()
        for r in intent
        if r.get("kind") == "bo_block"
    }
    if any(b.startswith("HATCHERY") and "3RD" in b for b in bo_bodies):
        flags.append("chat_third_hatch_blocked")
    if any(r.get("reason_key") == "baneling_morph_issued_zero" for r in intent):
        flags.append("chat_baneling_morph_issued_zero")
    return flags


def analyze_post_switch_expand(
    chat_summary: Dict[str, Any],
    samples: Sequence[Sample],
) -> Tuple[List[str], Dict[str, Any]]:
    """
    After ``switch → roach_contain|roach_transition``: expect ~12-drone pause
    then expand — not more drones / gas / warren on 1-base.

    Returns ``(flags, detail)``. Detail is empty when no relevant switch.
    """
    intent = list(chat_summary.get("teacher_intent") or [])
    switch = next(
        (
            r
            for r in intent
            if r.get("kind") == "strategy_switch"
            and str(r.get("to") or "") in _EXPAND_FIRST_SWITCHES
        ),
        None,
    )
    if switch is None or not samples:
        return [], {}

    switch_t = float(switch.get("t") or 0.0)
    to_name = str(switch.get("to") or "")
    after = [s for s in samples if float(s.t) + 1e-6 >= switch_t]
    if not after:
        return [], {}

    one_base: List[Sample] = []
    expand_t: Optional[float] = None
    for s in after:
        if int(s.own_bases) >= 2:
            expand_t = float(s.t)
            break
        one_base.append(s)

    if not one_base:
        # Already 2-base at switch — nothing to flag for drone-before-expand.
        detail = {
            "switch_to": to_name,
            "switch_t": round(switch_t, 1),
            "switch_t_fmt": format_time(switch_t),
            "expand_t": round(switch_t, 1),
            "expand_t_fmt": format_time(switch_t),
            "one_base_s": 0.0,
            "drones_at_switch": int(after[0].own_workers),
            "peak_drones_1base": int(after[0].own_workers),
            "drones_gained_1base": 0,
            "gas_before_expand_s": 0.0,
            "warren_before_expand": False,
        }
        return [], detail

    drones_at_switch = int(one_base[0].own_workers)
    peak_drones = max(int(s.own_workers) for s in one_base)
    drones_gained = max(0, peak_drones - drones_at_switch)
    t1 = float(one_base[-1].t)
    # Time until 2nd base (or last 1-base sample if never expanded).
    one_base_s = max(0.0, (expand_t if expand_t is not None else t1) - switch_t)

    # Gas mining while still 1-base after switch (should be 0 pre-expand).
    times = [float(s.t) for s in one_base]
    gases = [int(getattr(s, "workers_on_gas", 0) or 0) for s in one_base]
    if expand_t is not None:
        times.append(float(expand_t))
        gases.append(gases[-1])
    gas_s = 0.0
    for i in range(len(times) - 1):
        if gases[i] > 0:
            gas_s += max(0.0, times[i + 1] - times[i])

    warren_before = any(
        int((s.structures or {}).get("ROACHWARREN", 0) or 0) >= 1 for s in one_base
    )

    detail: Dict[str, Any] = {
        "switch_to": to_name,
        "switch_t": round(switch_t, 1),
        "switch_t_fmt": format_time(switch_t),
        "expand_t": round(expand_t, 1) if expand_t is not None else None,
        "expand_t_fmt": format_time(expand_t) if expand_t is not None else None,
        "one_base_s": round(one_base_s, 1),
        "drones_at_switch": drones_at_switch,
        "peak_drones_1base": peak_drones,
        "drones_gained_1base": drones_gained,
        "gas_before_expand_s": round(gas_s, 1),
        "warren_before_expand": bool(warren_before),
        "pre_expand_drone_cap": int(_PRE_EXPAND_DRONE_CAP),
    }

    flags: List[str] = []
    # Droned instead of banking/expanding: grew *past* the ~12 pause on 1-base.
    # Growing 10→12 while banking 300 for the Hatch is the PRE_EXPAND contract
    # — do not flag that as a stall.
    if (
        one_base_s >= _POST_SWITCH_ONE_BASE_S
        and drones_gained >= _POST_SWITCH_DRONES_GAINED
        and peak_drones > int(_PRE_EXPAND_DRONE_CAP)
    ):
        flags.append("post_switch_drone_before_expand")
    # Overshoot: kept training past the pause *after* the switch (inherited
    # 14 from ling_rush with +0 gained is not a post-switch drone flood).
    if peak_drones > int(_PRE_EXPAND_DRONE_CAP) and drones_gained >= 1:
        flags.append("post_switch_drone_overshoot")
    if gas_s >= _POST_SWITCH_GAS_BEFORE_EXPAND_S:
        flags.append("post_switch_gas_before_expand")
    if warren_before:
        flags.append("warren_before_expand")
    if expand_t is None and one_base_s >= _POST_SWITCH_ONE_BASE_S:
        flags.append("post_switch_no_expand")
    return flags, detail


def type_name(unit: Any) -> str:
    tid = getattr(unit, "type_id", None)
    if tid is None:
        return "Unknown"
    return getattr(tid, "name", str(tid))


_WORKER_NAMES = frozenset({"DRONE", "SCV", "PROBE", "MULE"})
_NON_ARMY_NAMES = frozenset(
    {
        "LARVA",
        "EGG",
        "BANELINGCOCOON",
        "RAVAGERCOCOON",
        "LURKEREGG",
        "OVERLORD",
        "OVERLORDCOCOON",
        "OVERSEER",
        "OVERSEERSIEGEMODE",
        "BROODLING",
        "LOCUSTMP",
        "LOCUSTMPFLYING",
        "INTERCEPTOR",
        "OBSERVER",
        "OBSERVERSIEGEMODE",
        "CHANGELING",
        "CHANGELINGMARINE",
        "CHANGELINGMARINESHIELD",
        "CHANGELINGZEALOT",
        "CHANGELINGZERGLING",
        "CHANGELINGZERGLINGWINGS",
    }
)
_STATIC_DEFENSE = frozenset(
    {"BUNKER", "PLANETARYFORTRESS", "SPINECRAWLER", "SPORECRAWLER", "PHOTONCANNON"}
)


def is_worker(unit: Any) -> bool:
    # Replay observations sometimes omit the worker flag — trust type name.
    if type_name(unit) in _WORKER_NAMES:
        return True
    return bool(getattr(unit, "is_worker", False))


def is_own_townhall(unit: Any) -> bool:
    return type_name(unit) in {
        "HATCHERY",
        "LAIR",
        "HIVE",
        "NEXUS",
        "COMMANDCENTER",
        "ORBITALCOMMAND",
        "PLANETARYFORTRESS",
    }


def townhall_is_ready(unit: Any) -> bool:
    """Finished Hatch/CC/Nexus that can accept mineral returns."""
    ready = getattr(unit, "is_ready", None)
    if ready is False:
        return False
    if ready is True:
        return True
    bp = getattr(unit, "build_progress", None)
    if isinstance(bp, (int, float)) and not isinstance(bp, bool):
        try:
            return float(bp) >= 1.0 - 1e-6
        except (TypeError, ValueError):
            return True
    return True


def count_workers_at_building_hatch(
    workers: Sequence[Any],
    building_halls: Sequence[Any],
    *,
    radius: float = BUILDING_HATCH_WORKER_RADIUS,
) -> int:
    """Workers standing / waiting within ``radius`` of an unfinished townhall."""
    if not workers or not building_halls:
        return 0
    n = 0
    for w in workers:
        wpos = getattr(w, "position", None)
        if wpos is None:
            continue
        for th in building_halls:
            thpos = getattr(th, "position", None)
            if thpos is None:
                continue
            try:
                if float(w.distance_to(th)) <= float(radius):
                    n += 1
                    break
            except (TypeError, ValueError):
                try:
                    if float(wpos.distance_to(thpos)) <= float(radius):
                        n += 1
                        break
                except (TypeError, ValueError):
                    continue
    return n


def worker_is_idle(unit: Any) -> bool:
    """True when a worker has no orders (not gathering / returning / building)."""
    if bool(getattr(unit, "is_idle", False)):
        return True
    orders = getattr(unit, "orders", None) or []
    try:
        return len(list(orders)) == 0
    except TypeError:
        return False


def worker_is_unproductive(unit: Any) -> bool:
    """
    Worker that is neither mining nor building.

    Covers true idle AND "running around" with move/attack orders (surplus
    drones parked via move(hatch) looked busy to ``is_idle`` but mined nothing).
    """
    if bool(getattr(unit, "is_carrying_minerals", False)):
        return False
    if bool(getattr(unit, "is_carrying_vespene", False)):
        return False
    if bool(getattr(unit, "is_returning", False)):
        return False
    if bool(getattr(unit, "is_gathering", False)):
        return False
    # Building / morphing extractor.
    orders = getattr(unit, "orders", None) or []
    for order in orders:
        ability = getattr(order, "ability", None) or getattr(order, "ability_id", None)
        name = str(getattr(ability, "name", ability) or "").upper()
        if any(k in name for k in ("BUILD", "MORPH", "HARVEST", "GATHER", "RETURN")):
            return False
    return True


def _order_target_tag(unit: Any) -> Optional[int]:
    target = getattr(unit, "order_target", None)
    if target is None:
        return None
    try:
        return int(target)
    except (TypeError, ValueError):
        return None


def worker_gas_target_tag(
    worker: Any, gas_tags: Set[int], extractors: Sequence[Any]
) -> Optional[int]:
    """
    Extractor/geyser tag this drone is mining, or None if not on gas.

    SC2 often keeps the geyser as order_target while gathering.
    """
    if bool(getattr(worker, "is_carrying_vespene", False)):
        # Returning — still counts as a gas slot; pin to nearest extractor.
        best = None
        best_d = 1e9
        for ext in extractors:
            try:
                d = float(worker.distance_to(ext))
            except (TypeError, ValueError):
                continue
            if d < best_d:
                best_d = d
                best = int(getattr(ext, "tag", 0) or 0) or None
        return best
    if bool(getattr(worker, "is_idle", False)):
        return None
    if not bool(getattr(worker, "is_gathering", False)):
        return None
    tag = _order_target_tag(worker)
    if tag is not None and tag in gas_tags:
        return tag
    return None


def is_structure(unit: Any) -> bool:
    return bool(getattr(unit, "is_structure", False))


def is_army_unit(unit: Any) -> bool:
    if is_structure(unit) or is_worker(unit):
        return False
    name = type_name(unit)
    # Ignore larva / eggs / cocoons / overlords for "army fight" mass.
    if name in _NON_ARMY_NAMES or name in _WORKER_NAMES:
        return False
    return True


def is_combatant(unit: Any) -> bool:
    """Enemy fight units (army); bunkers/cannons count as combat."""
    name = type_name(unit)
    if name in _STATIC_DEFENSE:
        return True
    return is_army_unit(unit)


def composition(units: Sequence[Any]) -> Dict[str, int]:
    c: Counter[str] = Counter()
    for u in units:
        c[type_name(u)] += 1
    return dict(sorted(c.items(), key=lambda kv: (-kv[1], kv[0])))


def own_units_for_composition(
    units: Sequence[Any], structures: Optional[Sequence[Any]] = None
) -> List[Any]:
    """Own units for the periodic census, including structures once each."""
    by_tag: Dict[int, Any] = {}
    untagged: List[Any] = []
    for unit in list(units or []) + list(structures or []):
        tag = getattr(unit, "tag", None)
        if tag is None:
            untagged.append(unit)
            continue
        try:
            by_tag[int(tag)] = unit
        except (TypeError, ValueError):
            untagged.append(unit)
    return list(by_tag.values()) + untagged


def composition_snapshot_due(
    t: float, last_capture_t: Optional[float], *, every_s: float = COMPOSITION_EVERY_S
) -> bool:
    """True on the first sample and then every ``every_s`` in-game seconds."""
    if last_capture_t is None:
        return True
    return float(t) + 1e-9 >= float(last_capture_t) + float(every_s)


def composition_timeline_row(
    t: float,
    units: Sequence[Any],
    *,
    upgrades: Sequence[str] = (),
    researching: Sequence[Dict[str, Any]] = (),
) -> Dict[str, Any]:
    """One census row: type counts plus every completed and in-progress upgrade."""
    return {
        "t": round(float(t), 1),
        "t_fmt": format_time(t),
        "units": composition(units),
        "upgrades": [str(name).upper() for name in upgrades],
        "researching": [dict(row) for row in researching],
    }


_RESEARCH_BY_ABILITY: Optional[Dict[int, str]] = None


def research_ability_upgrade_map() -> Dict[int, str]:
    """Map research ability ids to upgrade names."""
    global _RESEARCH_BY_ABILITY
    if _RESEARCH_BY_ABILITY is not None:
        return _RESEARCH_BY_ABILITY
    mapping: Dict[int, str] = {}
    try:
        from sc2.dicts.unit_research_abilities import RESEARCH_INFO
    except Exception:
        _RESEARCH_BY_ABILITY = mapping
        return mapping
    for upgrades in RESEARCH_INFO.values():
        for upgrade, info in upgrades.items():
            ability = info.get("ability") if isinstance(info, dict) else None
            if ability is None:
                continue
            name = str(getattr(upgrade, "name", upgrade) or "").upper()
            try:
                mapping[int(getattr(ability, "value", ability))] = name
            except (TypeError, ValueError):
                continue
    _RESEARCH_BY_ABILITY = mapping
    return mapping


def _ability_ids(ability: Any) -> List[int]:
    ids: List[int] = []
    for attr in ("id", "exact_id", "ability_id"):
        raw = getattr(ability, attr, None)
        if raw is None:
            continue
        try:
            ids.append(int(getattr(raw, "value", raw)))
        except (TypeError, ValueError):
            continue
    return ids


def collect_upgrades_in_progress(units: Sequence[Any]) -> List[Dict[str, Any]]:
    """Upgrades currently researching on own structures, with progress 0–1."""
    mapping = research_ability_upgrade_map()
    found: List[Dict[str, Any]] = []
    seen: Set[str] = set()
    for unit in units or []:
        try:
            orders = list(getattr(unit, "orders", None) or [])
        except Exception:
            continue
        for order in orders:
            ability = getattr(order, "ability", None)
            if ability is None:
                continue
            name = None
            for ability_id in _ability_ids(ability):
                name = mapping.get(ability_id)
                if name:
                    break
            if not name or name in seen:
                continue
            seen.add(name)
            progress = getattr(order, "progress", None)
            found.append(
                {
                    "name": name,
                    "progress": round(float(progress), 3) if progress is not None else None,
                    "structure": type_name(unit),
                }
            )
    return found


def note_new_upgrades(
    timeline: List[Dict[str, Any]],
    seen: Set[str],
    names: Sequence[str],
    t: float,
) -> None:
    """Append each newly completed upgrade with the time it was first seen."""
    for name in names:
        key = str(name or "").upper()
        if not key or key in seen:
            continue
        seen.add(key)
        timeline.append(
            {
                "name": key,
                "t": round(float(t), 1),
                "t_fmt": format_time(t),
            }
        )


def roach_count(comp: Optional[Dict[str, int]]) -> int:
    """Surface + burrowed Roaches in a composition dict."""
    c = comp or {}
    return int(c.get("ROACH", 0) or 0) + int(c.get("ROACHBURROWED", 0) or 0)


def sample_has_upgrade(sample: Sample, name: str) -> bool:
    return str(name).upper() in {str(u).upper() for u in (sample.upgrades or ())}


def sample_upgrades(sample: Sample) -> Set[str]:
    return {str(u).upper() for u in (sample.upgrades or ())}


def _post_warren_gas_context(sample: Sample) -> bool:
    """True once Roach Warren / Roaches exist — G14 applies (not expand gas=0)."""
    structs = dict(sample.structures or {})
    if int(structs.get("ROACHWARREN", 0) or 0) >= 1:
        return True
    if int(structs.get("LAIR", 0) or 0) >= 1:
        return True
    return roach_count(sample.own_comp) >= 1


def collect_upgrade_names(state: Any) -> Tuple[str, ...]:
    """Sorted completed upgrade names from ``bot.state.upgrades``."""
    upgrades = getattr(state, "upgrades", None) if state is not None else None
    if upgrades is None:
        return ()
    names: List[str] = []
    try:
        for up in upgrades:
            names.append(str(getattr(up, "name", up) or "").upper())
    except TypeError:
        return ()
    return tuple(sorted({n for n in names if n}))


def unit_orders_are_move_only(unit: Any) -> bool:
    """True when every current order is a move/patrol (no attack / burrow)."""
    orders = getattr(unit, "orders", None) or []
    try:
        order_list = list(orders)
    except TypeError:
        return False
    if not order_list:
        return False
    saw_move = False
    for order in order_list:
        ability = getattr(order, "ability", None) or getattr(order, "ability_id", None)
        name = str(getattr(ability, "name", ability) or "").upper()
        if any(k in name for k in ("ATTACK", "BURROW", "SMART", "STOP", "HOLD")):
            return False
        if "MOVE" in name or "PATROL" in name or "SCANMOVE" in name:
            saw_move = True
            continue
        # Unknown / build-ish order — not a park soft-lock.
        return False
    return saw_move


def count_home_raid_enemies(
    enemies: Sequence[Any],
    bases: Sequence[Any],
    *,
    radius: float = _HOME_RAID_RADIUS,
) -> int:
    if not enemies or not bases:
        return 0
    n = 0
    for e in enemies:
        try:
            if any(float(e.distance_to(b)) <= radius for b in bases):
                n += 1
        except (TypeError, ValueError, AttributeError):
            continue
    return n


def count_home_raid_roaches_move_only(
    roaches: Sequence[Any],
    enemies: Sequence[Any],
    *,
    contact_radius: float = CONTACT_RADIUS,
) -> int:
    """Surface Roaches move-locked while an enemy is in local contact (L18)."""
    if not roaches or not enemies:
        return 0
    n = 0
    for u in roaches:
        if type_name(u) == "ROACHBURROWED" or bool(getattr(u, "is_burrowed", False)):
            continue
        if not unit_orders_are_move_only(u):
            continue
        try:
            if any(float(u.distance_to(e)) <= contact_radius for e in enemies):
                n += 1
        except (TypeError, ValueError, AttributeError):
            continue
    return n


_DIVE_BODY_NAMES = frozenset(
    {
        "ZERGLING",
        "ZERGLINGBURROWED",
        "BANELING",
        "BANELINGBURROWED",
    }
)


def is_force_forward_diver(unit: Any) -> bool:
    """Ling / Baneling bodies that join the early worker dive (L32)."""
    return type_name(unit) in _DIVE_BODY_NAMES


def count_approach_dive_move_only_under_fire(
    divers: Sequence[Any],
    enemies: Sequence[Any],
    enemy_main_xy: Optional[Tuple[float, float]],
    *,
    contact_radius: float = CONTACT_RADIUS,
    main_min: float = _APPROACH_MAIN_MIN,
    main_max: float = _APPROACH_MAIN_MAX,
) -> int:
    """
    L32 Torches pattern: dive bodies on move-only below the enemy ramp
    while enemy combat already has them in contact (free shots, no attack).
    """
    if not divers or not enemies or enemy_main_xy is None:
        return 0
    try:
        ex = float(enemy_main_xy[0])
        ey = float(enemy_main_xy[1])
    except (TypeError, ValueError, IndexError):
        return 0
    n = 0
    for u in divers:
        if not is_force_forward_diver(u):
            continue
        if not unit_orders_are_move_only(u):
            continue
        pos = getattr(u, "position", None)
        if pos is None:
            continue
        try:
            d_main = math.hypot(float(pos.x) - ex, float(pos.y) - ey)
        except (TypeError, ValueError, AttributeError):
            continue
        if d_main < float(main_min) or d_main > float(main_max):
            continue
        try:
            if any(float(u.distance_to(e)) <= contact_radius for e in enemies):
                n += 1
        except (TypeError, ValueError, AttributeError):
            continue
    return n


def _order_target_xy(target: Any) -> Optional[List[float]]:
    """World point of an order target, when the target is a position."""
    if target is None or isinstance(target, (int, float)):
        return None
    try:
        if hasattr(target, "x") and hasattr(target, "y"):
            return [round(float(target.x), 1), round(float(target.y), 1)]
        if isinstance(target, (tuple, list)) and len(target) >= 2:
            return [round(float(target[0]), 1), round(float(target[1]), 1)]
    except (TypeError, ValueError, AttributeError):
        return None
    return None


def unit_position_row(unit: Any) -> Optional[Dict[str, Any]]:
    """One unit's tag, type, position, and current orders."""
    pos = getattr(unit, "position", None)
    if pos is None:
        return None
    try:
        x = round(float(pos.x), 1)
        y = round(float(pos.y), 1)
    except (TypeError, ValueError, AttributeError):
        return None
    orders: List[Dict[str, Any]] = []
    for order in list(getattr(unit, "orders", None) or []):
        ability = getattr(order, "ability", None)
        name = getattr(ability, "name", None)
        if name is None:
            name = str(ability) if ability is not None else ""
        target = getattr(order, "target", None)
        row: Dict[str, Any] = {"ability": str(name)}
        xy = _order_target_xy(target)
        if xy is not None:
            row["target"] = xy
        elif isinstance(target, int):
            row["target_tag"] = int(target)
        orders.append(row)
    tag = getattr(unit, "tag", None)
    try:
        tag_i = int(tag) if tag is not None else None
    except (TypeError, ValueError):
        tag_i = None
    return {
        "tag": tag_i,
        "type": type_name(unit),
        "x": x,
        "y": y,
        "orders": orders,
    }


def _point_xy(point: Any) -> Optional[List[float]]:
    """Round a map point to one decimal, or None."""
    if point is None:
        return None
    try:
        if hasattr(point, "x") and hasattr(point, "y"):
            return [round(float(point.x), 1), round(float(point.y), 1)]
        if isinstance(point, (tuple, list)) and len(point) >= 2:
            return [round(float(point[0]), 1), round(float(point[1]), 1)]
    except (TypeError, ValueError, AttributeError):
        return None
    return None


def ramp_landmark(ramp: Any) -> Optional[Dict[str, Any]]:
    """Top and bottom centers of one map ramp."""
    top = _point_xy(getattr(ramp, "top_center", None))
    bottom = _point_xy(getattr(ramp, "bottom_center", None))
    if top is None and bottom is None:
        return None
    return {"top": top, "bottom": bottom}


def _nearest_ramp(
    ramps: Sequence[Any], anchor: Optional[Sequence[float]]
) -> Optional[Dict[str, Any]]:
    if not ramps or anchor is None or len(anchor) < 2:
        return None
    best = None
    best_d = None
    for ramp in ramps:
        mark = ramp_landmark(ramp)
        if mark is None:
            continue
        pt = mark.get("top") or mark.get("bottom")
        if pt is None:
            continue
        d = math.hypot(float(pt[0]) - float(anchor[0]), float(pt[1]) - float(anchor[1]))
        if best_d is None or d < best_d:
            best_d = d
            best = mark
    return best


def collect_map_landmarks(
    bot: Any,
    enemy_main: Optional[Tuple[float, float]] = None,
) -> Dict[str, Any]:
    """Start locations, expansion sites, and main ramps, recorded once."""
    own = _point_xy(getattr(bot, "start_location", None))
    starts: List[List[float]] = []
    for loc in list(getattr(bot, "enemy_start_locations", None) or []):
        xy = _point_xy(loc)
        if xy is not None and xy not in starts:
            starts.append(xy)
    expansions: List[List[float]] = []
    raw = None
    try:
        raw = getattr(bot, "expansion_locations_list", None)
    except Exception:
        raw = None
    if not raw:
        raw = getattr(bot, "_expansion_positions_list", None)
    for loc in list(raw or []):
        xy = _point_xy(loc)
        if xy is not None and xy not in expansions:
            expansions.append(xy)
    expansions.sort()
    game_info = getattr(bot, "game_info", None)
    ramps_raw = list(getattr(game_info, "map_ramps", None) or [])
    ramps = [mark for mark in (ramp_landmark(r) for r in ramps_raw) if mark is not None]
    enemy_xy = (
        [round(float(enemy_main[0]), 1), round(float(enemy_main[1]), 1)]
        if enemy_main is not None
        else (starts[0] if starts else None)
    )
    map_name = getattr(game_info, "map_name", None)
    local_map = getattr(game_info, "local_map_path", None)
    file_stem = Path(str(local_map)).stem if local_map else None
    return {
        "own_start": own,
        "enemy_starts": starts,
        "enemy_main": enemy_xy,
        "expansions": expansions,
        "ramps": ramps,
        "own_main_ramp": _nearest_ramp(ramps_raw, own),
        "enemy_main_ramp": _nearest_ramp(ramps_raw, enemy_xy),
        "map_name": map_name,
        "map_file": file_stem,
    }


def note_enemy_buildings_seen(
    seen: Dict[int, Dict[str, Any]],
    structures: Sequence[Dict[str, Any]],
    t_fmt: str,
) -> None:
    """Remember enemy buildings after they leave vision."""
    for row in structures:
        tag = row.get("tag")
        if tag is None:
            continue
        try:
            key = int(tag)
        except (TypeError, ValueError):
            continue
        prev = seen.get(key)
        if prev is None:
            kept = dict(row)
            kept["first_seen"] = t_fmt
            kept["last_seen"] = t_fmt
            seen[key] = kept
            continue
        for field_name in ("type", "x", "y", "orders"):
            if field_name in row:
                prev[field_name] = row[field_name]
        prev["last_seen"] = t_fmt


def position_snapshot(
    t: float,
    *,
    own_units: Sequence[Any],
    enemy_units: Sequence[Any],
    enemy_structures: Sequence[Any],
    enemy_main: Optional[Tuple[float, float]] = None,
    own_start: Optional[Tuple[float, float]] = None,
) -> Dict[str, Any]:
    """Detailed positions for own army, visible enemy units, and enemy buildings."""

    def _rows(units: Sequence[Any], pred=None) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for unit in units:
            if pred is not None and not pred(unit):
                continue
            row = unit_position_row(unit)
            if row is not None:
                out.append(row)
        return out

    own_army = _rows(own_units, is_army_unit)
    own_scouts = _rows(
        own_units,
        lambda u: type_name(u) in ("OVERLORD", "OVERSEER", "OVERSEERSIEGEMODE"),
    )
    return {
        "t": round(float(t), 1),
        "t_fmt": format_time(float(t)),
        "own_start": list(own_start) if own_start is not None else None,
        "enemy_main": list(enemy_main) if enemy_main is not None else None,
        "own_army": own_army,
        "own_overlords": own_scouts,
        "enemy_units": _rows(enemy_units),
        "enemy_structures": _rows(enemy_structures),
    }


def centroid_xy(units: Sequence[Any]) -> Optional[Tuple[float, float]]:
    pts = []
    for u in units:
        p = getattr(u, "position", None)
        if p is None:
            continue
        try:
            pts.append((float(p.x), float(p.y)))
        except (TypeError, ValueError, AttributeError):
            continue
    if not pts:
        return None
    return (
        sum(p[0] for p in pts) / len(pts),
        sum(p[1] for p in pts) / len(pts),
    )


def total_hp(units: Sequence[Any]) -> float:
    total = 0.0
    for u in units:
        try:
            total += float(getattr(u, "health", 0) or 0) + float(
                getattr(u, "shield", 0) or 0
            )
        except (TypeError, ValueError):
            continue
    return total


def dist(a: Optional[Tuple[float, float]], b: Optional[Tuple[float, float]]) -> Optional[float]:
    if a is None or b is None:
        return None
    return math.hypot(a[0] - b[0], a[1] - b[1])


def units_near(
    units: Sequence[Any],
    center: Optional[Tuple[float, float]],
    radius: float,
) -> List[Any]:
    if center is None:
        return []
    out = []
    for u in units:
        p = getattr(u, "position", None)
        if p is None:
            continue
        try:
            if math.hypot(float(p.x) - center[0], float(p.y) - center[1]) <= radius:
                out.append(u)
        except (TypeError, ValueError, AttributeError):
            continue
    return out


def count_near_structures(
    army: Sequence[Any], structures: Sequence[Any], radius: float
) -> int:
    if not army or not structures:
        return 0
    n = 0
    for u in army:
        up = getattr(u, "position", None)
        if up is None:
            continue
        try:
            ux, uy = float(up.x), float(up.y)
        except (TypeError, ValueError, AttributeError):
            continue
        for s in structures:
            sp = getattr(s, "position", None)
            if sp is None:
                continue
            try:
                if math.hypot(ux - float(sp.x), uy - float(sp.y)) <= radius:
                    n += 1
                    break
            except (TypeError, ValueError, AttributeError):
                continue
    return n


def contact_active(
    own_army_n: int,
    local_enemy: int,
    *,
    min_own: int = MIN_OWN_ARMY,
) -> bool:
    return own_army_n >= min_own and local_enemy >= 1


def build_engagements(
    samples: Sequence[Sample],
    *,
    grace_s: float = ENGAGE_END_GRACE_S,
) -> List[Engagement]:
    """State machine over contact samples → engagement windows."""
    engagements: List[Engagement] = []
    active = False
    last_contact_t = 0.0
    start_i = 0
    peak_own = 0
    peak_enemy = 0
    peak_own_comp: Dict[str, int] = {}
    peak_enemy_comp: Dict[str, int] = {}
    underdog = 0
    siege = 0
    n_samp = 0
    hp_own0 = 0.0
    hp_enemy0 = 0.0
    hp_own_min = 0.0
    hp_enemy_min = 0.0

    def _close(end_i: int) -> None:
        nonlocal active
        if not active:
            return
        s0 = samples[start_i]
        s1 = samples[end_i]
        own_lost = max(0.0, hp_own0 - hp_own_min)
        enemy_lost = max(0.0, hp_enemy0 - hp_enemy_min)
        ufrac = (underdog / n_samp) if n_samp else 0.0
        sfrac = (siege / n_samp) if n_samp else 0.0
        flags: List[str] = []
        if ufrac >= UNDERDOG_FRAC:
            flags.append("underdog_dive")
        if sfrac >= SIEGE_WHILE_ARMY_FRAC:
            flags.append("siege_while_army")
        engagements.append(
            Engagement(
                start_t=s0.t,
                end_t=s1.t,
                start_loop=s0.loop,
                end_loop=s1.loop,
                own_n_start=s0.own_army_n,
                own_n_peak=peak_own,
                own_n_end=s1.own_army_n,
                enemy_n_start=s0.enemy_combat_n,
                enemy_n_peak=peak_enemy,
                own_comp_start=dict(s0.own_comp),
                enemy_comp_start=dict(s0.enemy_comp),
                own_comp_peak=dict(peak_own_comp),
                enemy_comp_peak=dict(peak_enemy_comp),
                own_hp_lost=round(own_lost, 1),
                enemy_hp_lost=round(enemy_lost, 1),
                underdog_frac=round(ufrac, 3),
                siege_while_army_frac=round(sfrac, 3),
                samples=n_samp,
                flags=flags,
            )
        )
        active = False

    for i, s in enumerate(samples):
        if s.contact:
            if not active:
                active = True
                start_i = i
                peak_own = s.own_army_n
                peak_enemy = s.enemy_combat_n
                peak_own_comp = dict(s.own_comp)
                peak_enemy_comp = dict(s.enemy_comp)
                underdog = 0
                siege = 0
                n_samp = 0
                hp_own0 = s.own_hp
                hp_enemy0 = s.enemy_hp
                hp_own_min = s.own_hp
                hp_enemy_min = s.enemy_hp
            last_contact_t = s.t
            n_samp += 1
            if s.own_army_n >= peak_own:
                peak_own = s.own_army_n
                peak_own_comp = dict(s.own_comp)
            if s.enemy_combat_n >= peak_enemy:
                peak_enemy = s.enemy_combat_n
                peak_enemy_comp = dict(s.enemy_comp)
            hp_own_min = min(hp_own_min, s.own_hp)
            hp_enemy_min = min(hp_enemy_min, s.enemy_hp)
            if s.local_own < s.local_enemy:
                underdog += 1
            # Siege pressure: own units chewing buildings while enemy army present.
            if s.local_enemy >= 3 and s.own_army_n > 0:
                if (s.near_structure_own / max(1, s.own_army_n)) >= 0.35:
                    siege += 1
        elif active and (s.t - last_contact_t) >= grace_s:
            # End at last contact sample index.
            end_i = i - 1
            while end_i > start_i and not samples[end_i].contact:
                end_i -= 1
            _close(max(start_i, end_i))

    if active:
        end_i = len(samples) - 1
        while end_i > start_i and not samples[end_i].contact:
            end_i -= 1
        _close(max(start_i, end_i))
    return engagements


def idle_with_army_seconds(samples: Sequence[Sample]) -> float:
    """
    Cumulative time with a sizable army and visible enemy combatants but no contact.
    """
    if len(samples) < 2:
        return 0.0
    total = 0.0
    for a, b in zip(samples, samples[1:]):
        idle = (
            a.own_army_n >= IDLE_MIN_ARMY
            and a.enemy_combat_n >= 1
            and not a.contact
        )
        if idle:
            total += max(0.0, b.t - a.t)
    return total


def idle_workers_seconds(samples: Sequence[Sample]) -> float:
    """Cumulative time with many idle (order-less) workers."""
    if len(samples) < 2:
        return 0.0
    total = 0.0
    for a, b in zip(samples, samples[1:]):
        if a.idle_workers >= IDLE_WORKERS_MIN:
            total += max(0.0, b.t - a.t)
    return total


def premature_expand_mining_seconds(samples: Sequence[Sample]) -> float:
    """
    Seconds with drones at an unfinished Hatch while ready lines under-mine.

    E2 / resource efficiency: morphing expos must not pull workers off an
    unsaturated ready main.
    """
    total = 0.0
    for a, b in zip(samples, samples[1:]):
        building = int(getattr(a, "building_bases", 0) or 0)
        ready = int(getattr(a, "ready_bases", 0) or 0)
        at_build = int(getattr(a, "workers_at_building_hatch", 0) or 0)
        on_mins = int(getattr(a, "workers_on_minerals", 0) or 0)
        if building < 1 or ready < 1:
            continue
        if at_build < PREMATURE_EXPAND_MIN_WORKERS:
            continue
        # Ready line still has clear open seats.
        if on_mins >= int(ready) * int(PREMATURE_EXPAND_READY_MINERS_PER_BASE):
            continue
        total += max(0.0, float(b.t) - float(a.t))
    return total


def unproductive_workers_seconds(samples: Sequence[Sample]) -> float:
    """Cumulative time with many non-mining workers (idle or wandering)."""
    if len(samples) < 2:
        return 0.0
    total = 0.0
    for a, b in zip(samples, samples[1:]):
        n = int(getattr(a, "unproductive_workers", 0) or 0)
        if n >= UNPRODUCTIVE_WORKERS_MIN:
            total += max(0.0, float(b.t) - float(a.t))
    return total


def peak_surplus_workers(samples: Sequence[Sample]) -> int:
    """
    Peak workers above soft saturation (16 mineral / base + small gas buffer).

    Matches SpeedMiningController trimming surplus mineral drones to idle.
    """
    peak = 0
    for s in samples:
        bases = max(1, int(s.own_bases))
        cap = bases * MAX_MINERAL_WORKERS_PER_BASE + bases * 3  # +gas
        surplus = int(s.own_workers) - cap - SURPLUS_WORKERS_MARGIN
        if surplus > peak:
            peak = surplus
    return peak


def max_bases(samples: Sequence[Sample]) -> int:
    return max((int(s.own_bases) for s in samples), default=0)


def read_supply(bot: Any) -> tuple[int, int]:
    """Return ``(supply_used, supply_cap)`` from the observer bot."""
    used = getattr(bot, "supply_used", None)
    cap = getattr(bot, "supply_cap", None)
    common = getattr(getattr(bot, "state", None), "common", None)
    if used is None and common is not None:
        used = getattr(common, "food_used", 0)
    if cap is None and common is not None:
        cap = getattr(common, "food_cap", 0)
    return int(used or 0), int(cap or 0)


def supply_curve_fields(sample: Sample) -> Dict[str, int]:
    """Supply values stored on each report curve row."""
    return {
        "supply_used": int(getattr(sample, "supply_used", 0) or 0),
        "supply_cap": int(getattr(sample, "supply_cap", 0) or 0),
    }


def bank_skew_seconds(
    samples: Sequence[Sample], *, gas_heavy: bool
) -> float:
    """
    Seconds floating a high bank of one resource while the other is low.

    ``gas_heavy=True`` → lots of vespene, few minerals (cannot spend gas tech /
    Roaches). ``False`` → mineral bank with empty gas (Baneling Nest / Roach
    morph starved).
    """
    if len(samples) < 2:
        return 0.0
    total = 0.0
    for a, b in zip(samples, samples[1:]):
        hi = int(a.vespene) if gas_heavy else int(a.minerals)
        lo = int(a.minerals) if gas_heavy else int(a.vespene)
        if hi >= BANK_HIGH and lo <= BANK_LOW:
            total += max(0.0, float(b.t) - float(a.t))
    return total


def floating_bank_seconds(samples: Sequence[Sample]) -> float:
    """
    Seconds with **both** mineral and gas banks high (spend failure).

    Skew flags only catch one-sided banks. Dual float (e.g. 2700/1600 at
    10:00) is a top-priority economy red flag — larva/tech/expand stalled.
    """
    if len(samples) < 2:
        return 0.0
    total = 0.0
    for a, b in zip(samples, samples[1:]):
        if int(a.minerals) >= FLOATING_BANK_MINERALS and int(a.vespene) >= FLOATING_BANK_GAS:
            total += max(0.0, float(b.t) - float(a.t))
    return total


def floating_bank_peak_trip(samples: Sequence[Sample]) -> bool:
    """True when peak banks both hit catastrophic levels (end-game dump fail)."""
    if not samples:
        return False
    peak_m = max((int(s.minerals) for s in samples), default=0)
    peak_g = max((int(s.vespene) for s in samples), default=0)
    return peak_m >= FLOATING_BANK_PEAK_MINERALS and peak_g >= FLOATING_BANK_PEAK_GAS


# Hatch cost — used by depleted_no_expand (keep in sync with economy planner).
_HATCHERY_COST_FOR_FLAG = 300


def depleted_no_expand_seconds(samples: Sequence[Sample]) -> float:
    """
    Seconds with a dying local mineral line while stuck on ≤2 bases.

    E4: SC2 'Mineral field depleted' / field &lt; ~100 must force a Hatch — not
    sit on 2-base with a mineral bank (Ultralove contain).
    """
    if len(samples) < 2:
        return 0.0
    total = 0.0
    for a, b in zip(samples, samples[1:]):
        if int(a.own_bases) > 2:
            continue
        if int(a.minerals) < int(_HATCHERY_COST_FOR_FLAG):
            continue
        raw = getattr(a, "min_local_minerals", None)
        if raw is None:
            continue
        try:
            if float(raw) >= float(LOW_MINERAL_FIELD):
                continue
        except (TypeError, ValueError):
            continue
        total += max(0.0, float(b.t) - float(a.t))
    return total


def min_local_mineral_contents(
    mineral_field: Sequence[Any],
    townhalls: Sequence[Any],
    *,
    radius: float = 15.0,
) -> Optional[float]:
    """Lowest remaining contents among patches near any townhall."""
    if not mineral_field or not townhalls:
        return None
    best: Optional[float] = None
    for m in mineral_field:
        raw = getattr(m, "mineral_contents", None)
        if raw is None:
            continue
        try:
            contents = float(raw)
        except (TypeError, ValueError):
            continue
        mpos = getattr(m, "position", None)
        if mpos is None:
            continue
        near = False
        for th in townhalls:
            thpos = getattr(th, "position", None)
            if thpos is None:
                continue
            try:
                if float(m.distance_to(th)) <= float(radius):
                    near = True
                    break
            except (TypeError, ValueError):
                try:
                    if float(mpos.distance_to(thpos)) <= float(radius):
                        near = True
                        break
                except (TypeError, ValueError):
                    continue
        if not near:
            continue
        best = contents if best is None else min(best, contents)
    return best


def missing_midgame_tech(samples: Sequence[Sample]) -> List[str]:
    """
    Structures the BO expects mid-game that never appear.

    Flags when we are past ``TECH_CHECK_T`` with gas / army online but no nest
    or warren (typical ling→bane / ling→roach transition failure).
    """
    late = [s for s in samples if s.t >= TECH_CHECK_T]
    if not late:
        return []
    last = late[-1]
    structs = dict(last.structures or {})
    peak_gas = max((int(s.vespene) for s in late), default=0)
    peak_army = max((int(s.own_army_n) for s in late), default=0)
    had_extractor = any(
        int((s.structures or {}).get("EXTRACTOR", 0)) >= 1 for s in late
    )
    missing: List[str] = []
    if had_extractor and peak_gas >= 100 and peak_army >= 8:
        if int(structs.get("BANELINGNEST", 0)) < 1 and int(
            structs.get("ROACHWARREN", 0)
        ) < 1:
            missing.append("missing_gas_tech")  # neither nest nor warren
        if int(structs.get("SPAWNINGPOOL", 0)) < 1:
            missing.append("missing_pool")
    # Nest up + gas bank + lings, but zero Banelings for a long stretch —
    # morph ability path broken (stale burnysc2 id / combat cancel).
    if baneling_morph_stall_seconds(samples) >= _BANELING_MORPH_STALL_S:
        missing.append("baneling_morph_stall")
    # Sliding-window flat gas (old whole-mid max-min missed 72→22 then flat).
    if _resource_income_stalled(
        samples, resource="vespene", structure="EXTRACTOR", after_t=180.0
    ):
        missing.append("gas_income_stalled")
    if _resource_income_stalled(
        samples, resource="minerals", structure="HATCHERY", after_t=180.0
    ):
        missing.append("mineral_income_stalled")
    return missing


# Nest ready + morph-affordable + army, yet no Baneling for this long → stall.
_BANELING_MORPH_STALL_S = 45.0
_BANELING_MORPH_MIN_ARMY = 8
_BANELING_MORPH_MIN_GAS = 50
_BANELING_MORPH_MIN_MINERALS = 25


def _baneling_count(comp: Optional[Dict[str, int]]) -> int:
    if not comp:
        return 0
    return int(comp.get("BANELING", 0) or 0) + int(
        comp.get("BANELINGBURROWED", 0) or 0
    )


def baneling_morph_stall_seconds(samples: Sequence[Sample]) -> float:
    """
    Seconds where Baneling Nest is present, banks can pay a morph, army is
    online, **Centrifugal Hooks is done**, and **zero** Banelings exist.

    Catches the Power-replay failure mode: nest finishes, Hooks done, gas
    climbs to hundreds, pure ling army, morph ability id wrong / cancelled →
    never a Baneling. Distinct from ``missing_gas_tech`` (no nest at all) and
    from intentional pre-Hooks gas save (**L40**).
    """
    total = 0.0
    for a, b in zip(samples, samples[1:]):
        structs = dict(a.structures or {})
        if int(structs.get("BANELINGNEST", 0) or 0) < 1:
            continue
        # L40: morph is gated until Hooks — do not flag the save-gas window.
        ups = sample_upgrades(a)
        if "CENTRIFICALHOOKS" not in ups and "CENTRIFUGALHOOKS" not in ups:
            continue
        if _baneling_count(a.own_comp) > 0:
            continue
        if int(a.own_army_n) < _BANELING_MORPH_MIN_ARMY:
            continue
        if int(a.vespene) < _BANELING_MORPH_MIN_GAS:
            continue
        if int(a.minerals) < _BANELING_MORPH_MIN_MINERALS:
            continue
        total += max(0.0, float(b.t) - float(a.t))
    return total


# Short hints for MD reports when a flag fires (keep actionable).
_FLAG_HINTS: Dict[str, str] = {
    "missing_gas_tech": (
        "Extractor + gas bank mid-game but no Baneling Nest / Roach Warren — "
        "bane/roach transition BUILD path stalled."
    ),
    "baneling_morph_stall": (
        "Baneling Nest + Centrifugal Hooks done, morph-affordable banks and "
        "army, but zero Banelings for ≥45s — check live morph ability id "
        "(`_resolve_baneling_morph_ability_id`) and combat morph latch "
        "(stale burnysc2 4121 vs live 4119 was the Power-replay bug). "
        "Pre-Hooks zero Banelings is intentional (L40)."
    ),
    "missing_pool": "Spawning Pool missing late with gas online — opening BO broke.",
    "chat_nest_placement_fail": (
        "Teacher chat: `no placement → BANELINGNEST` — pool-ring creep "
        "placement failed (crowded main / creep / can_place)."
    ),
    "chat_warren_placement_fail": (
        "Teacher chat: `no placement → ROACHWARREN` — pool-ring placement "
        "failed; check creep and hatch crowding."
    ),
    "chat_nest_builder_fail": (
        "Teacher chat: `no builder → BANELINGNEST` — no free drone to start "
        "the nest (all gas/building/reserved)."
    ),
    "chat_warren_builder_fail": (
        "Teacher chat: `no builder → ROACHWARREN` — no free drone to start "
        "the warren."
    ),
    "chat_third_hatch_blocked": (
        "Teacher chat: `block HATCHERY 3rd — …` — executor refused a 3rd "
        "Hatch before warren / 20 Roaches / Lair (ARMY_TECH). Persistent "
        "spam after Lair is morphing used to mean planner/executor mismatch "
        "(pending Lair / burrowed Roaches)."
    ),
    "chat_baneling_morph_issued_zero": (
        "Teacher chat: Baneling morph issued 0/N with nest + bank — live "
        "ability id / morph path failed that frame."
    ),
    "chat_roach_push_recalled_vs_air": (
        "L34: combat chat went from Roach PUSH to home_under_attack while "
        "≥12 Roaches and enemy Mutas / Brood Lords were up — the ball walked "
        "home for air it cannot shoot. Keep PUSH + burrow-split (L35/L36); "
        "Queens / home guards clear locally."
    ),
    "premature_expand_mining": (
        "Drones at a still-building Hatch while ready bases are under-saturated "
        "(E2). Unfinished expo ≠ local seats — keep mining the ready main until "
        "the Hatch finishes (`_iter_townhalls` ready-only)."
    ),
    "floating_bank": (
        "Both mineral and gas banks floated high (spend failure). Skew flags "
        "miss this. Usual cause: MINERAL_SATURATE held PRIMARY/DRONE-only so "
        "Glial/Roaches never spent gas — soft-complete stranded dual banks "
        "(`mineral_saturate_soft_done`). Spending resources is top priority."
    ),
    "depleted_no_expand": (
        "Local mineral field nearly empty (E4 / SC2 'Mineral field depleted') "
        "while stuck on ≤2 bases with Hatch minerals in the bank. Replacement "
        "expand must beat drone-cap / contain 3rd-pre-ARMY_TECH holds."
    ),
    "force_forward_staging_soft_lock": (
        "L32: early Ling/Baneling pack took free shots on the approach "
        "(below enemy ramp / staging) while stuck on move-only orders — "
        "classic Torches HG Marine bleed. Form-up must open / return fire "
        "when under fire with a dive-sized pack; do not soft-lock "
        "`move(staging)` under bio."
    ),
}


# Sustained flat bank with workers + structure alive → mining not producing.
_INCOME_STALL_WINDOW_S = 60.0
_INCOME_STALL_FLAT = 2
_INCOME_STALL_MIN_WORKERS = 8


def _resource_income_stalled(
    samples: Sequence[Sample],
    *,
    resource: str,
    structure: str,
    after_t: float,
) -> bool:
    """True if any ~60s window after ``after_t`` has a flat bank with workers."""
    mid = [s for s in samples if s.t >= after_t]
    if len(mid) < 8:
        return False
    for i, a in enumerate(mid):
        window = []
        for b in mid[i:]:
            if float(b.t) - float(a.t) > _INCOME_STALL_WINDOW_S:
                break
            window.append(b)
        if len(window) < 8:
            continue
        if max(int((s.structures or {}).get(structure, 0)) for s in window) < 1:
            continue
        if max(int(s.own_workers) for s in window) < _INCOME_STALL_MIN_WORKERS:
            continue
        vals = [int(getattr(s, resource, 0) or 0) for s in window]
        if max(vals) - min(vals) <= _INCOME_STALL_FLAT:
            return True
    return False


def gas_oversaturated_seconds(samples: Sequence[Sample]) -> float:
    """Seconds with more gas drones than 3 × ready extractors (thrash risk)."""
    if len(samples) < 2:
        return 0.0
    total = 0.0
    for a, b in zip(samples, samples[1:]):
        ext = int(getattr(a, "extractors", 0) or 0)
        on_gas = int(getattr(a, "workers_on_gas", 0) or 0)
        if ext >= 1 and on_gas > 3 * ext:
            total += max(0.0, float(b.t) - float(a.t))
    return total


def gas_undersaturated_seconds(samples: Sequence[Sample]) -> float:
    """Seconds with extractors up but fewer than 2 gas drones (wasted geyser)."""
    if len(samples) < 2:
        return 0.0
    total = 0.0
    for a, b in zip(samples, samples[1:]):
        ext = int(getattr(a, "extractors", 0) or 0)
        on_gas = int(getattr(a, "workers_on_gas", 0) or 0)
        workers = int(a.own_workers)
        if ext >= 1 and workers >= 10 and on_gas < min(2, 3 * ext):
            total += max(0.0, float(b.t) - float(a.t))
    return total


def gas_target_switch_rate(samples: Sequence[Sample]) -> float:
    """
    Gas-worker target changes per second after 3:00 with ≥2 extractors.

    High rate + many gas drones ⇒ drones bouncing extractor↔extractor
    (user observation: 7 drones thrash, zero income).
    """
    mid = [
        s
        for s in samples
        if s.t >= 180.0 and int(getattr(s, "extractors", 0) or 0) >= 2
    ]
    if len(mid) < 2:
        return 0.0
    switches = sum(int(getattr(s, "gas_target_switches", 0) or 0) for s in mid)
    duration = float(mid[-1].t) - float(mid[0].t)
    if duration <= 1.0:
        return 0.0
    return switches / duration


def no_attack_pressure_seconds(samples: Sequence[Sample]) -> float:
    """Army sitting at home with enemies alive and never contacting."""
    if len(samples) < 2:
        return 0.0
    total = 0.0
    for a, b in zip(samples, samples[1:]):
        near_enemy = (
            a.dist_to_enemy_main is not None and float(a.dist_to_enemy_main) <= 25.0
        )
        if (
            int(a.own_army_n) >= NO_ATTACK_ARMY
            and int(a.enemy_combat_n) >= 1
            and not a.contact
            and not near_enemy
        ):
            total += max(0.0, float(b.t) - float(a.t))
    return total


def no_scout_seconds(samples: Sequence[Sample]) -> float:
    """Overlords never leave the home pocket toward the enemy."""
    if len(samples) < 2:
        return 0.0
    total = 0.0
    for a, b in zip(samples, samples[1:]):
        if int(a.overlord_n) < 1:
            continue
        d = a.overlord_min_dist_enemy
        # Still parked near our side of the map (far from enemy main).
        if d is None or float(d) >= SCOUT_HOME_RADIUS:
            total += max(0.0, float(b.t) - float(a.t))
    return total


# Economy flags: thrash / saturation (resource gathering is core SC2).
_GAS_OVERSAT_S = 30.0
_GAS_UNDERSAT_S = 45.0
_GAS_THRASH_RATE = 0.35  # target switches / second with dual gas


def gas_bleed_with_mineral_bank_seconds(samples: Sequence[Sample]) -> float:
    """
    G14: post-warren minerals banked while gas drones are empty / undersat.

    Expand/saturate gas=0 is excluded via warren / Roach / Lair context.
    """
    if len(samples) < 2:
        return 0.0
    total = 0.0
    for a, b in zip(samples, samples[1:]):
        if not _post_warren_gas_context(a):
            continue
        if int(a.minerals) < _G14_MINERAL_BANK:
            continue
        ext = int(getattr(a, "extractors", 0) or 0)
        on_gas = int(getattr(a, "workers_on_gas", 0) or 0)
        if ext < 1:
            continue
        # Empty gas or below ~2/3 of seats while minerals sit high.
        seats = min(3 * ext, 6)
        if on_gas == 0 or on_gas < min(2, seats):
            total += max(0.0, float(b.t) - float(a.t))
    return total


def dual_gas_stall_seconds(samples: Sequence[Sample]) -> float:
    """
    G14: mineral bank + 2-base/Lair economy stuck on a single extractor.
    """
    if len(samples) < 2:
        return 0.0
    total = 0.0
    for a, b in zip(samples, samples[1:]):
        if int(a.minerals) < _G14_MINERAL_BANK:
            continue
        if int(getattr(a, "extractors", 0) or 0) != 1:
            continue
        structs = dict(a.structures or {})
        two_base = int(a.own_bases) >= 2 or int(structs.get("LAIR", 0) or 0) >= 1
        if not two_base and not _post_warren_gas_context(a):
            continue
        if int(a.own_workers) < 14:
            continue
        total += max(0.0, float(b.t) - float(a.t))
    return total


def home_guard_move_soft_lock_seconds(samples: Sequence[Sample]) -> float:
    """L18: home raid with ≥N Roaches move-only (not attacking)."""
    if len(samples) < 2:
        return 0.0
    total = 0.0
    for a, b in zip(samples, samples[1:]):
        if int(getattr(a, "home_raid_enemies", 0) or 0) < 1:
            continue
        if int(getattr(a, "home_raid_roaches_move_only", 0) or 0) < _HOME_GUARD_MOVE_ONLY_MIN:
            continue
        total += max(0.0, float(b.t) - float(a.t))
    return total


def force_forward_staging_soft_lock_seconds(samples: Sequence[Sample]) -> float:
    """
    L32: early approach with ≥N Lings/Banelings move-only under enemy fire.

    Torches / HG mains: form-up ``move(staging)`` soft-lock below the ramp
    while a Marine shoots — army bleeds without attacking.
    """
    if len(samples) < 2:
        return 0.0
    total = 0.0
    for a, b in zip(samples, samples[1:]):
        if float(a.t) > _STAGING_SOFT_LOCK_EARLY_T:
            continue
        if int(getattr(a, "approach_dive_move_only_under_fire", 0) or 0) < (
            _STAGING_SOFT_LOCK_MIN_DIVERS
        ):
            continue
        total += max(0.0, float(b.t) - float(a.t))
    return total


def diagnose_force_forward_staging_soft_lock(
    samples: Sequence[Sample], engagements: Sequence[Engagement]
) -> List[str]:
    """
    Flag L32 ramp / staging soft-lock (Torches Marine free-shots).

    Fires on sustained move-only-under-fire samples, or an early ling
    engagement that bleeds HP while dealing almost none near the enemy main.
    """
    if force_forward_staging_soft_lock_seconds(samples) >= _STAGING_SOFT_LOCK_S:
        return ["force_forward_staging_soft_lock"]
    for e in engagements:
        if float(e.start_t) > _STAGING_SOFT_LOCK_EARLY_T:
            continue
        ling_n = int((e.own_comp_start or {}).get("ZERGLING", 0) or 0) + int(
            (e.own_comp_peak or {}).get("ZERGLING", 0) or 0
        )
        bane_n = int((e.own_comp_start or {}).get("BANELING", 0) or 0) + int(
            (e.own_comp_peak or {}).get("BANELING", 0) or 0
        )
        if ling_n + bane_n < 6:
            continue
        if float(e.own_hp_lost) < _STAGING_SOFT_LOCK_OWN_HP:
            continue
        if float(e.enemy_hp_lost) > _STAGING_SOFT_LOCK_ENEMY_HP_MAX:
            continue
        window = [
            s
            for s in samples
            if float(e.start_t) - 1.0 <= float(s.t) <= float(e.end_t) + 1.0
        ]
        if any(
            int(getattr(s, "approach_dive_move_only_under_fire", 0) or 0)
            >= _STAGING_SOFT_LOCK_MIN_DIVERS
            for s in window
        ):
            return ["force_forward_staging_soft_lock"]
        # Fallback when order sampling missed: one-sided early bleed on the
        # approach band (16–50 from enemy main).
        if any(
            (d := getattr(s, "dist_to_enemy_main", None)) is not None
            and _APPROACH_MAIN_MIN <= float(d) <= _APPROACH_MAIN_MAX
            for s in window
        ):
            return ["force_forward_staging_soft_lock"]
    return []


def diagnose_tunneling_claws(
    samples: Sequence[Sample], engagements: Sequence[Engagement]
) -> List[str]:
    """
    L21: Claws finished, Roaches fight and take damage, never burrow.
    """
    claws_samples = [s for s in samples if sample_has_upgrade(s, "TUNNELINGCLAWS")]
    if not claws_samples:
        return []
    t0 = float(claws_samples[0].t)
    after = [s for s in samples if float(s.t) >= t0]
    if max(int(getattr(s, "burrowed_roaches", 0) or 0) for s in after) > 0:
        return []
    peak_roaches = max((roach_count(s.own_comp) for s in after), default=0)
    if peak_roaches < _CLAWS_UNUSED_MIN_ROACHES:
        return []
    hurt = False
    for e in engagements:
        if float(e.end_t) < t0:
            continue
        if float(e.own_hp_lost) < _CLAWS_UNUSED_HP_LOST:
            continue
        if (
            roach_count(e.own_comp_peak) >= _CLAWS_UNUSED_MIN_ROACHES
            or roach_count(e.own_comp_start) >= _CLAWS_UNUSED_MIN_ROACHES
        ):
            hurt = True
            break
    if not hurt:
        return []
    return ["tunneling_claws_unused"]


def diagnose_game(
    samples: Sequence[Sample], engagements: Sequence[Engagement]
) -> List[str]:
    flags: List[str] = []
    idle_s = idle_with_army_seconds(samples)
    if idle_s >= IDLE_WITH_ARMY_S:
        flags.append("idle_with_army")
    idle_w = idle_workers_seconds(samples)
    if idle_w >= IDLE_WORKERS_S:
        flags.append("idle_workers")
    unprod_s = unproductive_workers_seconds(samples)
    if unprod_s >= UNPRODUCTIVE_WORKERS_S:
        # Includes move-to-hatch wanderers that ``idle_workers`` misses.
        flags.append("unproductive_workers")
    if premature_expand_mining_seconds(samples) >= PREMATURE_EXPAND_S:
        flags.append("premature_expand_mining")
    if peak_surplus_workers(samples) >= IDLE_WORKERS_MIN:
        flags.append("surplus_workers")
    # Stalled on ≤2 bases while floating a big worker count late game.
    if samples and max_bases(samples) <= 2:
        late = [s for s in samples if s.t >= 360.0]
        if late and max(s.own_workers for s in late) >= 40:
            flags.append("expand_stall")
    if bank_skew_seconds(samples, gas_heavy=True) >= BANK_SKEW_S:
        flags.append("bank_gas_starved")  # gas bank, no minerals to spend
    if bank_skew_seconds(samples, gas_heavy=False) >= BANK_SKEW_S:
        flags.append("bank_minerals_starved")  # mineral bank, no gas
    if (
        floating_bank_seconds(samples) >= FLOATING_BANK_S
        or floating_bank_peak_trip(samples)
    ):
        flags.append("floating_bank")
    if depleted_no_expand_seconds(samples) >= DEPLETED_NO_EXPAND_S:
        flags.append("depleted_no_expand")
    if gas_oversaturated_seconds(samples) >= _GAS_OVERSAT_S:
        flags.append("gas_oversaturated")  # >3 drones / extractor
    if gas_undersaturated_seconds(samples) >= _GAS_UNDERSAT_S:
        flags.append("gas_undersaturated")
    thrash = gas_target_switch_rate(samples)
    if thrash >= _GAS_THRASH_RATE:
        # Dual-gas drones bouncing between extractors → near-zero income.
        flags.append("gas_worker_thrash")
    if gas_bleed_with_mineral_bank_seconds(samples) >= _G14_GAS_BLEED_S:
        flags.append("gas_bleed_with_mineral_bank")
    if dual_gas_stall_seconds(samples) >= _DUAL_GAS_STALL_S:
        flags.append("dual_gas_stall")
    if home_guard_move_soft_lock_seconds(samples) >= _HOME_GUARD_SOFT_LOCK_S:
        flags.append("home_guard_move_soft_lock")
    for f in diagnose_force_forward_staging_soft_lock(samples, engagements):
        if f not in flags:
            flags.append(f)
    for f in diagnose_tunneling_claws(samples, engagements):
        if f not in flags:
            flags.append(f)
    for f in missing_midgame_tech(samples):
        if f not in flags:
            flags.append(f)
    if no_attack_pressure_seconds(samples) >= NO_ATTACK_S and not engagements:
        flags.append("no_attack")
    elif no_attack_pressure_seconds(samples) >= NO_ATTACK_S:
        flags.append("late_attack")
    if no_scout_seconds(samples) >= NO_SCOUT_S:
        flags.append("no_scout")
    for e in engagements:
        for f in e.flags:
            if f not in flags:
                flags.append(f)
    return flags


def parse_economy_window(text: str) -> Tuple[float, float]:
    """Parse an economy window with the same START-END form as combat mode."""
    try:
        return parse_combat_window(text)
    except ValueError as exc:
        raise ValueError(str(exc).replace("combat window", "economy window")) from exc


def time_in_economy_windows(
    t: float, windows: Optional[Sequence[Tuple[float, float]]]
) -> bool:
    if not windows:
        return True
    return time_in_combat_windows(t, windows)


def new_economy_state() -> Dict[str, Any]:
    return {
        "last_target": {},
        "carry_since": {},
        "order_since": {},
        "order_key": {},
        "prev_hall_dist": {},
        "gather_since": {},
        "gather_contents": {},
        "stuck_open": {},
        "stuck_done": [],
    }


def _unit_tag(unit: Any) -> Optional[int]:
    tag = getattr(unit, "tag", None)
    try:
        return int(tag) if tag is not None else None
    except (TypeError, ValueError):
        return None


def _unit_xy(unit: Any) -> Tuple[Optional[float], Optional[float]]:
    pos = getattr(unit, "position", None)
    if pos is None:
        return None, None
    try:
        return round(float(pos.x), 2), round(float(pos.y), 2)
    except (TypeError, ValueError, AttributeError):
        return None, None


def _dist_units(a: Any, b: Any) -> Optional[float]:
    try:
        return float(a.distance_to(b))
    except Exception:
        ax, ay = _unit_xy(a)
        bx, by = _unit_xy(b)
        if None in (ax, ay, bx, by):
            return None
        return math.hypot(float(ax) - float(bx), float(ay) - float(by))


def _buff_names(unit: Any) -> Set[str]:
    names: Set[str] = set()
    try:
        for buff in list(getattr(unit, "buffs", None) or []):
            names.add(str(getattr(buff, "name", buff) or "").upper())
    except Exception:
        return names
    return names


def worker_carry_info(unit: Any) -> Dict[str, Any]:
    """Carrying flags and the amount those buffs represent."""
    names = _buff_names(unit)
    high_yield = "CARRYHIGHYIELDMINERALFIELDMINERALS" in names
    minerals = bool(getattr(unit, "is_carrying_minerals", False)) or high_yield or (
        "CARRYMINERALFIELDMINERALS" in names
    )
    gas = bool(getattr(unit, "is_carrying_vespene", False)) or any(
        "VESPENE" in name and "CARRY" in name for name in names
    )
    amount = 0
    kind = None
    if high_yield:
        amount = HIGH_YIELD_CARRY_AMOUNT
        kind = "high_yield_minerals"
        minerals = True
    elif minerals:
        amount = MINERAL_CARRY_AMOUNT
        kind = "minerals"
    elif gas:
        amount = GAS_CARRY_AMOUNT
        kind = "gas"
    return {
        "carrying_minerals": bool(minerals),
        "carrying_high_yield": bool(high_yield),
        "carrying_gas": bool(gas),
        "carry_kind": kind,
        "carry_amount": amount,
    }


def _order_signature(unit: Any) -> str:
    parts = []
    for order in list(getattr(unit, "orders", None) or []):
        ability = getattr(order, "ability", None)
        name = str(getattr(ability, "name", ability) or "")
        target = getattr(order, "target", None)
        parts.append(f"{name}:{target}")
    return "|".join(parts)


def _order_rows(unit: Any) -> List[Dict[str, Any]]:
    row = unit_position_row(unit)
    if row is None:
        return []
    return list(row.get("orders") or [])


def _contents(unit: Any, attr: str) -> Optional[int]:
    raw = getattr(unit, attr, None)
    if raw is None:
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


def _nearest_townhall(
    unit: Any, townhalls: Sequence[Any]
) -> Tuple[Optional[Any], Optional[float]]:
    best = None
    best_d = None
    for hall in townhalls:
        dist = _dist_units(unit, hall)
        if dist is None:
            continue
        if best_d is None or dist < best_d:
            best_d = dist
            best = hall
    return best, best_d


def _resource_contents_by_tag(
    minerals: Sequence[Any], extractors: Sequence[Any], geysers: Sequence[Any]
) -> Dict[int, int]:
    out: Dict[int, int] = {}
    for patch in minerals:
        tag = _unit_tag(patch)
        amount = _contents(patch, "mineral_contents")
        if tag is not None and amount is not None:
            out[tag] = amount
    for geyser in list(extractors) + list(geysers):
        tag = _unit_tag(geyser)
        amount = _contents(geyser, "vespene_contents")
        if tag is not None and amount is not None:
            out[tag] = amount
    return out


def _close_stuck(
    state: Dict[str, Any],
    key: Tuple[int, str],
    t: float,
    *,
    min_s: float,
) -> None:
    opened = state["stuck_open"].pop(key, None)
    if not opened:
        return
    start = float(opened["start_t"])
    if float(t) - start < float(min_s):
        return
    state["stuck_done"].append(
        {
            "tag": key[0],
            "reason": key[1],
            "start_t": round(start, 2),
            "end_t": round(float(t), 2),
            "start_fmt": format_time(start),
            "end_fmt": format_time(float(t)),
            "duration_s": round(float(t) - start, 2),
        }
    )


def finalize_economy_stuck(state: Dict[str, Any], t: float) -> List[Dict[str, Any]]:
    for key, opened in list(state.get("stuck_open", {}).items()):
        min_s = (
            ECONOMY_GATHER_STUCK_S
            if key[1] == "gathering_no_progress"
            else ECONOMY_STUCK_S
        )
        _close_stuck(state, key, float(t), min_s=min_s)
    return list(state.get("stuck_done") or [])


def _note_stuck(
    state: Dict[str, Any],
    tag: int,
    reason: str,
    active: bool,
    t: float,
) -> None:
    key = (int(tag), reason)
    min_s = ECONOMY_GATHER_STUCK_S if reason == "gathering_no_progress" else ECONOMY_STUCK_S
    if active:
        state["stuck_open"].setdefault(key, {"start_t": float(t)})
        return
    if key in state["stuck_open"]:
        _close_stuck(state, key, float(t), min_s=min_s)


def economy_snapshot(
    t: float,
    loop: int,
    *,
    workers: Sequence[Any],
    townhalls: Sequence[Any],
    minerals: Sequence[Any],
    extractors: Sequence[Any],
    geysers: Sequence[Any],
    minerals_bank: int,
    vespene_bank: int,
    supply_used: int,
    supply_cap: int,
    mineral_income: Optional[float],
    gas_income: Optional[float],
    state: Dict[str, Any],
) -> Dict[str, Any]:
    """One economy sample with saturation, cargo, and remaining resources."""
    contents = _resource_contents_by_tag(minerals, extractors, geysers)
    mineral_by_tag = {
        tag: patch
        for patch in minerals
        if (tag := _unit_tag(patch)) is not None
    }
    extractor_by_tag = {
        tag: ext
        for ext in extractors
        if (tag := _unit_tag(ext)) is not None
    }
    geyser_to_extractor: Dict[int, int] = {}
    for geyser in geysers:
        gtag = _unit_tag(geyser)
        if gtag is None:
            continue
        nearest = None
        nearest_d = None
        for ext in extractors:
            dist = _dist_units(geyser, ext)
            if dist is None or dist > 3.0:
                continue
            if nearest_d is None or dist < nearest_d:
                nearest_d = dist
                nearest = _unit_tag(ext)
        if nearest is not None:
            geyser_to_extractor[gtag] = nearest

    gas_tags = set(extractor_by_tag) | set(geyser_to_extractor)
    worker_rows: List[Dict[str, Any]] = []
    mineral_workers = 0
    gas_workers = 0
    long_distance = 0
    idle_n = 0
    unprod_n = 0
    workers_on_patch: Dict[int, int] = {}
    workers_on_extractor: Dict[int, int] = {}
    base_mineral_workers: Dict[int, int] = {}

    for worker in workers:
        tag = _unit_tag(worker)
        if tag is None:
            continue
        carry = worker_carry_info(worker)
        target = _order_target_tag(worker)
        if target is not None and target in geyser_to_extractor:
            target = geyser_to_extractor[target]
        gathering = bool(getattr(worker, "is_gathering", False))
        returning = bool(getattr(worker, "is_returning", False))
        idle = worker_is_idle(worker)
        moving = bool(getattr(worker, "is_moving", False))
        if target is not None and (target in mineral_by_tag or target in extractor_by_tag):
            state["last_target"][tag] = int(target)
        work_target = state["last_target"].get(tag)
        if carry["carrying_gas"] or (
            work_target in extractor_by_tag and (gathering or returning or moving or carry["carrying_gas"])
        ):
            role = "gas"
        elif carry["carrying_minerals"] or (
            work_target in mineral_by_tag and (gathering or returning or moving or carry["carrying_minerals"])
        ):
            role = "minerals"
        elif target in extractor_by_tag or target in gas_tags:
            role = "gas"
            state["last_target"][tag] = int(target if target in extractor_by_tag else geyser_to_extractor.get(target, target))
            work_target = state["last_target"][tag]
        else:
            role = "other"

        if idle:
            idle_n += 1
        if worker_is_unproductive(worker):
            unprod_n += 1

        hall, hall_dist = _nearest_townhall(worker, townhalls)
        hall_tag = _unit_tag(hall) if hall is not None else None
        patch = mineral_by_tag.get(work_target) if work_target is not None else None
        patch_hall, patch_hall_dist = (
            _nearest_townhall(patch, townhalls) if patch is not None else (None, None)
        )
        long_distance_worker = bool(
            role == "minerals"
            and patch_hall_dist is not None
            and patch_hall_dist > ECONOMY_BASE_RADIUS
        )
        if role == "minerals":
            mineral_workers += 1
            if long_distance_worker:
                long_distance += 1
            elif patch_hall is not None:
                base_tag = _unit_tag(patch_hall)
                if base_tag is not None:
                    base_mineral_workers[base_tag] = base_mineral_workers.get(base_tag, 0) + 1
            if work_target in mineral_by_tag:
                workers_on_patch[int(work_target)] = workers_on_patch.get(int(work_target), 0) + 1
        if role == "gas":
            gas_workers += 1
            gas_target = work_target
            if carry["carrying_gas"] and extractors:
                nearest_ext, _dist = _nearest_townhall(worker, extractors)
                # nearest extractor, not townhall: reuse distance loop
                best = None
                best_d = None
                for ext in extractors:
                    dist = _dist_units(worker, ext)
                    if dist is None:
                        continue
                    if best_d is None or dist < best_d:
                        best_d = dist
                        best = _unit_tag(ext)
                if best is not None:
                    gas_target = best
            if gas_target in extractor_by_tag:
                workers_on_extractor[int(gas_target)] = (
                    workers_on_extractor.get(int(gas_target), 0) + 1
                )

        if carry["carry_amount"] > 0:
            state["carry_since"].setdefault(tag, float(t))
        else:
            state["carry_since"].pop(tag, None)
        signature = _order_signature(worker)
        if state["order_key"].get(tag) != signature:
            state["order_key"][tag] = signature
            state["order_since"][tag] = float(t)
        carry_s = (
            round(float(t) - float(state["carry_since"][tag]), 2)
            if tag in state["carry_since"]
            else 0.0
        )
        order_s = round(float(t) - float(state["order_since"].get(tag, t)), 2)

        prev_dist = state["prev_hall_dist"].get(tag)
        moving_toward_hall = (
            hall_dist is not None
            and prev_dist is not None
            and float(hall_dist) < float(prev_dist) - 0.05
        )
        if hall_dist is not None:
            state["prev_hall_dist"][tag] = float(hall_dist)

        carrying = carry["carry_amount"] > 0
        _note_stuck(
            state,
            tag,
            "carrying_not_returning",
            carrying and not returning and not moving_toward_hall,
            float(t),
        )
        _note_stuck(
            state,
            tag,
            "returning_empty",
            returning and not carrying,
            float(t),
        )

        target_amount = contents.get(int(work_target)) if work_target is not None else None
        if gathering and not carrying and work_target is not None:
            prev_amount = state["gather_contents"].get(tag)
            if tag not in state["gather_since"] or prev_amount != target_amount:
                state["gather_since"][tag] = float(t)
                state["gather_contents"][tag] = target_amount
            stalled = float(t) - float(state["gather_since"][tag]) >= ECONOMY_GATHER_STUCK_S
        else:
            state["gather_since"].pop(tag, None)
            state["gather_contents"].pop(tag, None)
            stalled = False
        _note_stuck(state, tag, "gathering_no_progress", stalled, float(t))

        waiting_outside = False
        if (
            role == "gas"
            and work_target in extractor_by_tag
            and not carrying
        ):
            ext = extractor_by_tag[int(work_target)]
            dist_ext = _dist_units(worker, ext)
            inside_count = int(getattr(ext, "assigned_harvesters", 0) or 0)
            if dist_ext is not None and dist_ext > 2.2 and inside_count >= 3:
                waiting_outside = True
        _note_stuck(state, tag, "waiting_outside_full_extractor", waiting_outside, float(t))

        near_resource = False
        if idle and not carrying:
            for resource in list(minerals) + list(extractors):
                dist = _dist_units(worker, resource)
                if dist is not None and dist <= 2.5:
                    near_resource = True
                    break
        _note_stuck(state, tag, "idle_beside_resource", near_resource, float(t))

        x, y = _unit_xy(worker)
        if idle:
            activity = "idle"
        elif returning:
            activity = "returning"
        elif gathering:
            activity = "gathering"
        elif moving:
            activity = "moving"
        else:
            activity = "other"
        worker_rows.append(
            {
                "tag": tag,
                "x": x,
                "y": y,
                "orders": _order_rows(worker),
                "order_target": target,
                "activity": activity,
                "role": role,
                "carrying_minerals": carry["carrying_minerals"],
                "carrying_high_yield": carry["carrying_high_yield"],
                "carrying_gas": carry["carrying_gas"],
                "carry_kind": carry["carry_kind"],
                "carry_amount": carry["carry_amount"],
                "work_target": work_target,
                "carry_s": carry_s,
                "order_s": order_s,
                "long_distance": long_distance_worker,
                "base_tag": hall_tag,
            }
        )

    bases_out: List[Dict[str, Any]] = []
    for hall in townhalls:
        hall_tag = _unit_tag(hall)
        if hall_tag is None:
            continue
        patches = []
        for patch in minerals:
            dist = _dist_units(patch, hall)
            if dist is None or dist > ECONOMY_BASE_RADIUS:
                continue
            nearest, _nearest_d = _nearest_townhall(patch, townhalls)
            if _unit_tag(nearest) != hall_tag:
                continue
            patches.append(patch)
        live_patches = [
            patch
            for patch in patches
            if (_contents(patch, "mineral_contents") or 0) > 0
        ]
        seats = 2 * len(live_patches)
        assigned = int(base_mineral_workers.get(hall_tag, 0))
        saturation = round(assigned / seats, 3) if seats else 0.0
        x, y = _unit_xy(hall)
        bases_out.append(
            {
                "tag": hall_tag,
                "type": type_name(hall),
                "x": x,
                "y": y,
                "ready": bool(getattr(hall, "is_ready", True)),
                "patch_tags": [_unit_tag(patch) for patch in patches],
                "live_patches": len(live_patches),
                "seat_capacity": seats,
                "mineral_workers": assigned,
                "saturation": saturation,
            }
        )

    patch_rows = []
    for patch in minerals:
        tag = _unit_tag(patch)
        x, y = _unit_xy(patch)
        nearest, dist = _nearest_townhall(patch, townhalls)
        patch_rows.append(
            {
                "tag": tag,
                "type": type_name(patch),
                "x": x,
                "y": y,
                "remaining": _contents(patch, "mineral_contents"),
                "workers": int(workers_on_patch.get(tag, 0)) if tag is not None else 0,
                "base_tag": _unit_tag(nearest) if nearest is not None else None,
                "long_distance": bool(dist is not None and dist > ECONOMY_BASE_RADIUS),
            }
        )

    extractor_rows = []
    for ext in extractors:
        tag = _unit_tag(ext)
        x, y = _unit_xy(ext)
        remaining = _contents(ext, "vespene_contents")
        if remaining is None:
            for geyser in geysers:
                dist = _dist_units(ext, geyser)
                if dist is not None and dist <= 3.0:
                    remaining = _contents(geyser, "vespene_contents")
                    break
        extractor_rows.append(
            {
                "tag": tag,
                "type": type_name(ext),
                "x": x,
                "y": y,
                "remaining": remaining,
                "workers": int(workers_on_extractor.get(tag, 0)) if tag is not None else 0,
                "assigned_harvesters": int(getattr(ext, "assigned_harvesters", 0) or 0),
                "ideal_harvesters": int(getattr(ext, "ideal_harvesters", 0) or 0),
            }
        )

    return {
        "t": round(float(t), 2),
        "t_fmt": format_time(float(t)),
        "loop": int(loop),
        "minerals": int(minerals_bank),
        "vespene": int(vespene_bank),
        "supply_used": int(supply_used),
        "supply_cap": int(supply_cap),
        "mineral_income_per_min": None
        if mineral_income is None
        else round(float(mineral_income), 1),
        "gas_income_per_min": None if gas_income is None else round(float(gas_income), 1),
        "workers": len(worker_rows),
        "idle_workers": idle_n,
        "unproductive_workers": unprod_n,
        "mineral_workers": mineral_workers,
        "gas_workers": gas_workers,
        "long_distance_mineral_workers": long_distance,
        "bases": bases_out,
        "patches": patch_rows,
        "extractors": extractor_rows,
        "worker_rows": worker_rows,
    }


def economy_markdown_lines(
    samples: Sequence[Dict[str, Any]],
    stuck: Sequence[Dict[str, Any]],
) -> List[str]:
    """Compact economy summary without per-worker rows."""
    lines = [
        "## Economy detail",
        "",
        "Income, saturation, gas occupancy, remaining resources, and stuck workers.",
        "",
    ]
    if not samples:
        lines.append("_No economy samples._")
        lines.append("")
        return lines

    lines.extend(
        [
            "| t | minerals | gas | mineral income/min | gas income/min | workers | mineral workers | gas workers | long-distance |",
            "|---|----------|-----|--------------------|----------------|---------|-----------------|-------------|---------------|",
        ]
    )
    last_t = None
    for row in samples:
        t = float(row.get("t") or 0.0)
        if last_t is not None and t - last_t < 30.0 and row is not samples[-1]:
            continue
        last_t = t
        lines.append(
            f"| {row.get('t_fmt')} | {row.get('minerals')} | {row.get('vespene')} | "
            f"{row.get('mineral_income_per_min')} | {row.get('gas_income_per_min')} | "
            f"{row.get('workers')} | {row.get('mineral_workers')} | {row.get('gas_workers')} | "
            f"{row.get('long_distance_mineral_workers')} |"
        )
    lines.append("")

    def _base_line(sample: Dict[str, Any]) -> str:
        parts = []
        for base in sample.get("bases") or []:
            parts.append(
                f"{base.get('tag')}: {base.get('mineral_workers')}/{base.get('seat_capacity')} "
                f"({base.get('saturation')})"
            )
        return ", ".join(parts) if parts else "-"

    def _gas_line(sample: Dict[str, Any]) -> str:
        parts = []
        for ext in sample.get("extractors") or []:
            parts.append(
                f"{ext.get('tag')}: {ext.get('workers')} observed, "
                f"assigned {ext.get('assigned_harvesters')}/{ext.get('ideal_harvesters')}, "
                f"left {ext.get('remaining')}"
            )
        return "; ".join(parts) if parts else "-"

    def _remaining(sample: Dict[str, Any]) -> str:
        minerals_left = sum(int(p.get("remaining") or 0) for p in sample.get("patches") or [])
        gas_left = sum(int(e.get("remaining") or 0) for e in sample.get("extractors") or [])
        lowest = None
        for patch in sample.get("patches") or []:
            amount = patch.get("remaining")
            if amount is None:
                continue
            if lowest is None or int(amount) < lowest:
                lowest = int(amount)
        return f"minerals left {minerals_left}, gas left {gas_left}, lowest patch {lowest}"

    first = samples[0]
    last = samples[-1]
    lines.extend(
        [
            f"- saturation at start ({first.get('t_fmt')}): {_base_line(first)}",
            f"- saturation at end ({last.get('t_fmt')}): {_base_line(last)}",
            f"- gas at start: {_gas_line(first)}",
            f"- gas at end: {_gas_line(last)}",
            f"- remaining at start: {_remaining(first)}",
            f"- remaining at end: {_remaining(last)}",
            "",
            "Stuck workers:",
            "",
        ]
    )
    if not stuck:
        lines.append("_No stuck workers._")
        lines.append("")
    else:
        lines.extend(
            [
                "| start | end | worker | reason | seconds |",
                "|-------|-----|--------|--------|---------|",
            ]
        )
        for row in stuck:
            lines.append(
                f"| {row.get('start_fmt')} | {row.get('end_fmt')} | {row.get('tag')} | "
                f"{row.get('reason')} | {row.get('duration_s')} |"
            )
        lines.append("")
    return lines


def parse_replay_time(text: str) -> float:
    """Parse seconds or ``mm:ss`` into in-game seconds."""
    raw = str(text).strip()
    if not raw:
        raise ValueError("empty replay time")
    if ":" in raw:
        parts = raw.split(":")
        if len(parts) != 2:
            raise ValueError(f"invalid replay time: {text}")
        return int(parts[0]) * 60 + float(parts[1])
    return float(raw)


def parse_combat_window(text: str) -> Tuple[float, float]:
    """Parse ``START-END`` where each side is seconds or ``mm:ss``."""
    raw = str(text).strip()
    if "-" not in raw:
        raise ValueError(f"combat window must be START-END: {text}")
    left, right = raw.split("-", 1)
    start = parse_replay_time(left)
    end = parse_replay_time(right)
    if end < start:
        raise ValueError(f"combat window ends before it starts: {text}")
    return start, end


def time_in_combat_windows(
    t: float, windows: Sequence[Tuple[float, float]]
) -> bool:
    now = float(t)
    return any(float(start) <= now <= float(end) for start, end in windows)


def _engagement_field(engagement: Any, name: str, default: Any = 0) -> Any:
    if isinstance(engagement, dict):
        return engagement.get(name, default)
    return getattr(engagement, name, default)


def engagement_is_heavy_loss(engagement: Any) -> bool:
    """True when a fight loses a large share of the army or a lot of hit points."""
    own_lost = float(_engagement_field(engagement, "own_hp_lost", 0.0) or 0.0)
    start_n = int(_engagement_field(engagement, "own_n_start", 0) or 0)
    end_n = int(_engagement_field(engagement, "own_n_end", 0) or 0)
    drop = start_n - end_n
    if own_lost >= HEAVY_LOSS_HP:
        return True
    if drop >= HEAVY_LOSS_ARMY_DROP and own_lost >= 80.0:
        return True
    if start_n >= 6 and end_n <= start_n * 0.5 and own_lost >= 80.0:
        return True
    return False


def heavy_loss_windows(
    engagements: Sequence[Any],
    *,
    pad_s: float = COMBAT_WINDOW_PAD_S,
) -> List[Dict[str, Any]]:
    """Fight windows worth a combat-mode pass after the normal report."""
    out: List[Dict[str, Any]] = []
    for i, engagement in enumerate(engagements, 1):
        if not engagement_is_heavy_loss(engagement):
            continue
        start = float(_engagement_field(engagement, "start_t", 0.0) or 0.0)
        end = float(_engagement_field(engagement, "end_t", start) or start)
        padded_start = max(0.0, start - float(pad_s))
        padded_end = end + float(pad_s)
        out.append(
            {
                "engagement": i,
                "start_t": round(padded_start, 2),
                "end_t": round(padded_end, 2),
                "start": format_time(padded_start),
                "end": format_time(padded_end),
                "own_hp_lost": float(
                    _engagement_field(engagement, "own_hp_lost", 0.0) or 0.0
                ),
                "own_n_start": int(
                    _engagement_field(engagement, "own_n_start", 0) or 0
                ),
                "own_n_end": int(_engagement_field(engagement, "own_n_end", 0) or 0),
            }
        )
    return out


def combat_windows_from_report(
    report: Dict[str, Any],
    *,
    engagement_indices: Optional[Sequence[int]] = None,
    pad_s: float = COMBAT_WINDOW_PAD_S,
    heavy_only: bool = True,
) -> List[Tuple[float, float]]:
    """Build combat windows from a previous normal report."""
    rows = list(report.get("engagements") or [])
    chosen: List[Dict[str, Any]] = []
    if engagement_indices:
        for idx in engagement_indices:
            if int(idx) < 1 or int(idx) > len(rows):
                raise ValueError(f"engagement {idx} is not in the report")
            chosen.append(rows[int(idx) - 1])
    else:
        for row in rows:
            if heavy_only and not engagement_is_heavy_loss(row):
                continue
            chosen.append(row)
    windows: List[Tuple[float, float]] = []
    for row in chosen:
        start = float(row.get("start_t", 0.0) or 0.0)
        end = float(row.get("end_t", start) or start)
        windows.append((max(0.0, start - float(pad_s)), end + float(pad_s)))
    return windows


def _combat_num(unit: Any, name: str, default: Optional[float] = None) -> Optional[float]:
    try:
        val = getattr(unit, name, default)
        if val is None:
            return default
        return round(float(val), 2)
    except Exception:
        return default


def _combat_flag(unit: Any, name: str) -> bool:
    try:
        return bool(getattr(unit, name, False))
    except Exception:
        return False


def combat_unit_row(unit: Any, *, side: str) -> Optional[Dict[str, Any]]:
    """Combat state for one unit: health, cooldown, cloak, burrow, energy, orders."""
    base = unit_position_row(unit)
    if base is None:
        return None
    cloak = getattr(unit, "cloak", None)
    cloak_name = getattr(cloak, "name", None)
    if cloak_name is None and cloak is not None:
        cloak_name = str(cloak)
    buffs: List[str] = []
    try:
        for buff in list(getattr(unit, "buffs", None) or []):
            buffs.append(str(getattr(buff, "name", buff)))
    except Exception:
        buffs = []
    try:
        engaged = int(getattr(unit, "engaged_target_tag", 0) or 0)
    except (TypeError, ValueError):
        engaged = 0
    row = dict(base)
    row.update(
        {
            "side": side,
            "health": _combat_num(unit, "health"),
            "health_max": _combat_num(unit, "health_max"),
            "shield": _combat_num(unit, "shield"),
            "shield_max": _combat_num(unit, "shield_max"),
            "energy": _combat_num(unit, "energy"),
            "energy_max": _combat_num(unit, "energy_max"),
            "weapon_cooldown": _combat_num(unit, "weapon_cooldown"),
            "weapon_ready": _combat_flag(unit, "weapon_ready"),
            "cloak": cloak_name,
            "cloaked": _combat_flag(unit, "is_cloaked"),
            "revealed": _combat_flag(unit, "is_revealed"),
            "burrowed": _combat_flag(unit, "is_burrowed"),
            "flying": _combat_flag(unit, "is_flying"),
            "visible": _combat_flag(unit, "is_visible")
            if hasattr(unit, "is_visible")
            else True,
            "hallucination": _combat_flag(unit, "is_hallucination"),
            "detector": _combat_flag(unit, "is_detector"),
            "attacking": _combat_flag(unit, "is_attacking"),
            "moving": _combat_flag(unit, "is_moving"),
            "idle": _combat_flag(unit, "is_idle"),
            "engaged_target_tag": engaged,
            "facing": _combat_num(unit, "facing"),
            "armor": _combat_num(unit, "armor"),
            "ground_range": _combat_num(unit, "ground_range"),
            "air_range": _combat_num(unit, "air_range"),
            "buffs": buffs,
            "detect_range": _combat_num(unit, "detect_range"),
            "radar_range": _combat_num(unit, "radar_range"),
            "powered": _combat_flag(unit, "is_powered")
            if hasattr(unit, "is_powered")
            else None,
            "cargo_used": _combat_num(unit, "cargo_used"),
            "passenger_tags": _passenger_tags(unit),
            "sieged": type_name(unit)
            in {"SIEGETANKSIEGED", "LIBERATORAG", "WIDOWMINEBURROWED"},
        }
    )
    return row


def _passenger_tags(unit: Any) -> List[int]:
    tags: List[int] = []
    raw = getattr(unit, "passengers_tags", None)
    if raw is None:
        raw = getattr(unit, "passengers", None)
    try:
        for item in list(raw or []):
            tag = getattr(item, "tag", item)
            tags.append(int(tag))
    except Exception:
        return []
    return sorted(tags)


_LIBERATOR_SIEGE_EFFECTS = {
    "LIBERATORTARGETMORPHDELAYPERSISTENT",
    "LIBERATORTARGETMORPHPERSISTENT",
}


def _effect_name(effect: Any) -> str:
    ident = getattr(effect, "id", effect)
    name = getattr(ident, "name", None)
    if name:
        return str(name)
    return str(ident)


def combat_effect_row(effect: Any) -> Optional[Dict[str, Any]]:
    """One map effect: bile, scan, storm, liberator zone, and similar."""
    try:
        positions = []
        for point in list(getattr(effect, "positions", None) or []):
            if hasattr(point, "x"):
                positions.append([round(float(point.x), 2), round(float(point.y), 2)])
            elif isinstance(point, (list, tuple)) and len(point) >= 2:
                positions.append([round(float(point[0]), 2), round(float(point[1]), 2)])
        name = _effect_name(effect)
        alliance = getattr(effect, "alliance", None)
        alliance_name = getattr(alliance, "name", None)
        if alliance_name is None and alliance is not None:
            alliance_name = str(alliance)
        owner = getattr(effect, "owner", None)
        try:
            owner_i = int(owner) if owner is not None else None
        except (TypeError, ValueError):
            owner_i = None
        radius = getattr(effect, "radius", None)
        try:
            radius_f = round(float(radius), 2) if radius is not None else None
        except (TypeError, ValueError):
            radius_f = None
        return {
            "name": name,
            "alliance": alliance_name,
            "owner": owner_i,
            "mine": bool(getattr(effect, "is_mine", False)),
            "enemy": bool(getattr(effect, "is_enemy", False)),
            "radius": radius_f,
            "positions": positions,
            "liberator_siege": name in _LIBERATOR_SIEGE_EFFECTS,
        }
    except Exception:
        return None


def combat_liberator_sieges(
    units: Sequence[Any],
    effects: Sequence[Dict[str, Any]],
    *,
    side: str,
) -> List[Dict[str, Any]]:
    """Defender-mode Liberators with the siege zone they are covering."""
    zones = [row for row in effects if row.get("liberator_siege")]
    out: List[Dict[str, Any]] = []
    for unit in units:
        if type_name(unit) != "LIBERATORAG":
            continue
        base = unit_position_row(unit)
        if base is None:
            continue
        ux = float(base["x"])
        uy = float(base["y"])
        nearest = None
        nearest_d = None
        for zone in zones:
            for pos in zone.get("positions") or []:
                dist = math.hypot(ux - float(pos[0]), uy - float(pos[1]))
                if nearest_d is None or dist < nearest_d:
                    nearest_d = dist
                    nearest = zone
        out.append(
            {
                "tag": base.get("tag"),
                "side": side,
                "x": base.get("x"),
                "y": base.get("y"),
                "zone_positions": list((nearest or {}).get("positions") or []),
                "zone_radius": (nearest or {}).get("radius"),
                "zone_name": (nearest or {}).get("name"),
            }
        )
    return out


def combat_power_sources(sources: Sequence[Any]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for source in sources or []:
        pos = getattr(source, "position", source)
        try:
            if hasattr(pos, "x"):
                x, y = round(float(pos.x), 2), round(float(pos.y), 2)
            else:
                x = round(float(getattr(source, "x", pos[0])), 2)
                y = round(float(getattr(source, "y", pos[1])), 2)
            radius = getattr(source, "radius", None)
            rows.append(
                {
                    "x": x,
                    "y": y,
                    "radius": None if radius is None else round(float(radius), 2),
                    "tag": getattr(source, "unit_tag", getattr(source, "tag", None)),
                }
            )
        except Exception:
            continue
    return rows


_TERRAN_INFANTRY = frozenset(
    {"MARINE", "MARAUDER", "GHOST", "REAPER", "SCV"}
)
_TERRAN_VEHICLE = frozenset(
    {
        "HELLBAT",
        "HELLION",
        "HELLIONTANK",
        "SIEGETANK",
        "SIEGETANKSIEGED",
        "THOR",
        "THORAP",
        "CYCLONE",
        "WIDOWMINE",
        "WIDOWMINEBURROWED",
    }
)
_TERRAN_AIR = frozenset(
    {
        "MEDIVAC",
        "BANSHEE",
        "RAVEN",
        "BATTLECRUISER",
        "LIBERATOR",
        "LIBERATORAG",
        "VIKINGFIGHTER",
        "VIKINGASSAULT",
    }
)
_ZERG_MELEE = frozenset({"ZERGLING", "BANELING", "ULTRALISK", "BROODLING"})
_ZERG_MISSILE = frozenset(
    {"ROACH", "HYDRALISK", "LURKER", "LURKERMP", "LURKERMPBURROWED", "QUEEN", "RAVAGER"}
)
_ZERG_AIR = frozenset(
    {"MUTALISK", "CORRUPTOR", "BROODLORD", "VIPER", "OVERLORD", "OVERSEER"}
)
_PROTOSS_AIR = frozenset(
    {
        "PHOENIX",
        "VOIDRAY",
        "CARRIER",
        "TEMPEST",
        "ORACLE",
        "WARPPRISM",
        "WARPPRISMPHASING",
        "MOTHERSHIP",
        "OBSERVER",
    }
)


def _enemy_upgrade_group(unit: Any, kind: str) -> str:
    """Name the upgrade track that this unit's level belongs to."""
    name = type_name(unit)
    flying = bool(getattr(unit, "is_flying", False))
    structure = bool(getattr(unit, "is_structure", False))
    if kind == "shield":
        return "plasma shields"
    if structure:
        return "building armor" if kind == "armor" else "structure weapons"
    if name in _TERRAN_INFANTRY:
        return "infantry weapons" if kind == "attack" else "infantry armor"
    if name in _TERRAN_VEHICLE:
        return "vehicle weapons" if kind == "attack" else "vehicle armor"
    if name in _TERRAN_AIR or (flying and name in _TERRAN_AIR):
        return "ship weapons" if kind == "attack" else "ship armor"
    if name in _ZERG_MELEE and kind == "attack":
        return "melee attacks"
    if name in _ZERG_MISSILE and kind == "attack":
        return "missile attacks"
    if name in _ZERG_AIR or (flying and name in {"MUTALISK", "CORRUPTOR", "BROODLORD", "VIPER"}):
        return "flyer attacks" if kind == "attack" else "flyer carapace"
    if name in _ZERG_MELEE or name in _ZERG_MISSILE or name in {"DRONE", "INFESTOR", "SWARMHOSTMP", "ULTRALISK"}:
        return "ground carapace" if kind == "armor" else "zerg weapons"
    if name in _PROTOSS_AIR or flying:
        return "air weapons" if kind == "attack" else "air armor"
    if kind == "attack":
        return "ground weapons"
    if kind == "armor":
        return "ground armor"
    return kind


def note_enemy_upgrade_detections(
    seen: Dict[str, Dict[str, Any]],
    units: Sequence[Any],
    t: float,
) -> None:
    """Remember the first time each enemy upgrade level is seen on a visible unit."""

    def _remember(key: str, row: Dict[str, Any]) -> None:
        if key not in seen:
            seen[key] = row

    for unit in units:
        if hasattr(unit, "is_visible") and not bool(getattr(unit, "is_visible", False)):
            continue
        name = type_name(unit)
        for kind, attr in (
            ("attack", "attack_upgrade_level"),
            ("armor", "armor_upgrade_level"),
            ("shield", "shield_upgrade_level"),
        ):
            try:
                level = int(getattr(unit, attr, 0) or 0)
            except (TypeError, ValueError):
                continue
            if level <= 0:
                continue
            group = _enemy_upgrade_group(unit, kind)
            key = f"{group}+{level}"
            _remember(
                key,
                {
                    "upgrade": f"{group} +{level}",
                    "kind": kind,
                    "level": level,
                    "unit": name,
                    "t": round(float(t), 2),
                    "t_fmt": format_time(float(t)),
                },
            )
        if name == "MARINE":
            try:
                health_max = float(getattr(unit, "health_max", 0) or 0)
            except (TypeError, ValueError):
                health_max = 0.0
            if health_max >= 55.0:
                _remember(
                    "combat shield",
                    {
                        "upgrade": "combat shield",
                        "kind": "health",
                        "level": 1,
                        "unit": name,
                        "t": round(float(t), 2),
                        "t_fmt": format_time(float(t)),
                    },
                )


_OWN_DEFENSE_TYPES = {
    "SPINECRAWLER",
    "SPORECRAWLER",
    "BUNKER",
    "PHOTONCANNON",
    "SHIELDBATTERY",
}


def combat_frame(
    t: float,
    loop: int,
    *,
    own_units: Sequence[Any],
    own_structures: Sequence[Any],
    enemy_units: Sequence[Any],
    enemy_structures: Sequence[Any],
    effects: Optional[Sequence[Any]] = None,
    power_sources: Optional[Sequence[Any]] = None,
) -> Dict[str, Any]:
    """One dense combat snapshot."""

    def _rows(units: Sequence[Any], side: str, pred=None) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for unit in units:
            if pred is not None and not pred(unit):
                continue
            row = combat_unit_row(unit, side=side)
            if row is not None:
                out.append(row)
        return out

    effect_rows = []
    for effect in list(effects or []):
        row = combat_effect_row(effect)
        if row is not None:
            effect_rows.append(row)
    own_rows_units = list(own_units) + list(own_structures)
    enemy_rows_units = list(enemy_units) + list(enemy_structures)
    return {
        "t": round(float(t), 2),
        "t_fmt": format_time(float(t)),
        "loop": int(loop),
        "own": _rows(
            own_units, "own", lambda u: is_army_unit(u) or is_worker(u)
        ),
        "own_defense": _rows(
            own_structures,
            "own",
            lambda u: type_name(u) in _OWN_DEFENSE_TYPES,
        ),
        "enemy": _rows(enemy_units, "enemy"),
        "enemy_structures": _rows(enemy_structures, "enemy"),
        "effects": effect_rows,
        "liberator_sieges": combat_liberator_sieges(own_rows_units, effect_rows, side="own")
        + combat_liberator_sieges(enemy_rows_units, effect_rows, side="enemy"),
        "power_sources": combat_power_sources(list(power_sources or [])),
    }


def note_combat_disappearances(
    previous: Optional[Dict[str, Any]],
    frame: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Units present on the previous combat frame and missing now."""
    if not previous:
        return []
    now: Set[int] = set()
    for key in ("own", "own_defense", "enemy", "enemy_structures"):
        for row in frame.get(key) or []:
            tag = row.get("tag")
            if tag is None:
                continue
            try:
                now.add(int(tag))
            except (TypeError, ValueError):
                continue
    gone: List[Dict[str, Any]] = []
    for key in ("own", "own_defense", "enemy", "enemy_structures"):
        for row in previous.get(key) or []:
            tag = row.get("tag")
            if tag is None:
                continue
            try:
                tag_i = int(tag)
            except (TypeError, ValueError):
                continue
            if tag_i in now:
                continue
            gone.append(
                {
                    "tag": tag_i,
                    "type": row.get("type"),
                    "side": row.get("side"),
                    "health": row.get("health"),
                    "x": row.get("x"),
                    "y": row.get("y"),
                    "t_fmt": frame.get("t_fmt"),
                }
            )
    return gone


def _map_name_from_replay(replay_name: str) -> Optional[str]:
    """Map stem stored in a matrix replay file name, if present."""
    parts = Path(str(replay_name)).stem.split("__")
    if len(parts) >= 5:
        return parts[4]
    return None


def format_time(t: float) -> str:
    m = int(t // 60)
    s = int(t % 60)
    return f"{m:02d}:{s:02d}"


def engagement_to_dict(e: Engagement) -> Dict[str, Any]:
    d = asdict(e)
    d["start"] = format_time(e.start_t)
    d["end"] = format_time(e.end_t)
    d["duration_s"] = round(e.end_t - e.start_t, 1)
    trade = None
    if e.own_hp_lost > 1e-3:
        trade = round(e.enemy_hp_lost / e.own_hp_lost, 2)
    d["trade_ratio_enemy_per_own_hp"] = trade
    return d


def write_report(
    *,
    replay_path: Path,
    result: Optional[str],
    samples: Sequence[Sample],
    engagements: Sequence[Engagement],
    curve: Sequence[Dict[str, Any]],
    out_json: Path,
    out_md: Path,
    chat_events: Optional[Sequence[ChatEvent]] = None,
    teacher_player_id: int = 1,
    composition_timeline: Optional[Sequence[Dict[str, Any]]] = None,
    upgrade_timeline: Optional[Sequence[Dict[str, Any]]] = None,
    position_timeline: Optional[Sequence[Dict[str, Any]]] = None,
    map_landmarks: Optional[Dict[str, Any]] = None,
    enemy_buildings_seen: Optional[Sequence[Dict[str, Any]]] = None,
    combat_frames: Optional[Sequence[Dict[str, Any]]] = None,
    combat_disappeared: Optional[Sequence[Dict[str, Any]]] = None,
    combat_windows: Optional[Sequence[Tuple[float, float]]] = None,
    enemy_upgrade_detections: Optional[Sequence[Dict[str, Any]]] = None,
    economy_samples: Optional[Sequence[Dict[str, Any]]] = None,
    economy_stuck: Optional[Sequence[Dict[str, Any]]] = None,
    economy_windows: Optional[Sequence[Tuple[float, float]]] = None,
) -> Dict[str, Any]:
    flags = diagnose_game(samples, engagements)
    chat_summary = summarize_chat(
        chat_events or [], teacher_player_id=int(teacher_player_id)
    )
    for f in diagnose_chat(chat_summary, samples, engagements):
        if f not in flags:
            flags.append(f)
    post_switch_flags, post_switch_eco = analyze_post_switch_expand(
        chat_summary, samples
    )
    for f in post_switch_flags:
        if f not in flags:
            flags.append(f)
    idle_s = round(idle_with_army_seconds(samples), 1)
    idle_w_s = round(idle_workers_seconds(samples), 1)
    unprod_s = round(unproductive_workers_seconds(samples), 1)
    surplus = peak_surplus_workers(samples)
    bases = max_bases(samples)
    peak_workers = max((int(s.own_workers) for s in samples), default=0)
    peak_idle_w = max((int(s.idle_workers) for s in samples), default=0)
    peak_unprod = max(
        (int(getattr(s, "unproductive_workers", 0) or 0) for s in samples), default=0
    )
    peak_on_gas = max(
        (int(getattr(s, "workers_on_gas", 0) or 0) for s in samples), default=0
    )
    peak_ext = max((int(getattr(s, "extractors", 0) or 0) for s in samples), default=0)
    peak_mins = max(
        (int(s.minerals) for s in samples),
        default=max((int(r.get("minerals") or 0) for r in curve), default=0),
    )
    peak_gas = max((int(s.vespene) for s in samples), default=0)
    peak_burrowed = max(
        (int(getattr(s, "burrowed_roaches", 0) or 0) for s in samples), default=0
    )
    final_ups = list(samples[-1].upgrades) if samples else []
    gas_skew_s = round(bank_skew_seconds(samples, gas_heavy=True), 1)
    min_skew_s = round(bank_skew_seconds(samples, gas_heavy=False), 1)
    thrash_rate = round(gas_target_switch_rate(samples), 3)
    last_structs = dict((samples[-1].structures if samples else {}) or {})
    report: Dict[str, Any] = {
        "replay": str(replay_path).replace("\\", "/"),
        "replay_name": replay_path.name,
        "result": result,
        "flags": flags,
        "idle_with_army_s": idle_s,
        "idle_workers_s": idle_w_s,
        "unproductive_workers_s": unprod_s,
        "premature_expand_mining_s": round(
            premature_expand_mining_seconds(samples), 1
        ),
        "peak_idle_workers": peak_idle_w,
        "peak_unproductive_workers": peak_unprod,
        "peak_workers_at_building_hatch": max(
            (int(getattr(s, "workers_at_building_hatch", 0) or 0) for s in samples),
            default=0,
        ),
        "peak_workers": peak_workers,
        "peak_surplus_workers": surplus,
        "peak_workers_on_gas": peak_on_gas,
        "peak_extractors": peak_ext,
        "gas_target_switch_rate": thrash_rate,
        "gas_oversaturated_s": round(gas_oversaturated_seconds(samples), 1),
        "gas_undersaturated_s": round(gas_undersaturated_seconds(samples), 1),
        "gas_bleed_with_mineral_bank_s": round(
            gas_bleed_with_mineral_bank_seconds(samples), 1
        ),
        "dual_gas_stall_s": round(dual_gas_stall_seconds(samples), 1),
        "baneling_morph_stall_s": round(baneling_morph_stall_seconds(samples), 1),
        "home_guard_move_soft_lock_s": round(
            home_guard_move_soft_lock_seconds(samples), 1
        ),
        "force_forward_staging_soft_lock_s": round(
            force_forward_staging_soft_lock_seconds(samples), 1
        ),
        "peak_burrowed_roaches": peak_burrowed,
        "final_upgrades": final_ups,
        "max_bases": bases,
        "peak_minerals": peak_mins,
        "peak_vespene": peak_gas,
        "peak_supply_used": max(
            (int(getattr(s, "supply_used", 0) or 0) for s in samples), default=0
        ),
        "peak_supply_cap": max(
            (int(getattr(s, "supply_cap", 0) or 0) for s in samples), default=0
        ),
        "bank_gas_starved_s": gas_skew_s,
        "bank_minerals_starved_s": min_skew_s,
        "floating_bank_s": round(floating_bank_seconds(samples), 1),
        "depleted_no_expand_s": round(depleted_no_expand_seconds(samples), 1),
        "min_local_minerals_nadir": min(
            (
                float(s.min_local_minerals)
                for s in samples
                if getattr(s, "min_local_minerals", None) is not None
            ),
            default=None,
        ),
        "final_structures": last_structs,
        "no_attack_s": round(no_attack_pressure_seconds(samples), 1),
        "no_scout_s": round(no_scout_seconds(samples), 1),
        "engagement_count": len(engagements),
        "engagements": [engagement_to_dict(e) for e in engagements],
        "chat": chat_summary,
        "post_switch_eco": post_switch_eco,
        "curve": list(curve),
        "composition_timeline": list(composition_timeline or []),
        "position_timeline": list(position_timeline or []),
        "map_landmarks": dict(map_landmarks or {}),
        "map_name": (map_landmarks or {}).get("map_file")
        or (map_landmarks or {}).get("map_name")
        or _map_name_from_replay(replay_path.name),
        "enemy_buildings_seen": list(enemy_buildings_seen or []),
        "heavy_loss_windows": heavy_loss_windows(engagements),
        "combat_windows": [
            {"start_t": round(float(a), 2), "end_t": round(float(b), 2)}
            for a, b in (combat_windows or [])
        ],
        "combat_frame_count": len(list(combat_frames or [])),
        "combat_disappeared": list(combat_disappeared or []),
        "enemy_upgrade_detections": list(enemy_upgrade_detections or []),
        "economy_sample_count": len(list(economy_samples or [])),
        "economy_stuck": list(economy_stuck or []),
        "economy_windows": [
            {"start_t": round(float(a), 2), "end_t": round(float(b), 2)}
            for a, b in (economy_windows or [])
        ],
        "upgrade_timeline": list(upgrade_timeline or []),
        "all_upgrades": [
            str(row.get("name"))
            for row in (upgrade_timeline or [])
            if row.get("name")
        ],
        "sample_count": len(samples),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    map_label = (
        (map_landmarks or {}).get("map_file")
        or (map_landmarks or {}).get("map_name")
        or _map_name_from_replay(replay_path.name)
    )
    lines = [
        f"# Combat report: `{replay_path.name}`",
        "",
        f"- result: **{result}**",
        f"- map: `{map_label}`" if map_label else "- map: unknown",
        (
            "- static map crop: "
            f"`python tools/map_crop.py --map {map_label} --center X,Y --radius 16`"
            if map_label
            else "- static map crop: `python tools/map_crop.py --map MAP --center X,Y --radius 16`"
        ),
        f"- engagements: **{len(engagements)}**",
        f"- teacher combat chat lines: **{chat_summary.get('teacher_combat_count', 0)}**",
        f"- idle_with_army: **{idle_s}s**",
        f"- idle_workers: **{idle_w_s}s** (peak idle {peak_idle_w})",
        f"- unproductive_workers: **{unprod_s}s** "
        f"(peak {peak_unprod} — idle + wandering)",
        f"- premature_expand_mining: **{report['premature_expand_mining_s']}s** "
        f"(peak {report['peak_workers_at_building_hatch']} at unfinished Hatch)",
        f"- workers / bases: **{peak_workers}** / **{bases}** "
        f"(surplus vs 16+gas/base: {surplus})",
        f"- gas mining: peak **{peak_on_gas}** on gas / **{peak_ext}** extractors "
        f"(thrash rate {thrash_rate}/s, oversat {report['gas_oversaturated_s']}s, "
        f"undersat {report['gas_undersaturated_s']}s, "
        f"G14 bleed {report['gas_bleed_with_mineral_bank_s']}s, "
        f"dual-gas stall {report['dual_gas_stall_s']}s)",
        f"- bank: peak **{peak_mins}m / {peak_gas}g** "
        f"(gas-starved {gas_skew_s}s, mineral-starved {min_skew_s}s, "
        f"floating both {report['floating_bank_s']}s)",
        f"- supply: peak used **{report['peak_supply_used']}** / "
        f"peak cap **{report['peak_supply_cap']}**",
        f"- depleted_no_expand: **{report['depleted_no_expand_s']}s** "
        f"(local mineral nadir {report['min_local_minerals_nadir']})",
        f"- claws / home-guard: peak burrowed Roaches **{peak_burrowed}**, "
        f"move soft-lock **{report['home_guard_move_soft_lock_s']}s**, "
        f"L32 staging soft-lock "
        f"**{report.get('force_forward_staging_soft_lock_s', 0.0)}s**, "
        f"upgrades@end `{final_ups}`",
        f"- structures@end: `{last_structs}`",
        f"- no_attack / no_scout: **{report['no_attack_s']}s** / "
        f"**{report['no_scout_s']}s**",
        f"- baneling morph stall: **{report['baneling_morph_stall_s']}s** "
        f"(nest + morph bank, zero Banelings)",
        f"- flags: {', '.join(flags) if flags else '(none)'}",
        "",
    ]
    hint_lines = [
        f"- `{f}`: {_FLAG_HINTS[f]}" for f in flags if f in _FLAG_HINTS
    ]
    if hint_lines:
        lines.extend(["### Flag hints", ""] + hint_lines + [""])
    lines.extend(
        [
        "## Teacher chat (combat intent)",
        "",
        ]
    )
    intent_rows = list(chat_summary.get("teacher_intent") or [])
    if not intent_rows:
        lines.append(
            "_No Teacher combat/strategy chat parsed. "
            "Extend `format_combat_status_chat` / `chat_send` so the analyzer "
            "can see intent._"
        )
        lines.append("")
    else:
        lines.extend(
            [
                f"- reason counts: `{chat_summary.get('reason_counts')}`",
                f"- intent transitions: **{len(chat_summary.get('transitions') or [])}**",
                "",
                "| t | kind | command | reason | message |",
                "|---|------|---------|--------|---------|",
            ]
        )
        for row in intent_rows:
            lines.append(
                f"| {row.get('t_fmt')} | {row.get('kind')} | "
                f"{row.get('command') or row.get('to') or '-'} | "
                f"{row.get('reason_key') or row.get('reason') or '-'} | "
                f"`{row.get('message')}` |"
            )
        lines.append("")
        transitions = list(chat_summary.get("transitions") or [])
        if transitions:
            lines.append("### Intent transitions")
            lines.append("")
            for tr in transitions:
                lines.append(
                    f"- {tr.get('t_fmt')}: `{tr.get('from')}` → `{tr.get('to')}`"
                )
            lines.append("")
    if post_switch_eco:
        lines.extend(
            [
                "## Post-switch expand (roach_contain / roach_transition)",
                "",
                f"- switch: **{post_switch_eco.get('switch_t_fmt')}** → "
                f"`{post_switch_eco.get('switch_to')}`",
                f"- natural online: **"
                f"{post_switch_eco.get('expand_t_fmt') or 'never'}** "
                f"({post_switch_eco.get('one_base_s')}s still 1-base)",
                f"- drones at switch → peak on 1-base: **"
                f"{post_switch_eco.get('drones_at_switch')} → "
                f"{post_switch_eco.get('peak_drones_1base')}** "
                f"(+{post_switch_eco.get('drones_gained_1base')}; "
                f"cap {post_switch_eco.get('pre_expand_drone_cap')})",
                f"- gas workers while 1-base: **"
                f"{post_switch_eco.get('gas_before_expand_s')}s**",
                f"- warren before expand: **"
                f"{post_switch_eco.get('warren_before_expand')}**",
                "",
            ]
        )
    lines.extend(
        [
            "## Engagements",
            "",
        ]
    )
    if not engagements:
        lines.append("_No army contact windows detected._")
    for i, e in enumerate(engagements, 1):
        d = engagement_to_dict(e)
        lines.extend(
            [
                f"### #{i} {d['start']}–{d['end']} ({d['duration_s']}s)",
                "",
                f"- own army start/peak/end: **{e.own_n_start}/{e.own_n_peak}/{e.own_n_end}**",
                f"- enemy combat start/peak: **{e.enemy_n_start}/{e.enemy_n_peak}**",
                f"- own comp @start: `{e.own_comp_start}`",
                f"- enemy comp @start: `{e.enemy_comp_start}`",
                f"- HP lost own/enemy: **{e.own_hp_lost} / {e.enemy_hp_lost}**"
                + (
                    f" (trade {d['trade_ratio_enemy_per_own_hp']})"
                    if d["trade_ratio_enemy_per_own_hp"] is not None
                    else ""
                ),
                f"- underdog_frac: {e.underdog_frac} | siege_while_army_frac: {e.siege_while_army_frac}",
                f"- flags: {', '.join(e.flags) if e.flags else '(none)'}",
                "",
            ]
        )
    heavy = heavy_loss_windows(engagements)
    if heavy:
        lines.extend(
            [
                "## Heavy army losses",
                "",
                "These fights lost a large share of the army. Re-run combat mode to record health, weapon cooldown, cloak, burrow, energy, and orders.",
                "",
            ]
        )
        for row in heavy:
            lines.append(
                f"- engagement #{row['engagement']}: {row['start']}–{row['end']} "
                f"(army {row['own_n_start']} → {row['own_n_end']}, "
                f"own HP lost {row['own_hp_lost']})"
            )
        report_json = out_json.name
        lines.extend(
            [
                "",
                "Suggested combat pass:",
                "",
                f"`python tools/analyze_teacher_replay.py {replay_path} --combat --from-report {out_json}`",
                "",
                f"Or one fight: `--combat --from-report {report_json} --combat-engagement {heavy[0]['engagement']}`",
                "",
            ]
        )
    if combat_frames:
        lines.extend(
            [
                "## Combat recording",
                "",
                f"Frames: **{len(list(combat_frames))}**. Full unit state is in `{out_json.stem}.combat.json`.",
                "",
                "| t | own | enemy | disappeared | effects |",
                "|---|-----|-------|-------------|--------|",
            ]
        )
        disappeared_by_t: Dict[str, int] = {}
        for row in combat_disappeared or []:
            key = str(row.get("t_fmt") or "")
            disappeared_by_t[key] = disappeared_by_t.get(key, 0) + 1
        # Keep the markdown small: one row per second.
        seen_sec: Set[str] = set()
        for frame in combat_frames:
            key = str(frame.get("t_fmt") or "")
            if key in seen_sec:
                continue
            seen_sec.add(key)
            effect_names = sorted(
                {
                    str(row.get("name") or "")
                    for row in list(frame.get("effects") or [])
                    if row.get("name")
                }
            )
            lines.append(
                f"| {key} | {len(frame.get('own') or [])} | "
                f"{len(frame.get('enemy') or [])} | "
                f"{disappeared_by_t.get(key, 0)} | "
                f"{', '.join(effect_names) if effect_names else '-'} |"
            )
        lines.append("")
        if combat_disappeared:
            lines.extend(
                [
                    "Disappeared units (died or left vision):",
                    "",
                    "| t | side | type | health | x | y |",
                    "|---|------|------|--------|---|---|",
                ]
            )
            for row in list(combat_disappeared)[:200]:
                lines.append(
                    f"| {row.get('t_fmt')} | {row.get('side')} | {row.get('type')} | "
                    f"{row.get('health')} | {row.get('x')} | {row.get('y')} |"
                )
            lines.append("")
        detections = list(enemy_upgrade_detections or [])
        lines.extend(
            [
                "Enemy upgrades, first time each level was seen:",
                "",
            ]
        )
        if not detections:
            lines.append("_No enemy upgrade detected._")
            lines.append("")
        else:
            lines.extend(
                [
                    "| t | upgrade | seen on |",
                    "|---|---------|---------|",
                ]
            )
            for row in detections:
                lines.append(
                    f"| {row.get('t_fmt')} | {row.get('upgrade')} | {row.get('unit')} |"
                )
            lines.append("")
    if economy_samples is not None:
        lines.extend(economy_markdown_lines(economy_samples, economy_stuck or []))
    timeline = list(composition_timeline or [])
    lines.extend(
        [
            "## Composition (every 30 in-game seconds)",
            "",
            "Own units, including workers, structures, larva, Overlords, and Overseers.",
            "",
        ]
    )
    if not timeline:
        lines.append("_No composition snapshots._")
        lines.append("")
    else:
        lines.extend(
            [
                "| t | units | upgrades | researching |",
                "|---|-------|----------|-------------|",
            ]
        )
        for row in timeline:
            lines.append(
                f"| {row.get('t_fmt', '-')} | `{row.get('units') or {}}` | "
                f"`{row.get('upgrades') or []}` | `{row.get('researching') or []}` |"
            )
        lines.append("")

    if map_landmarks:
        landmarks = map_landmarks
        lines.extend(
            [
                "## Map landmarks",
                "",
                "Recorded once: starts, main ramps, and every expansion location.",
                "",
                f"- own start: `{landmarks.get('own_start')}`",
                f"- enemy starts: `{landmarks.get('enemy_starts')}`",
                f"- enemy main: `{landmarks.get('enemy_main')}`",
                f"- own main ramp: `{landmarks.get('own_main_ramp')}`",
                f"- enemy main ramp: `{landmarks.get('enemy_main_ramp')}`",
                f"- expansions: `{landmarks.get('expansions')}`",
                f"- ramps: `{landmarks.get('ramps')}`",
                "",
                "The full static map stays in `data/static_maps`. "
                "Fetch a crop when terrain, ramps, cliffs, or resources matter.",
                "",
            ]
        )
    if enemy_buildings_seen:
        lines.extend(
            [
                "## Enemy buildings seen",
                "",
                "Last known position of each enemy building that entered vision.",
                "",
                "| type | x | y | first seen | last seen |",
                "|------|---|---|------------|-----------|",
            ]
        )
        for row in enemy_buildings_seen:
            lines.append(
                f"| {row.get('type')} | {row.get('x')} | {row.get('y')} | "
                f"{row.get('first_seen')} | {row.get('last_seen')} |"
            )
        lines.append("")

    if position_timeline:
        lines.extend(
            [
                "## Unit positions (detailed)",
                "",
                "Own army, visible enemy units, and visible enemy buildings, about once per in-game second. Full coordinates are in the JSON report.",
                "",
                "| t | army | centroid | nearest main | enemy units | enemy buildings | enemy main |",
                "|---|------|----------|--------------|-------------|-----------------|------------|",
            ]
        )
        for row in position_timeline:
            army = list(row.get("own_army") or [])
            if not army:
                continue
            xs = [float(u["x"]) for u in army if "x" in u]
            ys = [float(u["y"]) for u in army if "y" in u]
            if not xs:
                continue
            cx = round(sum(xs) / len(xs), 1)
            cy = round(sum(ys) / len(ys), 1)
            main = row.get("enemy_main")
            nearest = None
            if isinstance(main, (list, tuple)) and len(main) >= 2:
                nearest = round(
                    min(
                        math.hypot(float(u["x"]) - float(main[0]), float(u["y"]) - float(main[1]))
                        for u in army
                    ),
                    1,
                )
            types = Counter(str(u.get("type") or "?") for u in army)
            enemy_n = len(list(row.get("enemy_units") or []))
            building_n = len(list(row.get("enemy_structures") or []))
            lines.append(
                f"| {row.get('t_fmt', '-')} | `{dict(types)}` | {cx},{cy} | "
                f"{nearest if nearest is not None else '-'} | {enemy_n} | "
                f"{building_n} | `{main}` |"
            )
        lines.append("")

    upgrades_seen = list(upgrade_timeline or [])
    lines.extend(
        [
            "## Upgrades",
            "",
            "Every completed upgrade, with the time it was first seen.",
            "",
        ]
    )
    if not upgrades_seen:
        lines.append("_No completed upgrades recorded._")
        lines.append("")
    else:
        lines.extend(
            [
                "| t | upgrade |",
                "|---|---------|",
            ]
        )
        for row in upgrades_seen:
            lines.append(f"| {row.get('t_fmt', '-')} | `{row.get('name')}` |")
        lines.append("")

    lines.extend(
        [
            "## Army curve (≈5s)",
            "",
            "| t | own_army | enemy_combat | workers | idle_w | bases | minerals | supply_used | supply_cap |",
            "|---|----------|--------------|---------|--------|-------|----------|-------------|------------|",
        ]
    )
    for row in curve:
        lines.append(
            f"| {row['t_fmt']} | {row['own_army']} | {row['enemy_combat']} | "
            f"{row['own_workers']} | {row.get('idle_workers', '-')} | "
            f"{row.get('own_bases', '-')} | {row.get('minerals', '-') } | "
            f"{row.get('supply_used', '-')} | {row.get('supply_cap', '-')} |"
        )
    lines.append("")
    out_md.write_text("\n".join(lines), encoding="utf-8")
    return report


def write_index(reports: Sequence[Dict[str, Any]], path: Path) -> None:
    # Merge with any existing JSON reports in the same directory so single-file
    # re-runs do not wipe the index.
    by_name: Dict[str, Dict[str, Any]] = {}
    if path.parent.is_dir():
        for jp in sorted(path.parent.glob("*.json")):
            try:
                data = json.loads(jp.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            name = str(data.get("replay_name") or jp.stem)
            by_name[name] = data
    for r in reports:
        name = str(r.get("replay_name") or "")
        if name:
            by_name[name] = r
    merged = [by_name[k] for k in sorted(by_name.keys())]

    lines = [
        "# Teacher combat analysis index",
        "",
        "| Replay | Result | Fights | Chat | First fight | Peak own/enemy | Workers/bases | Idle_w | Peak mins | Flags |",
        "|--------|--------|--------|------|-------------|----------------|---------------|--------|-----------|-------|",
    ]
    for r in merged:
        engs = r.get("engagements") or []
        first = engs[0]["start"] if engs else "-"
        if engs:
            peak_o = max(e["own_n_peak"] for e in engs)
            peak_e = max(e["enemy_n_peak"] for e in engs)
            peak = f"{peak_o}/{peak_e}"
        else:
            peak = "-"
        flags = ", ".join(r.get("flags") or []) or "-"
        pm = r.get("peak_minerals", "-")
        wb = f"{r.get('peak_workers', '-')}/{r.get('max_bases', '-')}"
        iw = r.get("peak_idle_workers", "-")
        chat = (r.get("chat") or {}) if isinstance(r.get("chat"), dict) else {}
        chat_n = chat.get("teacher_combat_count", "-")
        lines.append(
            f"| `{r.get('replay_name')}` | {r.get('result')} | {r.get('engagement_count')} "
            f"| {chat_n} | {first} | {peak} | {wb} | {iw} | {pm} | {flags} |"
        )
    lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


async def _observe_replay(
    replay_path: Path,
    ai: Any,
    *,
    player_id: int,
    observed_id: int,
) -> Any:
    """
    Like ``sc2.main.run_replay``, but passes ``player_id`` into ``_play_replay``.

    Stock ``run_replay`` hardcodes ``player_id=0`` (true observer / Race.NoRace),
    which breaks unit alliance buckets we need for combat stats.
    """
    from sc2.main import _play_replay, _setup_replay, get_replay_version
    from sc2.sc2process import KillSwitch, SC2Process

    base_build, data_version = get_replay_version(str(replay_path))
    # Avoid leftover SC2 handles from a previous replay in this process.
    KillSwitch._to_kill.clear()
    async with SC2Process(
        fullscreen=False, base_build=base_build, data_hash=data_version
    ) as server:
        proc = getattr(getattr(server, "_process", None), "_process", None)
        ai._sc2_pid = int(proc.pid) if proc is not None and getattr(proc, "pid", None) else None
        client = await _setup_replay(server, str(replay_path), False, observed_id)
        return await _play_replay(client, ai, realtime=False, player_id=player_id)


def analyze_replay_with_sc2(
    replay_path: Path,
    out_dir: Path,
    *,
    observed_id: int = 1,
    sc2path: Optional[str] = None,
    detailed: bool = False,
    combat: bool = False,
    combat_windows: Optional[Sequence[Tuple[float, float]]] = None,
    economy: bool = False,
    economy_windows: Optional[Sequence[Tuple[float, float]]] = None,
) -> Dict[str, Any]:
    """Launch SC2 observer and build a combat report for one replay."""
    from sc2.data import Result
    from sc2.observer_ai import ObserverAI

    if sc2path:
        os.environ["SC2PATH"] = str(sc2path)

    replay_path = replay_path.resolve()
    stem = replay_path.stem
    out_json = out_dir / f"{stem}.json"
    out_md = out_dir / f"{stem}.md"
    # Teacher is always player 1 in our matrix saves.
    player_id = int(observed_id) if int(observed_id) > 0 else 1

    samples: List[Sample] = []
    curve: List[Dict[str, Any]] = []
    composition_timeline: List[Dict[str, Any]] = []
    position_timeline: List[Dict[str, Any]] = []
    combat_frames: List[Dict[str, Any]] = []
    combat_disappeared: List[Dict[str, Any]] = []
    last_combat_frame: List[Optional[Dict[str, Any]]] = [None]
    last_contact_t: List[Optional[float]] = [None]
    active_windows = list(combat_windows or [])
    map_landmarks_box: List[Optional[Dict[str, Any]]] = [None]
    enemy_buildings_seen: Dict[int, Dict[str, Any]] = {}
    last_composition_t: List[Optional[float]] = [None]
    upgrade_timeline: List[Dict[str, Any]] = []
    seen_upgrades: Set[str] = set()
    enemy_upgrade_seen: Dict[str, Dict[str, Any]] = {}
    economy_samples: List[Dict[str, Any]] = []
    economy_state = new_economy_state()
    economy_stuck: List[Dict[str, Any]] = []
    active_economy_windows = list(economy_windows or [])
    chat_events: List[ChatEvent] = []
    end_result: List[Optional[str]] = [None]
    enemy_main: List[Optional[Tuple[float, float]]] = [None]
    prev_gas_targets: Dict[int, int] = {}
    seen_chat: Set[Tuple[int, int, str]] = set()

    class CombatObserver(ObserverAI):
        # ObserverAI is incomplete vs BotAIInternal.issue_events — stub extras.
        async def on_unit_type_changed(self, unit: Any, previous_type: Any) -> None:
            return

        async def on_unit_took_damage(self, unit: Any, amount_damage_taken: float) -> None:
            return

        async def on_enemy_unit_entered_vision(self, unit: Any) -> None:
            return

        async def on_enemy_unit_left_vision(self, unit_tag: int) -> None:
            return

        def _ensure_replay_speed_8x(self) -> None:
            if getattr(self, "_replay_speed_8x", False):
                return
            attempts = int(getattr(self, "_replay_speed_attempts", 0)) + 1
            self._replay_speed_attempts = attempts
            if apply_replay_playback_speed(getattr(self, "_sc2_pid", None)):
                self._replay_speed_8x = True
                print(f"  replay playback Faster x{REPLAY_PLAYBACK_SPEED}", flush=True)
            elif attempts >= 12:
                self._replay_speed_8x = True

        async def on_start(self) -> None:
            # Faster than frame-by-frame; samples still hit every ~16 loops.
            try:
                if combat:
                    step = COMBAT_SAMPLE_EVERY_LOOPS
                elif economy:
                    step = ECONOMY_SAMPLE_EVERY_LOOPS
                else:
                    step = SAMPLE_EVERY_LOOPS
                self.client.game_step = step
            except Exception:
                pass
            self._ensure_replay_speed_8x()
            # Prefer enemy start furthest from us if available.
            own = getattr(self, "start_location", None)
            locs = list(getattr(self, "enemy_start_locations", None) or [])
            if locs:
                if own is not None:
                    far = max(locs, key=lambda p: float(p.distance_to(own)))
                else:
                    far = locs[0]
                enemy_main[0] = (float(far.x), float(far.y))

        async def on_step(self, iteration: int) -> None:
            if iteration < 12:
                self._ensure_replay_speed_8x()
            loop = int(self.state.game_loop)
            # Always harvest chat (SC2 delivers messages since last observation).
            for ev in collect_state_chat(
                self.state,
                t=float(getattr(self, "time", 0.0) or 0.0),
                loop=loop,
                teacher_player_id=player_id,
            ):
                key = (int(ev.loop), int(ev.player_id), ev.message)
                if key in seen_chat:
                    continue
                seen_chat.add(key)
                chat_events.append(ev)

            if combat:
                now_t = float(getattr(self, "time", 0.0) or 0.0)
                note_enemy_upgrade_detections(
                    enemy_upgrade_seen,
                    list(getattr(self, "enemy_units", []) or [])
                    + list(getattr(self, "enemy_structures", []) or []),
                    now_t,
                )
                record_combat = False
                if active_windows:
                    record_combat = time_in_combat_windows(now_t, active_windows)
                else:
                    own_army_now = [u for u in self.units if is_army_unit(u)]
                    enemy_now = [
                        u
                        for u in list(self.enemy_units) + list(self.enemy_structures)
                        if is_combatant(u)
                    ]
                    own_c_now = centroid_xy(own_army_now)
                    local_enemy_now = units_near(
                        enemy_now, own_c_now, CONTACT_RADIUS
                    )
                    in_contact = contact_active(
                        len(own_army_now),
                        len(local_enemy_now),
                        min_own=MIN_OWN_ARMY,
                    )
                    if in_contact:
                        last_contact_t[0] = now_t
                        record_combat = True
                    elif (
                        last_contact_t[0] is not None
                        and now_t - float(last_contact_t[0]) <= COMBAT_CONTACT_TAIL_S
                    ):
                        record_combat = True
                if record_combat:
                    frame = combat_frame(
                        now_t,
                        loop,
                        own_units=list(getattr(self, "units", []) or []),
                        own_structures=list(getattr(self, "structures", []) or []),
                        enemy_units=list(getattr(self, "enemy_units", []) or []),
                        enemy_structures=list(
                            getattr(self, "enemy_structures", []) or []
                        ),
                        effects=list(
                            getattr(getattr(self, "state", None), "effects", None) or []
                        ),
                        power_sources=list(
                            getattr(
                                getattr(
                                    getattr(self, "state", None),
                                    "psionic_matrix",
                                    None,
                                ),
                                "sources",
                                None,
                            )
                            or []
                        ),
                    )
                    combat_disappeared.extend(
                        note_combat_disappearances(last_combat_frame[0], frame)
                    )
                    last_combat_frame[0] = frame
                    combat_frames.append(frame)

            if economy and loop % ECONOMY_SAMPLE_EVERY_LOOPS == 0:
                now_t = float(getattr(self, "time", 0.0) or 0.0)
                if time_in_economy_windows(now_t, active_economy_windows or None):
                    halls = [
                        u
                        for u in list(getattr(self, "structures", []) or [])
                        if is_own_townhall(u)
                    ]
                    if not halls:
                        halls = [
                            u
                            for u in list(getattr(self, "units", []) or [])
                            if is_own_townhall(u)
                        ]
                    extractors_now = [
                        u
                        for u in list(getattr(self, "structures", []) or [])
                        if type_name(u) in {"EXTRACTOR", "REFINERY", "ASSIMILATOR"}
                        and bool(getattr(u, "is_ready", True))
                    ]
                    score = getattr(getattr(self, "state", None), "score", None)
                    supply_used, supply_cap = read_supply(self)
                    economy_samples.append(
                        economy_snapshot(
                            now_t,
                            loop,
                            workers=[
                                u
                                for u in list(getattr(self, "units", []) or [])
                                if is_worker(u)
                            ],
                            townhalls=halls,
                            minerals=list(getattr(self, "mineral_field", None) or []),
                            extractors=extractors_now,
                            geysers=list(getattr(self, "vespene_geyser", None) or []),
                            minerals_bank=int(getattr(self, "minerals", 0) or 0),
                            vespene_bank=int(getattr(self, "vespene", 0) or 0),
                            supply_used=int(supply_used),
                            supply_cap=int(supply_cap),
                            mineral_income=getattr(score, "collection_rate_minerals", None),
                            gas_income=getattr(score, "collection_rate_vespene", None),
                            state=economy_state,
                        )
                    )

            if loop % SAMPLE_EVERY_LOOPS != 0 and iteration != 0:
                return

            own_army = [u for u in self.units if is_army_unit(u)]
            enemy_all = list(self.enemy_units) + list(self.enemy_structures)
            enemy_combat = [u for u in enemy_all if is_combatant(u)]
            enemy_structs = [u for u in self.enemy_structures if is_structure(u)]
            workers = [u for u in self.units if is_worker(u)]
            bases = [u for u in self.units if is_own_townhall(u)]
            if not bases:
                bases = [
                    u
                    for u in list(getattr(self, "structures", []) or [])
                    if is_own_townhall(u)
                ]
            # Also catch incomplete hatches that live only under structures.
            struct_halls = [
                u
                for u in list(getattr(self, "structures", []) or [])
                if is_own_townhall(u)
            ]
            hall_by_tag: Dict[int, Any] = {}
            for u in list(bases) + struct_halls:
                tag = getattr(u, "tag", None)
                if tag is None:
                    continue
                try:
                    hall_by_tag[int(tag)] = u
                except (TypeError, ValueError):
                    continue
            all_halls = list(hall_by_tag.values()) or list(bases)
            ready_halls = [u for u in all_halls if townhall_is_ready(u)]
            building_halls = [u for u in all_halls if not townhall_is_ready(u)]
            workers_at_build = count_workers_at_building_hatch(
                workers, building_halls
            )
            min_local_mins = min_local_mineral_contents(
                list(getattr(self, "mineral_field", None) or []),
                ready_halls or all_halls,
            )
            idle_w = sum(1 for w in workers if worker_is_idle(w))
            unprod_w = sum(1 for w in workers if worker_is_unproductive(w))
            minerals = int(getattr(self, "minerals", 0) or 0)
            vespene = int(getattr(self, "vespene", 0) or 0)
            supply_used, supply_cap = read_supply(self)
            upgrades = collect_upgrade_names(getattr(self, "state", None))
            burrowed_roaches = sum(
                1
                for u in own_army
                if type_name(u) == "ROACHBURROWED"
                or (
                    type_name(u) == "ROACH"
                    and bool(getattr(u, "is_burrowed", False))
                )
            )
            surface_roaches = [
                u
                for u in own_army
                if type_name(u) == "ROACH"
                and not bool(getattr(u, "is_burrowed", False))
            ]
            home_raid_n = count_home_raid_enemies(enemy_combat, bases)
            home_move_only = (
                count_home_raid_roaches_move_only(surface_roaches, enemy_combat)
                if home_raid_n > 0
                else 0
            )
            dive_bodies = [u for u in own_army if is_force_forward_diver(u)]
            approach_move_under_fire = count_approach_dive_move_only_under_fire(
                dive_bodies,
                enemy_combat,
                enemy_main[0] if enemy_main else None,
            )

            struct_counts: Dict[str, int] = {}
            extractors: List[Any] = []
            for u in list(getattr(self, "structures", []) or []):
                name = type_name(u)
                if name in _TECH_STRUCTURES or name.endswith("WARREN") or name.endswith(
                    "NEST"
                ):
                    struct_counts[name] = int(struct_counts.get(name, 0)) + 1
                if name == "EXTRACTOR" and bool(getattr(u, "is_ready", True)):
                    extractors.append(u)
            gas_tags: Set[int] = {
                int(e.tag) for e in extractors if getattr(e, "tag", None) is not None
            }
            # Include nearby geyser tags (SC2 order_target often points there).
            for g in list(getattr(self, "vespene_geyser", None) or []):
                gtag = getattr(g, "tag", None)
                if gtag is None:
                    continue
                try:
                    if any(float(g.distance_to(e)) <= 3.0 for e in extractors):
                        gas_tags.add(int(gtag))
                except (TypeError, ValueError):
                    continue
            gas_targets_now: Dict[int, int] = {}
            on_gas_n = 0
            on_mins_n = 0
            for w in workers:
                wtag = getattr(w, "tag", None)
                gtarget = worker_gas_target_tag(w, gas_tags, extractors)
                if gtarget is not None:
                    on_gas_n += 1
                    if wtag is not None:
                        gas_targets_now[int(wtag)] = int(gtarget)
                elif bool(getattr(w, "is_gathering", False)) or bool(
                    getattr(w, "is_carrying_minerals", False)
                ):
                    on_mins_n += 1
            switches = 0
            for wtag, tgt in gas_targets_now.items():
                prev = prev_gas_targets.get(wtag)
                if prev is not None and int(prev) != int(tgt):
                    switches += 1
            prev_gas_targets.clear()
            prev_gas_targets.update(gas_targets_now)

            ols = [
                u
                for u in self.units
                if type_name(u) in ("OVERLORD", "OVERSEER", "OVERSEERSIEGEMODE")
            ]
            ol_dists = []
            for ol in ols:
                pos = getattr(ol, "position", None)
                if pos is None or enemy_main[0] is None:
                    continue
                d_ol = dist((float(pos.x), float(pos.y)), enemy_main[0])
                if d_ol is not None:
                    ol_dists.append(float(d_ol))
            ol_min = min(ol_dists) if ol_dists else None

            own_c = centroid_xy(own_army)
            enemy_c = centroid_xy(enemy_combat)
            local_enemy = units_near(enemy_combat, own_c, CONTACT_RADIUS)
            # Local own near enemy blob (or own centroid if no enemy centroid).
            ref = enemy_c if enemy_c is not None else own_c
            local_own = units_near(own_army, ref, CONTACT_RADIUS)
            near_st = count_near_structures(
                own_army, enemy_structs, STRUCTURE_PROXIMITY
            )
            contact = contact_active(
                len(own_army), len(local_enemy), min_own=MIN_OWN_ARMY
            )
            d_main = dist(own_c, enemy_main[0])

            sample = Sample(
                t=float(self.time),
                loop=loop,
                own_army_n=len(own_army),
                enemy_combat_n=len(enemy_combat),
                own_workers=len(workers),
                own_bases=len(all_halls),
                idle_workers=idle_w,
                own_comp=composition(own_army),
                enemy_comp=composition(enemy_combat),
                own_hp=total_hp(own_army),
                enemy_hp=total_hp(enemy_combat),
                contact=contact,
                local_own=len(local_own),
                local_enemy=len(local_enemy),
                near_structure_own=near_st,
                own_cx=own_c[0] if own_c else None,
                own_cy=own_c[1] if own_c else None,
                enemy_cx=enemy_c[0] if enemy_c else None,
                enemy_cy=enemy_c[1] if enemy_c else None,
                dist_to_enemy_main=round(d_main, 1) if d_main is not None else None,
                minerals=minerals,
                vespene=vespene,
                supply_used=supply_used,
                supply_cap=supply_cap,
                structures=struct_counts,
                overlord_n=len(ols),
                overlord_min_dist_enemy=round(ol_min, 1) if ol_min is not None else None,
                extractors=len(extractors),
                workers_on_gas=on_gas_n,
                workers_on_minerals=on_mins_n,
                unproductive_workers=unprod_w,
                gas_target_switches=switches,
                upgrades=upgrades,
                burrowed_roaches=burrowed_roaches,
                home_raid_enemies=home_raid_n,
                home_raid_roaches_move_only=home_move_only,
                approach_dive_move_only_under_fire=approach_move_under_fire,
                ready_bases=len(ready_halls),
                building_bases=len(building_halls),
                workers_at_building_hatch=workers_at_build,
                min_local_minerals=(
                    round(float(min_local_mins), 1)
                    if min_local_mins is not None
                    else None
                ),
            )
            samples.append(sample)
            if detailed:
                own_pos = getattr(self, "start_location", None)
                own_xy = None
                if own_pos is not None:
                    try:
                        own_xy = (round(float(own_pos.x), 1), round(float(own_pos.y), 1))
                    except (TypeError, ValueError, AttributeError):
                        own_xy = None
                landmarks = collect_map_landmarks(self, enemy_main[0])
                if map_landmarks_box[0] is None or (
                    not (map_landmarks_box[0] or {}).get("expansions")
                    and landmarks.get("expansions")
                ):
                    map_landmarks_box[0] = landmarks
                snap = position_snapshot(
                    float(self.time),
                    own_units=list(getattr(self, "units", []) or []),
                    enemy_units=list(getattr(self, "enemy_units", []) or []),
                    enemy_structures=list(
                        getattr(self, "enemy_structures", []) or []
                    ),
                    enemy_main=enemy_main[0],
                    own_start=own_xy,
                )
                note_enemy_buildings_seen(
                    enemy_buildings_seen,
                    list(snap.get("enemy_structures") or []),
                    str(snap.get("t_fmt") or ""),
                )
                position_timeline.append(snap)
            note_new_upgrades(
                upgrade_timeline, seen_upgrades, upgrades, float(self.time)
            )

            if composition_snapshot_due(float(self.time), last_composition_t[0]):
                census = own_units_for_composition(
                    list(getattr(self, "units", []) or []),
                    list(getattr(self, "structures", []) or []),
                )
                composition_timeline.append(
                    composition_timeline_row(
                        float(self.time),
                        census,
                        upgrades=upgrades,
                        researching=collect_upgrades_in_progress(
                            list(getattr(self, "structures", []) or [])
                        ),
                    )
                )
                last_composition_t[0] = float(self.time)

            if loop % CURVE_EVERY_LOOPS == 0 or iteration == 0:
                curve.append(
                    {
                        "t": round(sample.t, 1),
                        "t_fmt": format_time(sample.t),
                        "own_army": sample.own_army_n,
                        "enemy_combat": sample.enemy_combat_n,
                        "own_workers": sample.own_workers,
                        "own_bases": sample.own_bases,
                        "ready_bases": sample.ready_bases,
                        "building_bases": sample.building_bases,
                        "workers_at_building_hatch": workers_at_build,
                        "min_local_minerals": sample.min_local_minerals,
                        "idle_workers": sample.idle_workers,
                        "unproductive_workers": unprod_w,
                        "workers_on_gas": on_gas_n,
                        "workers_on_minerals": on_mins_n,
                        "extractors": len(extractors),
                        "minerals": minerals,
                        "vespene": vespene,
                        **supply_curve_fields(sample),
                        "structures": dict(struct_counts),
                        "upgrades": list(upgrades),
                        "burrowed_roaches": burrowed_roaches,
                        "home_raid_enemies": home_raid_n,
                        "home_raid_roaches_move_only": home_move_only,
                        "contact": sample.contact,
                        "dist_enemy_main": sample.dist_to_enemy_main,
                        "ol_dist_enemy": sample.overlord_min_dist_enemy,
                    }
                )

        async def on_end(self, game_result: Result) -> None:
            end_result[0] = getattr(game_result, "name", str(game_result))

    print(f"Analyzing {replay_path.name} (player_id={player_id}) …", flush=True)
    asyncio.run(
        _observe_replay(
            replay_path,
            CombatObserver(),
            player_id=player_id,
            observed_id=player_id,
        )
    )

    if economy:
        last_t = float(economy_samples[-1]["t"]) if economy_samples else 0.0
        economy_stuck = finalize_economy_stuck(economy_state, last_t)
    engagements = build_engagements(samples)
    report = write_report(
        replay_path=replay_path,
        result=end_result[0],
        samples=samples,
        engagements=engagements,
        curve=curve,
        out_json=out_json,
        out_md=out_md,
        chat_events=chat_events,
        teacher_player_id=player_id,
        composition_timeline=composition_timeline,
        upgrade_timeline=upgrade_timeline,
        position_timeline=position_timeline,
        map_landmarks=map_landmarks_box[0],
        enemy_buildings_seen=list(enemy_buildings_seen.values()),
        combat_frames=combat_frames,
        combat_disappeared=combat_disappeared,
        combat_windows=active_windows,
        enemy_upgrade_detections=sorted(
            enemy_upgrade_seen.values(),
            key=lambda row: (float(row.get("t") or 0.0), str(row.get("upgrade") or "")),
        ),
        economy_samples=economy_samples if economy else None,
        economy_stuck=economy_stuck if economy else None,
        economy_windows=active_economy_windows,
    )
    if economy:
        economy_path = out_dir / f"{stem}.economy.json"
        economy_path.write_text(
            json.dumps(
                {
                    "replay_name": replay_path.name,
                    "windows": [
                        {"start_t": round(float(a), 2), "end_t": round(float(b), 2)}
                        for a, b in active_economy_windows
                    ],
                    "samples": economy_samples,
                    "stuck": economy_stuck,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    if combat:
        combat_path = out_dir / f"{stem}.combat.json"
        combat_path.write_text(
            json.dumps(
                {
                    "replay_name": replay_path.name,
                    "map_name": report.get("map_name"),
                    "static_map_crop": (
                        "python tools/map_crop.py --map "
                        f"{report.get('map_name')} --center X,Y --radius 16"
                    ),
                    "windows": [
                        {"start_t": round(float(a), 2), "end_t": round(float(b), 2)}
                        for a, b in active_windows
                    ],
                    "frames": combat_frames,
                    "disappeared": combat_disappeared,
                    "enemy_upgrade_detections": report.get("enemy_upgrade_detections") or [],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    return report


def collect_replays(path: Path) -> List[Path]:
    path = path.resolve()
    if path.is_file():
        return [path]
    if path.is_dir():
        return sorted(path.glob("*.SC2Replay"))
    raise FileNotFoundError(f"Not found: {path}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Combat-focused Teacher replay analysis")
    p.add_argument(
        "path",
        nargs="?",
        default=str(DEFAULT_REPLAY_DIR),
        help="Replay file or directory (default: replays/teacher_matrix)",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Report output directory",
    )
    p.add_argument("--sc2path", default=os.environ.get("SC2PATH"))
    p.add_argument(
        "--observed-id",
        type=int,
        default=1,
        help="Player id to observe (Teacher is player 1 in matrix replays)",
    )
    p.add_argument(
        "--detailed",
        action="store_true",
        help="Also record unit positions and orders about once per in-game second",
    )
    p.add_argument(
        "--combat",
        action="store_true",
        help="Record dense combat state for selected fight windows",
    )
    p.add_argument(
        "--combat-start",
        default=None,
        help="Combat window start, seconds or mm:ss",
    )
    p.add_argument(
        "--combat-end",
        default=None,
        help="Combat window end, seconds or mm:ss",
    )
    p.add_argument(
        "--combat-window",
        action="append",
        default=[],
        help="Combat window START-END, seconds or mm:ss. Repeat for several fights",
    )
    p.add_argument(
        "--combat-engagement",
        action="append",
        type=int,
        default=[],
        help="1-based engagement number from --from-report. Repeat to select several",
    )
    p.add_argument(
        "--from-report",
        type=Path,
        default=None,
        help="Previous normal JSON report. Combat mode then records heavy-loss fights",
    )
    p.add_argument(
        "--economy",
        action="store_true",
        help="Record dense economy state: saturation, gas, cargo, and income",
    )
    p.add_argument(
        "--economy-start",
        default=None,
        help="Economy window start, seconds or mm:ss",
    )
    p.add_argument(
        "--economy-end",
        default=None,
        help="Economy window end, seconds or mm:ss",
    )
    p.add_argument(
        "--economy-window",
        action="append",
        default=[],
        help="Economy window START-END, seconds or mm:ss. Repeat for several spans",
    )
    args = p.parse_args(argv)

    combat = bool(args.combat or args.combat_start or args.combat_window)
    combat_windows: List[Tuple[float, float]] = []
    try:
        if args.combat_start is not None or args.combat_end is not None:
            if args.combat_start is None or args.combat_end is None:
                raise ValueError("--combat-start and --combat-end must be used together")
            start = parse_replay_time(args.combat_start)
            end = parse_replay_time(args.combat_end)
            if end < start:
                raise ValueError("combat window ends before it starts")
            combat_windows.append((start, end))
        for raw in args.combat_window or []:
            combat_windows.append(parse_combat_window(raw))
        if args.from_report is not None and not combat_windows:
            report_data = json.loads(Path(args.from_report).read_text(encoding="utf-8"))
            combat_windows = combat_windows_from_report(
                report_data,
                engagement_indices=args.combat_engagement or None,
                heavy_only=not bool(args.combat_engagement),
            )
            combat = bool(combat_windows)
            if not combat_windows:
                print(
                    "No heavy army loss windows in the previous report.",
                    file=sys.stderr,
                )
        elif args.combat_engagement and args.from_report is None:
            raise ValueError("--combat-engagement requires --from-report")
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        print(str(exc), file=sys.stderr)
        return 1

    economy = bool(args.economy or args.economy_start or args.economy_window)
    economy_windows: List[Tuple[float, float]] = []
    try:
        if args.economy_start is not None or args.economy_end is not None:
            if args.economy_start is None or args.economy_end is None:
                raise ValueError("--economy-start and --economy-end must be used together")
            start = parse_replay_time(args.economy_start)
            end = parse_replay_time(args.economy_end)
            if end < start:
                raise ValueError("economy window ends before it starts")
            economy_windows.append((start, end))
        for raw in args.economy_window or []:
            economy_windows.append(parse_economy_window(raw))
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    try:
        replays = collect_replays(Path(args.path))
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    if not replays:
        print(f"No .SC2Replay files under {args.path}", file=sys.stderr)
        return 1

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    reports: List[Dict[str, Any]] = []
    for rp in replays:
        try:
            reports.append(
                analyze_replay_with_sc2(
                    rp,
                    out_dir,
                    observed_id=int(args.observed_id),
                    sc2path=args.sc2path,
                    detailed=bool(args.detailed),
                    combat=combat,
                    combat_windows=combat_windows or None,
                    economy=economy,
                    economy_windows=economy_windows or None,
                )
            )
            print(f"  → {out_dir / (rp.stem + '.md')}", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"FAILED {rp.name}: {exc}", file=sys.stderr)
            reports.append(
                {
                    "replay_name": rp.name,
                    "result": "Error",
                    "engagement_count": 0,
                    "engagements": [],
                    "flags": ["error"],
                    "error": str(exc),
                }
            )

    write_index(reports, out_dir / "index.md")
    print(f"Wrote {out_dir / 'index.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
