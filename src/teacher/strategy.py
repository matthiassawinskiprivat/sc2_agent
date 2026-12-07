"""Load strategy YAML and switch with hysteresis."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import yaml

from src.teacher.goals import Goal, parse_goals
from src.teacher.scout import ScoutBlackboard

STRATEGIES_DIR = Path(__file__).resolve().parent / "strategies"


@dataclass(frozen=True)
class SwitchRule:
    """One scout-condition → target strategy edge."""

    to: str
    # Scout flag name → required truthy value (True) or race string match.
    when: Mapping[str, Any] = field(default_factory=dict)


@dataclass
class StrategyDef:
    name: str
    goals: List[Goal]
    # Ordered rules evaluated first-match; legacy switch_when folded in.
    switch_rules: List[SwitchRule] = field(default_factory=list)
    # scout flag name -> strategy name (legacy flat map; still honored).
    switch_when: Dict[str, str] = field(default_factory=dict)
    switch_cooldown_loops: int = 500
    raw: Mapping[str, Any] = field(default_factory=dict)


@dataclass
class StrategySwitcher:
    strategies: Dict[str, StrategyDef]
    active_name: str
    last_switch_loop: int = -10_000
    cooldown_loops: int = 500

    @property
    def active(self) -> StrategyDef:
        return self.strategies[self.active_name]

    def maybe_switch(self, scout: ScoutBlackboard, game_loop: int) -> Optional[str]:
        """
        Return new strategy name if switched, else None.

        Evaluates active strategy's ``switch_rules`` (first match), then the
        legacy ``switch_when`` flat map (e.g. enemy_walled → …).
        """
        active = self.active
        cooldown = int(active.switch_cooldown_loops or self.cooldown_loops)
        if game_loop - self.last_switch_loop < cooldown:
            return None

        for rule in active.switch_rules:
            if rule.to not in self.strategies:
                continue
            if _rule_matches(rule.when, scout):
                self.active_name = rule.to
                self.last_switch_loop = game_loop
                return rule.to

        for flag, target in active.switch_when.items():
            if target not in self.strategies:
                continue
            if _flag_true(flag, scout):
                self.active_name = target
                self.last_switch_loop = game_loop
                return target
        return None

    def force_switch(self, name: str, game_loop: int) -> None:
        if name not in self.strategies:
            raise KeyError(f"Unknown strategy: {name}")
        self.active_name = name
        self.last_switch_loop = game_loop


def _flag_true(flag: str, scout: ScoutBlackboard) -> bool:
    if flag == "enemy_walled":
        return bool(scout.effective_enemy_walled)
    if flag == "enemy_expanded":
        return bool(scout.enemy_expanded)
    if flag == "army_crushed":
        return bool(getattr(scout, "army_crushed", False))
    if flag == "enemy_hard_defense":
        return bool(getattr(scout, "enemy_hard_defense", False))
    if flag == "enemy_roach_warren":
        return bool(getattr(scout, "enemy_roach_warren", False))
    if flag == "timing_wave_sent":
        return bool(getattr(scout, "timing_wave_sent", False))
    if flag == "enemy_natural_empty":
        return bool(getattr(scout, "enemy_natural_empty", False))
    return False


def _rule_matches(when: Mapping[str, Any], scout: ScoutBlackboard) -> bool:
    """
    All entries in ``when`` must hold.

    Supported keys:
      - enemy_walled / army_crushed / enemy_expanded / enemy_hard_defense /
        enemy_roach_warren / timing_wave_sent / enemy_natural_empty:
        truthy → flag must be set
      - enemy_race: string → must equal scout.enemy_race (case-insensitive)
    """
    if not when:
        return False
    for key, expected in when.items():
        key_s = str(key)
        if key_s == "enemy_race":
            race = (scout.enemy_race or "").lower()
            if race != str(expected).lower():
                return False
            continue
        want = bool(expected)
        have = _flag_true(key_s, scout)
        if want and not have:
            return False
        if not want and have:
            return False
    return True


def _parse_switch_block(raw: Mapping[str, Any]) -> Tuple[List[SwitchRule], Dict[str, str], int]:
    """Parse ``switch:`` / ``switch_when:`` into rules + legacy map + cooldown."""
    switch = dict(raw.get("switch") or {})
    rules: List[SwitchRule] = []
    switch_when: Dict[str, str] = {}

    raw_rules = switch.get("rules")
    if isinstance(raw_rules, list):
        for item in raw_rules:
            if not isinstance(item, Mapping):
                continue
            target = item.get("to")
            when = item.get("when") or {}
            if target and isinstance(when, Mapping):
                rules.append(SwitchRule(to=str(target), when=dict(when)))

    if "when" in switch and isinstance(switch["when"], dict):
        # when: { enemy_walled: true } + to: roach_transition
        target = switch.get("to")
        if target:
            when = dict(switch["when"])
            if when:
                rules.append(SwitchRule(to=str(target), when=when))
                for flag, enabled in when.items():
                    if enabled:
                        switch_when[str(flag)] = str(target)
    elif "to" in switch and "rules" not in switch:
        # switch: { enemy_walled: roach_transition }
        for k, v in switch.items():
            if k in ("to", "cooldown_loops", "rules", "when"):
                continue
            switch_when[str(k)] = str(v)

    for k, v in dict(raw.get("switch_when") or {}).items():
        switch_when[str(k)] = str(v)

    cooldown = int(
        switch.get("cooldown_loops")
        or raw.get("switch_cooldown_loops")
        or 500
    )
    return rules, switch_when, cooldown


def load_strategy_yaml(path: Path) -> StrategyDef:
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    name = str(raw.get("name") or path.stem)
    goals = parse_goals(list(raw.get("goals") or []))
    rules, switch_when, cooldown = _parse_switch_block(raw)
    return StrategyDef(
        name=name,
        goals=goals,
        switch_rules=rules,
        switch_when=switch_when,
        switch_cooldown_loops=cooldown,
        raw=raw,
    )


def load_strategies(
    directory: Optional[Path] = None,
    names: Optional[List[str]] = None,
) -> Dict[str, StrategyDef]:
    root = directory or STRATEGIES_DIR
    out: Dict[str, StrategyDef] = {}
    paths = sorted(root.glob("*.yaml"))
    for path in paths:
        strat = load_strategy_yaml(path)
        if names is not None and strat.name not in names and path.stem not in names:
            continue
        out[strat.name] = strat
    return out


def make_switcher(
    initial: str = "ling_rush",
    directory: Optional[Path] = None,
) -> StrategySwitcher:
    strategies = load_strategies(directory)
    if initial not in strategies:
        raise KeyError(
            f"Initial strategy {initial!r} not found. Have: {sorted(strategies)}"
        )
    return StrategySwitcher(
        strategies=strategies,
        active_name=initial,
        cooldown_loops=strategies[initial].switch_cooldown_loops,
    )
