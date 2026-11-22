"""Load strategy YAML and switch with hysteresis."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import yaml

from src.teacher.goals import Goal, parse_goals
from src.teacher.scout import ScoutBlackboard

STRATEGIES_DIR = Path(__file__).resolve().parent / "strategies"


@dataclass
class StrategyDef:
    name: str
    goals: List[Goal]
    # scout flag name -> strategy name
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
        Uses active strategy's switch_when map (e.g. enemy_walled -> roach_transition).
        """
        active = self.active
        cooldown = int(active.switch_cooldown_loops or self.cooldown_loops)
        if game_loop - self.last_switch_loop < cooldown:
            return None

        for flag, target in active.switch_when.items():
            if target not in self.strategies:
                continue
            if flag == "enemy_walled" and scout.effective_enemy_walled:
                self.active_name = target
                self.last_switch_loop = game_loop
                return target
            if flag == "enemy_expanded" and scout.enemy_expanded:
                self.active_name = target
                self.last_switch_loop = game_loop
                return target
        return None

    def force_switch(self, name: str, game_loop: int) -> None:
        if name not in self.strategies:
            raise KeyError(f"Unknown strategy: {name}")
        self.active_name = name
        self.last_switch_loop = game_loop


def load_strategy_yaml(path: Path) -> StrategyDef:
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    name = str(raw.get("name") or path.stem)
    goals = parse_goals(list(raw.get("goals") or []))
    switch = dict(raw.get("switch") or {})
    switch_when = {}
    if "when" in switch and isinstance(switch["when"], dict):
        # when: { enemy_walled: true } + to: roach_transition
        target = switch.get("to")
        if target:
            for flag, enabled in switch["when"].items():
                if enabled:
                    switch_when[str(flag)] = str(target)
    elif "to" in switch:
        # switch: { enemy_walled: roach_transition }
        for k, v in switch.items():
            if k in ("to", "cooldown_loops"):
                continue
            switch_when[str(k)] = str(v)
    # Also allow flat: switch_when: { enemy_walled: roach_transition }
    for k, v in dict(raw.get("switch_when") or {}).items():
        switch_when[str(k)] = str(v)

    cooldown = int(switch.get("cooldown_loops") or raw.get("switch_cooldown_loops") or 500)
    return StrategyDef(
        name=name,
        goals=goals,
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
