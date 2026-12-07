"""Pick the next macro gap and standing directives from a gap list."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

from src.teacher.goals import Gap

# Standing kinds are always re-applied; macro kinds are one action per tick.
# INJECT is standing so Queen energy never permanently blocks Hatch / tech.
STANDING_KINDS = frozenset({"ATTACK", "DEFEND", "MINE", "MINE_GAS", "INJECT"})
MACRO_KINDS = frozenset(
    {"BUILD", "TRAIN", "MORPH", "SUPPLY", "RESEARCH", "EXPAND"}
)


@dataclass
class PrioritySelection:
    macro: Optional[Gap]
    standing: List[Gap]


def select_gaps(gaps: Sequence[Gap]) -> PrioritySelection:
    """
    Lowest priority number wins for the single macro action.
    All standing gaps are returned (last writer for same kind wins later).
    """
    macro: Optional[Gap] = None
    standing: List[Gap] = []
    for gap in sorted(gaps, key=lambda g: (g.priority, g.goal_id)):
        if gap.kind in STANDING_KINDS:
            standing.append(gap)
        elif gap.kind in MACRO_KINDS:
            if macro is None:
                macro = gap
    return PrioritySelection(macro=macro, standing=standing)
