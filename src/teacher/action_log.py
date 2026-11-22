"""Stub action log for later imitation learning."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class ActionLogEntry:
    game_loop: int
    strategy: str
    goal_id: Optional[str]
    kind: Optional[str]
    unit: Optional[str]
    reason: str
    command_type: Optional[str] = None


@dataclass
class ActionLog:
    """In-memory ring of teacher decisions (no training yet)."""

    max_entries: int = 10_000
    entries: List[ActionLogEntry] = field(default_factory=list)

    def record(self, entry: ActionLogEntry) -> None:
        self.entries.append(entry)
        if len(self.entries) > self.max_entries:
            self.entries = self.entries[-self.max_entries :]

    def as_dicts(self) -> List[Dict[str, Any]]:
        return [asdict(e) for e in self.entries]

    def clear(self) -> None:
        self.entries.clear()
