"""Map Gap objects to hierarchical Command protocol objects."""

from __future__ import annotations

from typing import List, Optional, Sequence

from sc2.ids.unit_typeid import UnitTypeId
from sc2.ids.upgrade_id import UpgradeId
from sc2.position import Point2

from src.agent.commands import Command, CommandType
from src.teacher.goals import Gap, Goal
from src.teacher.world_state import WorldState


def _unit_type(name: Optional[str]) -> Optional[UnitTypeId]:
    if not name:
        return None
    return UnitTypeId[name.upper()]


def _upgrade_type(name: Optional[str]) -> Optional[UpgradeId]:
    if not name:
        return None
    return UpgradeId[name.upper()]


def _point(xy: Optional[tuple]) -> Optional[Point2]:
    if xy is None:
        return None
    return Point2((float(xy[0]), float(xy[1])))


def command_from_macro_gap(gap: Gap, world: WorldState) -> Optional[Command]:
    if gap.kind == "SUPPLY":
        return Command(
            command_type=CommandType.TRAIN,
            unit_type_id=UnitTypeId.OVERLORD,
            count=max(1, int(gap.deficit or 1)),
        )
    if gap.kind == "BUILD":
        return Command(
            command_type=CommandType.BUILD,
            unit_type_id=_unit_type(gap.unit),
            target_pos=_point(world.own_start),
        )
    if gap.kind == "EXPAND":
        return Command(
            command_type=CommandType.EXPAND,
            unit_type_id=UnitTypeId.HATCHERY,
            target_pos=_point(world.own_start),
        )
    if gap.kind in ("TRAIN", "MORPH"):
        return Command(
            command_type=CommandType.TRAIN,
            unit_type_id=_unit_type(gap.unit),
            count=max(1, int(gap.deficit)),
        )
    if gap.kind == "INJECT":
        return Command(
            command_type=CommandType.INJECT,
            target_pos=_point(world.own_start),
        )
    if gap.kind == "RESEARCH":
        return Command(
            command_type=CommandType.RESEARCH,
            upgrade_id=_upgrade_type(gap.upgrade),
        )
    return None


def commands_from_standing_gaps(
    gaps: Sequence[Gap],
    world: WorldState,
    goals_by_id: Optional[dict] = None,
) -> List[Command]:
    goals_by_id = goals_by_id or {}
    # Last gap of each kind wins.
    by_kind = {}
    for gap in gaps:
        by_kind[gap.kind] = gap

    out: List[Command] = []
    if "MINE" in by_kind:
        out.append(
            Command(
                command_type=CommandType.MINE,
                target_pos=_point(world.own_start),
                worker_count=None,
            )
        )
    # Several mine_gas goals can be open at once (1 / 2 / 4 extractors). Prefer
    # the highest worker_count — last-by-priority used to keep dual (6) over
    # quad (12) and leave half the extractors empty.
    mine_gas_gaps = [g for g in gaps if g.kind == "MINE_GAS"]
    if mine_gas_gaps:
        def _gas_workers(gap: Gap) -> int:
            goal: Optional[Goal] = goals_by_id.get(gap.goal_id)
            if goal is not None and goal.worker_count is not None:
                return int(goal.worker_count)
            return 0

        best = max(mine_gas_gaps, key=_gas_workers)
        out.append(
            Command(
                command_type=CommandType.MINE_GAS,
                target_pos=_point(world.own_start),
                worker_count=_gas_workers(best),
            )
        )
    # Prefer ATTACK over DEFEND when both fire (e.g. contain → 60-Roach push).
    if "ATTACK" in by_kind:
        out.append(
            Command(
                command_type=CommandType.ATTACK,
                target_pos=_point(world.enemy_start) or _point(world.own_start),
            )
        )
    elif "DEFEND" in by_kind:
        # Contain / hold: enemy natural when known, else own start.
        defend_pos = _point(world.enemy_natural) or _point(world.own_start)
        out.append(
            Command(
                command_type=CommandType.DEFEND,
                target_pos=defend_pos,
            )
        )
    if "INJECT" in by_kind:
        out.append(
            Command(
                command_type=CommandType.INJECT,
                target_pos=_point(world.own_start),
            )
        )
    return out
