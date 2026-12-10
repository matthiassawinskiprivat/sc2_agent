"""Geometry for ling run-by: tip at natural; rest near main off the leave path."""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

from sc2.position import Point2


def _as_point2(xy: Optional[object]) -> Optional[Point2]:
    if isinstance(xy, Point2):
        return xy
    if xy is None:
        return None
    if isinstance(xy, (tuple, list)) and len(xy) >= 2:
        return Point2((float(xy[0]), float(xy[1])))
    return None


def dist_point_to_segment(p: Point2, a: Point2, b: Point2) -> float:
    """Distance from ``p`` to the line segment ``a``–``b``."""
    ax, ay = float(a.x), float(a.y)
    bx, by = float(b.x), float(b.y)
    px, py = float(p.x), float(p.y)
    abx, aby = bx - ax, by - ay
    ab2 = abx * abx + aby * aby
    if ab2 < 1e-9:
        return float(((px - ax) ** 2 + (py - ay) ** 2) ** 0.5)
    t = ((px - ax) * abx + (py - ay) * aby) / ab2
    t = max(0.0, min(1.0, t))
    qx, qy = ax + t * abx, ay + t * aby
    return float(((px - qx) ** 2 + (py - qy) ** 2) ** 0.5)


def segment_param(p: Point2, a: Point2, b: Point2) -> float:
    """
    Unclamped parameter ``t`` along ``a``→``b`` (0 at ``a``, 1 at ``b``).

    ``t < 0`` means past ``a`` away from ``b`` (e.g. leaving army already
    behind the rest park toward our home).
    """
    ax, ay = float(a.x), float(a.y)
    bx, by = float(b.x), float(b.y)
    px, py = float(p.x), float(p.y)
    abx, aby = bx - ax, by - ay
    ab2 = abx * abx + aby * aby
    if ab2 < 1e-9:
        return 0.0
    return ((px - ax) * abx + (py - ay) * aby) / ab2


def _unit_perp(a: Point2, b: Point2) -> Tuple[float, float]:
    dx, dy = float(b.x) - float(a.x), float(b.y) - float(a.y)
    length = (dx * dx + dy * dy) ** 0.5
    if length < 1e-6:
        return (1.0, 0.0)
    # Perpendicular (rotate 90°).
    return (-dy / length, dx / length)


def offset_off_attack_path(
    base: Point2,
    own: Point2,
    enemy: Point2,
    *,
    preferred_side: Optional[Point2] = None,
    offset: float = 18.0,
    min_clearance: float = 12.0,
) -> Point2:
    """
    Push ``base`` off the own→enemy corridor if it sits on the attack path.

    Picks the perpendicular side closer to ``preferred_side`` when given.
    """
    if dist_point_to_segment(base, own, enemy) >= float(min_clearance):
        return base
    nx, ny = _unit_perp(own, enemy)
    left = Point2((float(base.x) + nx * offset, float(base.y) + ny * offset))
    right = Point2((float(base.x) - nx * offset, float(base.y) - ny * offset))
    if preferred_side is None:
        # Prefer the side that ends farther from the corridor midpoint.
        mid = Point2(
            ((float(own.x) + float(enemy.x)) * 0.5, (float(own.y) + float(enemy.y)) * 0.5)
        )
        return left if float(left.distance_to(mid)) >= float(right.distance_to(mid)) else right
    return (
        left
        if float(left.distance_to(preferred_side)) <= float(right.distance_to(preferred_side))
        else right
    )


# ---------------------------------------------------------------------------
# Rest park: as close as possible to enemy main, off the leave path (owner).
# ---------------------------------------------------------------------------
_NATURAL_STAGING_MARGIN = 10.0
# Outside high-ground free-shot, but still *near* the ramp (not mid-map).
_REST_MIN_MAIN_CLEARANCE = 28.0
# Reject mid-map "safe" parks — rest must stay near their main for the run-by.
_REST_MAX_MAIN_DISTANCE = 55.0
# Army-blob width on the route toward *us* (natural→own / own↔enemy).
_REST_MIN_PATH_CLEARANCE = 20.0
# Beside the ramp line (natural→main) — thinner than the leave-to-us path.
_REST_RAMP_CLEARANCE = 12.0
_REST_PATH_OFFSET = 22.0


def rest_clears_leave_paths(
    stage: Point2,
    own: Point2,
    enemy: Point2,
    *,
    natural: Optional[Point2] = None,
    path_clearance: float = _REST_MIN_PATH_CLEARANCE,
    ramp_clearance: float = _REST_RAMP_CLEARANCE,
) -> bool:
    """
    True when ``stage`` is off the routes the enemy army walks.

    Critical: natural→own (leave toward us). Own↔enemy alone is not enough.
    Also stay beside (not on) natural→main ramp line.
    """
    if dist_point_to_segment(stage, own, enemy) < float(path_clearance):
        return False
    if isinstance(natural, Point2):
        if dist_point_to_segment(stage, natural, own) < float(path_clearance):
            return False
        if dist_point_to_segment(stage, natural, enemy) < float(ramp_clearance):
            return False
    return True


def _perp_pair(
    base: Point2,
    a: Point2,
    b: Point2,
    *,
    offset: float,
) -> Tuple[Point2, Point2]:
    nx, ny = _unit_perp(a, b)
    left = Point2(
        (float(base.x) + nx * float(offset), float(base.y) + ny * float(offset))
    )
    right = Point2(
        (float(base.x) - nx * float(offset), float(base.y) - ny * float(offset))
    )
    return left, right


def _rest_point_ok(
    stage: Point2,
    own: Point2,
    enemy: Point2,
    *,
    natural: Optional[Point2],
    path_clearance: float,
    natural_margin: float,
    min_main_clearance: float,
    max_main_distance: float,
) -> bool:
    if float(stage.distance_to(enemy)) < float(min_main_clearance):
        return False
    if float(stage.distance_to(enemy)) > float(max_main_distance):
        return False
    if isinstance(natural, Point2) and float(stage.distance_to(natural)) < float(
        natural_margin
    ):
        return False
    return rest_clears_leave_paths(
        stage, own, enemy, natural=natural, path_clearance=path_clearance
    )


def runby_rest_staging_point(
    own: Point2,
    enemy: Point2,
    *,
    natural: Optional[Point2] = None,
    third: Optional[Point2] = None,
    offset: float = _REST_PATH_OFFSET,
    min_clearance: float = _REST_MIN_PATH_CLEARANCE,
    natural_margin: float = _NATURAL_STAGING_MARGIN,
    min_main_clearance: float = _REST_MIN_MAIN_CLEARANCE,
    max_main_distance: float = _REST_MAX_MAIN_DISTANCE,
) -> Point2:
    """
    Pack park for a run-by: **as close as possible to the enemy main**, off
    the leave path, off the natural, outside high-ground free-shot.

    Prefer the enemy third when it already qualifies. Otherwise build flank
    candidates beside the natural (never homeward mid-map) and pick the one
    nearest the main that still clears the leave paths.
    """
    path_clearance = max(float(min_clearance), float(_REST_MIN_PATH_CLEARANCE))
    push = max(float(offset), path_clearance)
    preferred = third if isinstance(third, Point2) else None

    if isinstance(third, Point2) and _rest_point_ok(
        third,
        own,
        enemy,
        natural=natural,
        path_clearance=path_clearance,
        natural_margin=natural_margin,
        min_main_clearance=min_main_clearance,
        max_main_distance=max_main_distance,
    ):
        # Must still be on the enemy half of the map.
        if float(third.distance_to(enemy)) < float(third.distance_to(own)) - 1e-6:
            return third

    # Anchors near the main / natural — never 30% homeward (mid-map leave path).
    anchors: list[Point2] = []
    if isinstance(natural, Point2):
        anchors.append(natural)
        # Points just outside HG fire along enemy→natural (beside the ramp).
        nat_dist = float(enemy.distance_to(natural))
        if nat_dist > 1e-3:
            for clearance in (
                float(min_main_clearance),
                float(min_main_clearance) + 8.0,
                float(min_main_clearance) + 16.0,
            ):
                t = min(1.0, clearance / nat_dist)
                anchors.append(
                    Point2(
                        (
                            float(enemy.x) + (float(natural.x) - float(enemy.x)) * t,
                            float(enemy.y) + (float(natural.y) - float(enemy.y)) * t,
                        )
                    )
                )
    else:
        anchors.append(
            Point2(
                (
                    float(own.x) + (float(enemy.x) - float(own.x)) * 0.72,
                    float(own.y) + (float(enemy.y) - float(own.y)) * 0.72,
                )
            )
        )

    candidates: list[Point2] = []
    for anchor in anchors:
        for off in (push, push + 8.0, push + 14.0, push + 22.0):
            if isinstance(natural, Point2):
                candidates.extend(_perp_pair(anchor, natural, own, offset=off))
                candidates.extend(_perp_pair(anchor, own, enemy, offset=off))
            else:
                candidates.extend(_perp_pair(anchor, own, enemy, offset=off))
    if preferred is not None:
        candidates.sort(key=lambda p: float(p.distance_to(preferred)))

    def _collect_valid(max_main: float) -> list[Point2]:
        return [
            c
            for c in candidates
            if _rest_point_ok(
                c,
                own,
                enemy,
                natural=natural,
                path_clearance=path_clearance,
                natural_margin=natural_margin,
                min_main_clearance=min_main_clearance,
                max_main_distance=max_main,
            )
        ]

    valid = _collect_valid(max_main_distance)
    if not valid:
        # Slightly farther still beats mid-map / on-path (owner: near main).
        valid = _collect_valid(float(max_main_distance) + 15.0)
    if valid:
        # Closest to the enemy main among legal parks (owner: near the ramp).
        return min(valid, key=lambda p: float(p.distance_to(enemy)))

    # Fallback: push off leave paths then soft-pull off the main only as far
    # as needed (keep as close as possible).
    stage = candidates[0] if candidates else anchors[0]
    for _ in range(8):
        if float(stage.distance_to(enemy)) < float(min_main_clearance):
            stage = pull_tip_off_enemy_main(
                stage,
                enemy,
                toward=own,
                min_clearance=min_main_clearance,
            )
        if not rest_clears_leave_paths(
            stage, own, enemy, natural=natural, path_clearance=path_clearance
        ):
            if isinstance(natural, Point2):
                stage = offset_off_attack_path(
                    stage,
                    natural,
                    own,
                    preferred_side=preferred,
                    offset=push,
                    min_clearance=path_clearance,
                )
            stage = offset_off_attack_path(
                stage,
                own,
                enemy,
                preferred_side=preferred,
                offset=push,
                min_clearance=path_clearance,
            )
            continue
        if float(stage.distance_to(enemy)) >= float(min_main_clearance):
            break
    return stage


# ---------------------------------------------------------------------------
# Tip: 2 scouts at the enemy natural (stay alive, watch move-out).
# ---------------------------------------------------------------------------
_TIP_PATH_CLEARANCE = 4.0
_TIP_FLANK_OFFSET = 4.0
_TIP_MIN_MAIN_CLEARANCE = 22.0  # natural can be closer to main than rest park
_TIP_MAX_PATH_DIST = 8.0
_MAIN_GARRISON_RADIUS = 22.0
_HARD_ANTI_LING_TYPE_NAMES = frozenset(
    {
        "ZEALOT",
        "ADEPT",
        "STALKER",
        "ROACH",
        "RAVAGER",
        "MARAUDER",
        "SIEGETANK",
        "SIEGETANKSIEGED",
        "MARINE",
        "HELLION",
        "HELLIONTANK",
        "CYCLONE",
    }
)


def unit_is_hard_anti_ling(unit: object) -> bool:
    """True for unit types that wipe a ling rest-dive on the mineral line."""
    tid = getattr(unit, "type_id", None)
    name = str(getattr(tid, "name", tid) or "").upper()
    return name in _HARD_ANTI_LING_TYPE_NAMES


def project_point_on_segment(p: Point2, a: Point2, b: Point2) -> Point2:
    """Closest point on segment ``a``–``b`` to ``p``."""
    ax, ay = float(a.x), float(a.y)
    bx, by = float(b.x), float(b.y)
    px, py = float(p.x), float(p.y)
    abx, aby = bx - ax, by - ay
    ab2 = abx * abx + aby * aby
    if ab2 < 1e-9:
        return Point2((ax, ay))
    t = ((px - ax) * abx + (py - ay) * aby) / ab2
    t = max(0.0, min(1.0, t))
    return Point2((ax + t * abx, ay + t * aby))


def runby_tip_leave_path_anchor(
    own: Point2,
    enemy: Point2,
    *,
    natural: Optional[Point2] = None,
    min_main_clearance: float = _TIP_MIN_MAIN_CLEARANCE,
) -> Point2:
    """
    Tip anchor: the enemy **natural** when known (owner: 2 lings there).

    Fallback: own↔enemy corridor near the natural, pulled off the main ramp.
    """
    if isinstance(natural, Point2):
        return pull_tip_off_enemy_main(
            natural,
            enemy,
            toward=own,
            min_clearance=min_main_clearance,
        )
    anchor = Point2(
        (
            float(own.x) + (float(enemy.x) - float(own.x)) * 0.55,
            float(own.y) + (float(enemy.y) - float(own.y)) * 0.55,
        )
    )
    return pull_tip_off_enemy_main(
        anchor,
        enemy,
        toward=own,
        min_clearance=min_main_clearance,
    )


def runby_tip_watch_flanks(
    own: Point2,
    enemy: Point2,
    *,
    natural: Optional[Point2] = None,
    rest_stage: Optional[Point2] = None,
    offset: float = _TIP_FLANK_OFFSET,
    min_main_clearance: float = _TIP_MIN_MAIN_CLEARANCE,
) -> Tuple[Point2, Point2]:
    """
    Two scout posts at the enemy natural (small opposite flanks).

    Stay at the expo to see move-out and deny a drone hatch; never yank toward
    the deep rest park. Keep-out from combat is applied in combat micro.
    """
    anchor = runby_tip_leave_path_anchor(
        own, enemy, natural=natural, min_main_clearance=min_main_clearance
    )
    # Flank relative to the leave direction so both sides watch the exit.
    a = natural if isinstance(natural, Point2) else own
    b = own if isinstance(natural, Point2) else enemy
    nx, ny = _unit_perp(a, b)
    left = Point2(
        (float(anchor.x) + nx * float(offset), float(anchor.y) + ny * float(offset))
    )
    right = Point2(
        (float(anchor.x) - nx * float(offset), float(anchor.y) - ny * float(offset))
    )
    left = pull_tip_off_enemy_main(
        left, enemy, toward=own, min_clearance=min_main_clearance
    )
    right = pull_tip_off_enemy_main(
        right, enemy, toward=own, min_clearance=min_main_clearance
    )
    if isinstance(rest_stage, Point2):
        if float(left.distance_to(rest_stage)) <= float(right.distance_to(rest_stage)):
            return left, right
        return right, left
    return left, right


def runby_tip_watch_point(
    own: Point2,
    enemy: Point2,
    *,
    natural: Optional[Point2] = None,
    rest_stage: Optional[Point2] = None,
    offset: float = _TIP_FLANK_OFFSET,
    min_clearance: float = _TIP_PATH_CLEARANCE,
    natural_margin: float = _NATURAL_STAGING_MARGIN,
) -> Point2:
    """Primary tip post at the enemy natural (see ``runby_tip_watch_flanks``)."""
    del min_clearance, natural_margin
    primary, _secondary = runby_tip_watch_flanks(
        own,
        enemy,
        natural=natural,
        rest_stage=rest_stage,
        offset=offset,
    )
    return primary


def pull_tip_off_enemy_main(
    watch: Point2,
    enemy_main: Point2,
    *,
    toward: Optional[Point2],
    min_clearance: float = _TIP_MIN_MAIN_CLEARANCE,
    steps: int = 10,
) -> Point2:
    """
    Walk ``watch`` toward ``toward`` until clear of the enemy main ramp.

    For tip idle watch, ``toward`` must be **own / homeward** — never the deep
    rest park (that pulled scouts off the natural).
    """
    if not isinstance(watch, Point2) or not isinstance(enemy_main, Point2):
        return watch
    if float(watch.distance_to(enemy_main)) >= float(min_clearance):
        return watch
    if not isinstance(toward, Point2):
        return watch
    cur = watch
    for i in range(1, int(steps) + 1):
        t = float(i) / float(steps)
        cur = Point2(
            (
                float(watch.x) + (float(toward.x) - float(watch.x)) * t,
                float(watch.y) + (float(toward.y) - float(watch.y)) * t,
            )
        )
        if float(cur.distance_to(enemy_main)) >= float(min_clearance):
            return cur
    return toward


# Holding / screening at the natural is not a leave; past this toward us is.
_NATURAL_HOLD_RADIUS = 12.0
# Must be clearly on our side of the natural (not a 1-cell jitter).
_LEFT_NATURAL_MARGIN = 6.0


def enemy_runby_move_out_confirmed(
    combatants: Sequence[object],
    enemy_main: Point2,
    own_start: Point2,
    *,
    natural: Optional[Point2] = None,
    main_radius: float = _MAIN_GARRISON_RADIUS,
    natural_radius: float = _NATURAL_HOLD_RADIUS,
    past_natural_margin: float = _LEFT_NATURAL_MARGIN,
) -> bool:
    """
    True when visible combatants have **left the enemy natural toward us**.

    Owner: trigger the rest dive as soon as the army leaves the natural, not
    only once it is already closer to our main than theirs (that was too late —
    dive fired with the enemy already in our base).

    - Still in the main → not a leave.
    - Holding / screening at the natural → not a leave.
    - Past the natural toward our base → leave confirmed.
    - No natural scouted: fall back to closer-to-us-than-to-them.
    """
    if not isinstance(enemy_main, Point2) or not isinstance(own_start, Point2):
        return False
    nat = natural if isinstance(natural, Point2) else None
    nat_to_own = (
        float(nat.distance_to(own_start)) if nat is not None else None
    )
    for e in combatants:
        ep = getattr(e, "position", None)
        if not isinstance(ep, Point2):
            continue
        if float(ep.distance_to(enemy_main)) <= float(main_radius):
            continue
        if nat is not None and nat_to_own is not None:
            if float(ep.distance_to(nat)) <= float(natural_radius):
                continue
            # On our side of the natural (left the expo toward us).
            if float(ep.distance_to(own_start)) + float(past_natural_margin) < nat_to_own:
                return True
            continue
        # No natural: mid-map / our half.
        if float(ep.distance_to(own_start)) < float(ep.distance_to(enemy_main)):
            return True
    return False


def runby_worker_dive_clear(
    rest_cen: Point2,
    enemy_main: Point2,
    combatants: Sequence[object],
    *,
    corridor_clearance: float = 16.0,
    main_garrison_radius: float = _MAIN_GARRISON_RADIUS,
) -> bool:
    """
    True when rest may dive enemy workers: no combatant sits **between** rest
    and the main on the dive corridor, and no hard anti-ling holds the main
    mineral line.

    Soft / typeless units inside ``main_garrison_radius`` are ignored so a
    fogged or unknown body does not park the run-by forever. Zealot / Adept /
    Stalker / Marine / … on the line **block** the dive (L13). Adept balls
    mid-corridor still block (L12). Army parked at the natural (off corridor)
    does not.

    Combatants already **behind** the rest park (``t ≤ 0`` on rest→main —
    leaving wave brushing / past the pack toward our home) do **not** block
    (L17): otherwise every move-out that touches the rest pack cancelled the
    empty-main dive.
    """
    if not isinstance(rest_cen, Point2) or not isinstance(enemy_main, Point2):
        return False
    for e in combatants:
        ep = getattr(e, "position", None)
        if not isinstance(ep, Point2):
            continue
        if float(ep.distance_to(enemy_main)) <= float(main_garrison_radius):
            if unit_is_hard_anti_ling(e):
                return False
            continue
        if dist_point_to_segment(ep, rest_cen, enemy_main) > float(
            corridor_clearance
        ):
            continue
        # Only block bodies between rest and main (toward the dive).
        if segment_param(ep, rest_cen, enemy_main) > 0.05:
            return False
    return True


def max_enemy_ground_range(combatants: Sequence[object], *, default: float = 0.0) -> float:
    """Largest ground weapon range among combatants (0 if none / melee)."""
    best = float(default)
    for e in combatants:
        try:
            r = float(getattr(e, "ground_range", 0.0) or 0.0)
        except (TypeError, ValueError):
            continue
        if r > best:
            best = r
    return best


def tip_keep_out_radius(
    combatants: Sequence[object],
    *,
    base: float = 9.0,
    range_margin: float = 5.0,
) -> float:
    """
    How far tip/rest scouts must stay from enemy combat.

    Scales up when Stalkers / Adepts / Marines are present so lings do not
    poke a ramp into ranged fire.
    """
    return max(float(base), max_enemy_ground_range(combatants) + float(range_margin))


def pull_point_out_of_range(
    watch: Point2,
    combatants: Sequence[object],
    *,
    toward: Point2,
    keep_out: float,
    steps: int = 8,
) -> Point2:
    """
    If ``watch`` is inside ``keep_out`` of any combatant, walk it toward
    ``toward`` until clear (or return ``toward``).
    """
    def _threatened(p: Point2) -> bool:
        for e in combatants:
            ep = getattr(e, "position", None)
            if not isinstance(ep, Point2):
                continue
            if float(p.distance_to(ep)) <= float(keep_out):
                return True
        return False

    if not _threatened(watch):
        return watch
    if not isinstance(toward, Point2):
        return watch
    best = toward
    for i in range(1, max(1, int(steps)) + 1):
        t = i / float(steps)
        cand = Point2(
            (
                float(watch.x) + (float(toward.x) - float(watch.x)) * t,
                float(watch.y) + (float(toward.y) - float(watch.y)) * t,
            )
        )
        if not _threatened(cand):
            return cand
        best = cand
    return best


def enemy_has_ranged_combatants(
    combatants: Sequence[object], *, min_range: float = 2.0
) -> bool:
    """True when any visible combatant can shoot beyond melee."""
    return max_enemy_ground_range(combatants) >= float(min_range)


def combatants_near_point(
    point: Point2,
    combatants: Sequence[object],
    *,
    radius: float,
) -> list:
    """Combatants within ``radius`` of ``point``."""
    near: list = []
    if not isinstance(point, Point2):
        return near
    for e in combatants:
        ep = getattr(e, "position", None)
        if not isinstance(ep, Point2):
            continue
        if float(point.distance_to(ep)) <= float(radius):
            near.append(e)
    return near


def flee_point_from_threats(
    pos: Point2,
    threats: Sequence[object],
    *,
    toward: Optional[Point2] = None,
    step: float = 12.0,
) -> Point2:
    """
    Step away from the threat centroid; bias toward ``toward`` when given
    (off-path rest park / home) so the pack does not flee onto the attack path.
    """
    if not isinstance(pos, Point2):
        return pos
    txs: list[float] = []
    tys: list[float] = []
    for e in threats:
        ep = getattr(e, "position", None)
        if isinstance(ep, Point2):
            txs.append(float(ep.x))
            tys.append(float(ep.y))
    if not txs:
        return toward if isinstance(toward, Point2) else pos
    cx, cy = sum(txs) / len(txs), sum(tys) / len(tys)
    dx, dy = float(pos.x) - cx, float(pos.y) - cy
    length = (dx * dx + dy * dy) ** 0.5
    if length < 1e-3:
        if isinstance(toward, Point2):
            dx = float(toward.x) - float(pos.x)
            dy = float(toward.y) - float(pos.y)
            length = (dx * dx + dy * dy) ** 0.5
        if length < 1e-3:
            dx, dy, length = 1.0, 0.0, 1.0
    scale = float(step) / length
    away = Point2((float(pos.x) + dx * scale, float(pos.y) + dy * scale))
    if isinstance(toward, Point2):
        return Point2(
            (
                float(away.x) * 0.7 + float(toward.x) * 0.3,
                float(away.y) * 0.7 + float(toward.y) * 0.3,
            )
        )
    return away


def should_surround_lone_melee(
    own_units: Sequence[object],
    threats: Sequence[object],
    *,
    min_own: int = 8,
    max_melee: int = 1,
) -> bool:
    """
    True when a large ling pack can cleanly surround a lone melee (Zealot).

    Diving INTO a defended main is still forbidden; this only covers a chase
    into our staging pack. Ranged threats → never surround here.
    """
    if len(own_units) < int(min_own) or not threats:
        return False
    if enemy_has_ranged_combatants(threats):
        return False
    return 1 <= len(threats) <= int(max_melee)
