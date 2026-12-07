"""Executor hammer: assign gas workers even when speed-mining sticky is stuck."""

from types import SimpleNamespace
from unittest.mock import MagicMock

from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2

from src.teacher.executor import TeacherExecutor


def _worker(tag: int, *, carrying_mins: bool = False, order_target=None):
    w = MagicMock()
    w.tag = tag
    w.position = Point2((1.0 + 0.1 * tag, 0.0))
    w.is_carrying_minerals = carrying_mins
    w.is_carrying_vespene = False
    w.is_returning = False
    w.is_idle = False
    w.is_gathering = False
    w.is_ready = True
    w.type_id = UnitTypeId.DRONE
    w.order_target = order_target
    w.orders = []
    w.stop = MagicMock(return_value="stop")
    w.gather = MagicMock(return_value="gather")
    w.distance_to = lambda other, _p=w.position: (
        abs(_p.x - getattr(getattr(other, "position", other), "x", 0.0))
    )
    return w


def test_force_gas_saturation_assigns_when_nobody_on_gas():
    bot = MagicMock()
    ext = MagicMock()
    ext.tag = 55
    ext.position = Point2((3.0, 3.0))
    ext.assigned_harvesters = 3  # stale
    ext.is_ready = True
    ext.type_id = UnitTypeId.EXTRACTOR
    ready = MagicMock()
    ready.exists = True
    ready.__iter__ = lambda self: iter([ext])
    group = MagicMock()
    group.ready = ready
    group.exists = True
    bot.structures = MagicMock(return_value=group)
    bot.gas_buildings = None

    workers = [_worker(i) for i in range(1, 5)]
    for w in workers:
        w.is_idle = True
        w.is_gathering = False
    bot.workers = workers

    ex = TeacherExecutor()
    ex._gas_worker_quota = 3
    ex._do = MagicMock()

    ex._force_gas_saturation(bot, {1, 2, 3, 4})

    # Idle workers: gather only (no stop) × 3
    assert ex._do.call_count == 3


def test_force_gas_ignores_idle_drones_with_stale_extractor_target():
    """Idle + order_target=extractor must not count as on-gas (iter6 flat 30g)."""
    bot = MagicMock()
    ext = MagicMock()
    ext.tag = 55
    ext.position = Point2((3.0, 3.0))
    ext.assigned_harvesters = 3
    ext.is_ready = True
    ext.type_id = UnitTypeId.EXTRACTOR
    ready = MagicMock()
    ready.exists = True
    ready.__iter__ = lambda self: iter([ext])
    group = MagicMock()
    group.ready = ready
    group.exists = True
    bot.structures = MagicMock(return_value=group)
    bot.gas_buildings = None

    stuck = [_worker(i, order_target=55) for i in range(1, 4)]
    for w in stuck:
        w.is_idle = True
        w.is_gathering = False
    free = _worker(4)
    free.is_idle = True
    free.is_gathering = False
    bot.workers = stuck + [free]

    ex = TeacherExecutor()
    ex._gas_worker_quota = 3
    ex._do = MagicMock()
    ex._force_gas_saturation(bot, {1, 2, 3, 4})
    # 3 idle (stale target + free) get a fresh gather — not skipped as already_gas.
    assert ex._do.call_count == 3


def test_force_gas_quota_zero_pulls_workers_to_minerals():
    """Expand needs minerals — leftover gas drones must leave the extractor."""
    bot = MagicMock()
    ext = MagicMock()
    ext.tag = 55
    ext.position = Point2((3.0, 3.0))
    ext.assigned_harvesters = 3
    ext.is_ready = True
    ext.type_id = UnitTypeId.EXTRACTOR
    ready = MagicMock()
    ready.exists = True
    ready.__iter__ = lambda self: iter([ext])
    group = MagicMock()
    group.ready = ready
    group.exists = True
    bot.structures = MagicMock(return_value=group)
    bot.gas_buildings = None
    bot.vespene_geyser = []
    bot.townhalls = []
    mineral = MagicMock()
    mineral.position = Point2((0.0, 0.0))
    bot.mineral_field = [mineral]

    on_gas = [_worker(i, order_target=55) for i in range(1, 4)]
    for w in on_gas:
        w.is_idle = False
        w.is_gathering = True
    bot.workers = on_gas

    ex = TeacherExecutor()
    ex._gas_worker_quota = 0
    ex.mining = SimpleNamespace(_gas_workers={1, 2, 3})
    ex._do = MagicMock()
    ex._force_gas_saturation(bot, {1, 2, 3})

    # Each empty gas drone: stop + gather mineral.
    assert ex._do.call_count == 6
    assert ex.mining._gas_workers == set()
    for w in on_gas:
        w.gather.assert_called_with(mineral)


def test_force_gas_quota_zero_returns_vespene_before_minerals():
    """After 100 gas for ling speed: carriers must deliver, not freeze on minerals."""
    from sc2.ids.ability_id import AbilityId

    bot = MagicMock()
    ext = MagicMock()
    ext.tag = 55
    ext.position = Point2((3.0, 3.0))
    ext.assigned_harvesters = 1
    ext.is_ready = True
    ext.type_id = UnitTypeId.EXTRACTOR
    ready = MagicMock()
    ready.exists = True
    ready.__iter__ = lambda self: iter([ext])
    group = MagicMock()
    group.ready = ready
    group.exists = True
    bot.structures = MagicMock(return_value=group)
    bot.gas_buildings = None
    bot.vespene_geyser = []
    th = MagicMock()
    th.tag = 99
    th.position = Point2((0.0, 0.0))
    bot.townhalls = [th]
    mineral = MagicMock()
    mineral.position = Point2((5.0, 0.0))
    bot.mineral_field = [mineral]

    w = _worker(1, order_target=55)
    w.is_idle = False
    w.is_gathering = False
    w.is_returning = False
    w.is_carrying_vespene = True
    w.return_resource = MagicMock(return_value="return")
    bot.workers = [w]

    ex = TeacherExecutor()
    ex._gas_worker_quota = 0
    ex.mining = SimpleNamespace(_gas_workers={1})
    ex._do = MagicMock()
    ex._force_gas_saturation(bot, {1})

    w.gather.assert_not_called()
    w.stop.assert_not_called()
    # SMART return to hatch (or return_resource fallback).
    assert ex._do.call_count == 1
    assert ex.mining._gas_workers == set()


def test_force_gas_trims_fourth_on_single_extractor_roach_quota():
    """
    After roach transition the opening gas quota is 3 — a 4th on that
    extractor must be yanked to minerals (same hammer as ling-speed overfill).
    """
    bot = MagicMock()
    ext = MagicMock()
    ext.tag = 55
    ext.position = Point2((3.0, 3.0))
    ext.assigned_harvesters = 4
    ext.is_ready = True
    ext.type_id = UnitTypeId.EXTRACTOR
    ready = MagicMock()
    ready.exists = True
    ready.__iter__ = lambda self: iter([ext])
    group = MagicMock()
    group.ready = ready
    group.exists = True
    bot.structures = MagicMock(return_value=group)
    bot.gas_buildings = None
    bot.vespene_geyser = []
    bot.townhalls = []
    mineral = MagicMock()
    mineral.position = Point2((0.0, 0.0))
    bot.mineral_field = [mineral]

    on_gas = []
    for i in range(1, 5):
        w = _worker(i, order_target=55)
        w.is_idle = False
        w.is_gathering = True
        on_gas.append(w)
    bot.workers = on_gas

    ex = TeacherExecutor()
    ex._gas_worker_quota = 3  # saturate_gas_workers after warren
    ex.mining._gas_workers = {1, 2, 3, 4}
    ex._do = MagicMock()
    ex._force_gas_saturation(bot, {1, 2, 3, 4})

    assert ex._do.call_count == 2  # stop + gather for the surplus drone
    assert len(ex.mining._gas_workers) == 3
    pulled = [w for w in on_gas if w.gather.called]
    assert len(pulled) == 1
    pulled[0].gather.assert_called_with(mineral)


def test_force_gas_does_not_recruit_fourth_while_returner_in_cycle():
    """3 on extractor + 1 returning with gas must not pull a 4th (ling speed)."""
    bot = MagicMock()
    ext = MagicMock()
    ext.tag = 55
    ext.position = Point2((3.0, 3.0))
    ext.assigned_harvesters = 3
    ext.is_ready = True
    ext.type_id = UnitTypeId.EXTRACTOR
    ready = MagicMock()
    ready.exists = True
    ready.__iter__ = lambda self: iter([ext])
    group = MagicMock()
    group.ready = ready
    group.exists = True
    bot.structures = MagicMock(return_value=group)
    bot.gas_buildings = None
    bot.vespene_geyser = []
    bot.townhalls = []
    bot.mineral_field = []

    on_ext = []
    for i in (1, 2, 3):
        w = _worker(i, order_target=55)
        w.is_idle = False
        w.is_gathering = True
        on_ext.append(w)
    ret = _worker(4)
    ret.is_idle = False
    ret.is_gathering = False
    ret.is_carrying_vespene = True
    ret.is_returning = True
    free = _worker(5)
    free.is_idle = True
    free.is_gathering = False
    bot.workers = on_ext + [ret, free]

    ex = TeacherExecutor()
    ex._gas_worker_quota = 3
    ex.mining._gas_workers = {1, 2, 3, 4}
    ex._do = MagicMock()
    ex._force_gas_saturation(bot, {1, 2, 3, 4, 5})

    # Surplus trim pulls one empty extractor drone — never the returner, never recruit 5.
    free.gather.assert_not_called()
    assert not (
        ret.gather.called and ret.gather.call_args and ret.gather.call_args[0]
    )


def test_force_gas_does_not_stop_worker_already_walking_to_gas():
    """Active gas gather must not be cancelled by stop() every frame (iter6–11)."""
    bot = MagicMock()
    ext = MagicMock()
    ext.tag = 55
    ext.position = Point2((3.0, 3.0))
    ext.assigned_harvesters = 1
    ext.is_ready = True
    ext.type_id = UnitTypeId.EXTRACTOR
    ready = MagicMock()
    ready.exists = True
    ready.__iter__ = lambda self: iter([ext])
    group = MagicMock()
    group.ready = ready
    group.exists = True
    bot.structures = MagicMock(return_value=group)
    bot.gas_buildings = None
    bot.vespene_geyser = []

    walker = _worker(1, order_target=55)
    walker.is_idle = False
    walker.is_gathering = True  # SC2 marks gather-walk as gathering
    bot.workers = [walker]

    ex = TeacherExecutor()
    ex._gas_worker_quota = 3
    ex._do = MagicMock()
    ex._force_gas_saturation(bot, {1})
    # Actively on gas → no stop, no re-gather (need = 3-1 = 2 but only 1 worker).
    # With need>0 but only this worker and on_gas → candidates empty → no-op.
    ex._do.assert_not_called()


def test_force_gas_trims_surplus_and_does_not_reshuffle_on_gas():
    """7 drones on 2 extractors must trim to 6 — never bounce between geysers."""
    bot = MagicMock()
    exts = []
    for tag, x in ((55, 3.0), (56, 6.0)):
        ext = MagicMock()
        ext.tag = tag
        ext.position = Point2((x, 3.0))
        ext.assigned_harvesters = 4  # stale / overfull — must not reshuffle
        ext.is_ready = True
        ext.type_id = UnitTypeId.EXTRACTOR
        exts.append(ext)
    ready = MagicMock()
    ready.exists = True
    ready.__iter__ = lambda self: iter(exts)
    group = MagicMock()
    group.ready = ready
    group.exists = True
    bot.structures = MagicMock(return_value=group)
    bot.gas_buildings = None
    bot.vespene_geyser = []
    bot.townhalls = []
    mineral = MagicMock()
    mineral.tag = 10
    mineral.position = Point2((0.0, 0.0))
    bot.mineral_field = [mineral]

    workers = []
    for i in range(1, 8):
        # Alternate order targets between the two extractors.
        w = _worker(i, order_target=55 if i % 2 else 56)
        w.is_idle = False
        w.is_gathering = True
        workers.append(w)
    bot.workers = workers

    ex = TeacherExecutor()
    ex._gas_worker_quota = 6
    ex.mining._gas_workers = {1, 2, 3, 4, 5, 6, 7}
    ex._do = MagicMock()
    ex._force_gas_saturation(bot, set(range(1, 8)))

    # One surplus drone pulled to minerals (stop + gather mineral).
    assert ex._do.call_count == 2
    # Remaining sticky must be at most 6.
    assert len(ex.mining._gas_workers) == 6


def test_force_gas_does_not_count_mineral_miners_near_extractor():
    """Mineral gather near an extractor must not satisfy the gas quota."""
    bot = MagicMock()
    ext = MagicMock()
    ext.tag = 55
    ext.position = Point2((3.0, 3.0))
    ext.assigned_harvesters = 0
    ext.is_ready = True
    ext.type_id = UnitTypeId.EXTRACTOR
    ready = MagicMock()
    ready.exists = True
    ready.__iter__ = lambda self: iter([ext])
    group = MagicMock()
    group.ready = ready
    group.exists = True
    bot.structures = MagicMock(return_value=group)
    bot.gas_buildings = None
    bot.vespene_geyser = []

    # Gathering minerals while standing next to the extractor.
    miners = []
    for i in range(1, 4):
        w = _worker(i, order_target=10)  # mineral tag
        w.is_idle = False
        w.is_gathering = True
        w.position = Point2((3.0, 3.1))
        w.distance_to = lambda other, _p=w.position: 0.5
        miners.append(w)
    bot.workers = miners

    ex = TeacherExecutor()
    ex._gas_worker_quota = 3
    ex._do = MagicMock()
    ex._force_gas_saturation(bot, {1, 2, 3})
    # Must re-assign onto gas (stop + gather × 3), not treat as already on_gas.
    assert ex._do.call_count == 6


def test_force_gas_treats_geyser_order_target_as_on_gas():
    """SC2 geyser order_target must count as on-gas (iter15 flat 22g after nest)."""
    bot = MagicMock()
    ext = MagicMock()
    ext.tag = 55
    ext.position = Point2((3.0, 3.0))
    ext.assigned_harvesters = 3
    ext.is_ready = True
    ext.type_id = UnitTypeId.EXTRACTOR
    ready = MagicMock()
    ready.exists = True
    ready.__iter__ = lambda self: iter([ext])
    group = MagicMock()
    group.ready = ready
    group.exists = True
    bot.structures = MagicMock(return_value=group)
    bot.gas_buildings = None

    geyser = MagicMock()
    geyser.tag = 77
    geyser.position = Point2((3.0, 3.0))
    geyser.distance_to = lambda other: 2.5  # within 3.0 hatch-geyser slack
    bot.vespene_geyser = [geyser]

    miners = []
    for i in range(1, 4):
        w = _worker(i, order_target=77)  # geyser tag, not extractor
        w.is_idle = False
        w.is_gathering = True
        miners.append(w)
    bot.workers = miners

    ex = TeacherExecutor()
    ex._gas_worker_quota = 3
    ex._do = MagicMock()
    ex._force_gas_saturation(bot, {1, 2, 3})
    # All three already on gas via geyser target → must not stop/re-gather.
    ex._do.assert_not_called()


def test_force_gas_recruits_third_despite_sticky_ghost_when_assigned_has_room():
    """G2: ghost sticky must not block; assigned=2 shows a real free slot."""
    bot = MagicMock()
    ext = MagicMock()
    ext.tag = 55
    ext.position = Point2((3.0, 3.0))
    ext.assigned_harvesters = 2
    ext.is_ready = True
    ext.type_id = UnitTypeId.EXTRACTOR
    ready = MagicMock()
    ready.exists = True
    ready.__iter__ = lambda self: iter([ext])
    group = MagicMock()
    group.ready = ready
    group.exists = True
    bot.structures = MagicMock(return_value=group)
    bot.gas_buildings = None
    bot.vespene_geyser = []
    bot.townhalls = []
    bot.mineral_field = []

    visible = []
    for i in (1, 2):
        w = _worker(i, order_target=55)
        w.is_idle = False
        w.is_gathering = True
        visible.append(w)
    free = _worker(4)
    free.is_idle = True
    free.is_gathering = False
    bot.workers = visible + [free]

    ex = TeacherExecutor()
    ex._gas_worker_quota = 3
    ex.mining._gas_workers = {1, 2, 3}
    ex._do = MagicMock()
    ex._force_gas_saturation(bot, {1, 2, 3, 4})

    assert ex._do.call_count == 1
    free.gather.assert_called()
    assert ex.mining._gas_workers == {1, 2, 4}


def test_force_gas_does_not_recruit_fourth_when_assigned_three_with_two_visible():
    """G13: assigned=3 with 2 visible → no recruit (prevents persistent 4th)."""
    bot = MagicMock()
    ext = MagicMock()
    ext.tag = 55
    ext.position = Point2((3.0, 3.0))
    ext.assigned_harvesters = 3
    ext.is_ready = True
    ext.type_id = UnitTypeId.EXTRACTOR
    ready = MagicMock()
    ready.exists = True
    ready.__iter__ = lambda self: iter([ext])
    group = MagicMock()
    group.ready = ready
    group.exists = True
    bot.structures = MagicMock(return_value=group)
    bot.gas_buildings = None
    bot.vespene_geyser = []
    bot.townhalls = []
    bot.mineral_field = []

    visible = []
    for i in (1, 2):
        w = _worker(i, order_target=55)
        w.is_idle = False
        w.is_gathering = True
        visible.append(w)
    free = _worker(4)
    free.is_idle = True
    free.is_gathering = False
    bot.workers = visible + [free]

    ex = TeacherExecutor()
    ex._gas_worker_quota = 3
    ex.mining._gas_workers = {1, 2}
    ex._do = MagicMock()
    ex._force_gas_saturation(bot, {1, 2, 4})

    free.gather.assert_not_called()
    assert ex._do.call_count == 0


def test_force_gas_still_recruits_when_gas_truly_empty_despite_stale_assigned():
    """assigned_harvesters=3 with nobody visible/sticky must not block refill."""
    bot = MagicMock()
    ext = MagicMock()
    ext.tag = 55
    ext.position = Point2((3.0, 3.0))
    ext.assigned_harvesters = 3  # stale after pull-off
    ext.is_ready = True
    ext.type_id = UnitTypeId.EXTRACTOR
    ready = MagicMock()
    ready.exists = True
    ready.__iter__ = lambda self: iter([ext])
    group = MagicMock()
    group.ready = ready
    group.exists = True
    bot.structures = MagicMock(return_value=group)
    bot.gas_buildings = None
    bot.vespene_geyser = []

    workers = [_worker(i) for i in range(1, 5)]
    for w in workers:
        w.is_idle = True
        w.is_gathering = False
    bot.workers = workers

    ex = TeacherExecutor()
    ex._gas_worker_quota = 3
    ex.mining._gas_workers = set()
    ex._do = MagicMock()
    ex._force_gas_saturation(bot, {1, 2, 3, 4})
    assert ex._do.call_count == 3


def test_force_gas_does_not_recruit_into_assigned_full_extractor():
    """G13 wins over fill-at-all-costs: assigned=3 blocks recruit (no 4th)."""
    bot = MagicMock()
    ext = MagicMock()
    ext.tag = 55
    ext.position = Point2((3.0, 3.0))
    ext.assigned_harvesters = 3
    ext.is_ready = True
    ext.type_id = UnitTypeId.EXTRACTOR
    ready = MagicMock()
    ready.exists = True
    ready.__iter__ = lambda self: iter([ext])
    group = MagicMock()
    group.ready = ready
    group.exists = True
    bot.structures = MagicMock(return_value=group)
    bot.gas_buildings = None
    bot.vespene_geyser = []
    bot.townhalls = []
    bot.mineral_field = []

    visible = []
    for i in (1, 2):
        w = _worker(i, order_target=55)
        w.is_idle = False
        w.is_gathering = True
        visible.append(w)
    free = _worker(4)
    free.is_idle = True
    free.is_gathering = False
    bot.workers = visible + [free]

    ex = TeacherExecutor()
    ex._gas_worker_quota = 3
    ex.mining._gas_workers = {1, 2}
    ex._do = MagicMock()
    ex._force_gas_saturation(bot, {1, 2, 4})
    free.gather.assert_not_called()
    assert ex._do.call_count == 0
