import asyncio
from unittest.mock import MagicMock

from sc2.position import Point2

from src.runtime.speed_mining_controller import (
    TOWNHALL_RADIUS,
    TOWNHALL_RETURN_FACTOR,
    SpeedMiningController,
    _mineral_boost_point,
    _townhall_boost_point,
)


def _make_worker(tag: int, pos: Point2, **kwargs):
    w = MagicMock()
    w.tag = tag
    w.position = pos
    w.orders = kwargs.get("orders", [])
    w.is_idle = kwargs.get("is_idle", False)
    w.is_gathering = kwargs.get("is_gathering", False)
    w.is_returning = kwargs.get("is_returning", False)
    w.is_carrying_minerals = kwargs.get("is_carrying_minerals", False)
    w.is_carrying_vespene = False
    w.is_carrying_resource = w.is_carrying_minerals
    w.order_target = kwargs.get("order_target", None)
    w.distance_to = lambda p, _pos=pos: (
        (_pos.x - (getattr(p, "position", p).x)) ** 2
        + (_pos.y - (getattr(p, "position", p).y)) ** 2
    ) ** 0.5
    w.move = MagicMock(return_value=f"move-{tag}")
    w.gather = MagicMock(return_value=f"gather-{tag}")
    return w


def _make_mineral(tag: int, pos: Point2):
    m = MagicMock()
    m.tag = tag
    m.position = pos
    m.radius = 1.125
    m.distance_to = lambda p, _pos=pos: ((_pos.x - p.x) ** 2 + (_pos.y - p.y) ** 2) ** 0.5
    return m


def test_mineral_boost_point_lies_between_patch_and_hatch():
    mineral = _make_mineral(1, Point2((20.0, 20.0)))
    hatch = Point2((10.0, 10.0))
    boost = _mineral_boost_point(mineral, hatch)
    assert mineral.position.distance_to(hatch) > boost.distance_to(hatch)


def test_townhall_boost_point_offsets_from_hatch():
    th = MagicMock()
    th.position = Point2((0.0, 0.0))
    worker_pos = Point2((10.0, 0.0))
    p = _townhall_boost_point(th, worker_pos)
    expected = TOWNHALL_RADIUS * TOWNHALL_RETURN_FACTOR
    assert abs(p.distance_to(th.position) - expected) < 0.05
    assert p.x > 0


def test_speed_mining_sticky_patch_assignment():
    async def _run():
        bot = MagicMock()
        hatch = Point2((0.0, 0.0))
        bot._mine_anchor_pos = hatch
        bot.townhalls = MagicMock()
        bot.townhalls.exists = True
        th = MagicMock()
        th.tag = 99
        th.position = hatch
        bot.townhalls.first = th
        bot.townhalls.closest_to = MagicMock(return_value=th)

        m1 = _make_mineral(10, Point2((5.0, 0.0)))
        m2 = _make_mineral(11, Point2((6.0, 0.0)))
        bot.mineral_field = [m1, m2]
        bot.structures = MagicMock(return_value=MagicMock(ready=MagicMock(exists=False)))
        bot.vespene_geyser = []
        bot.do = MagicMock()

        w1 = _make_worker(1, Point2((1.0, 0.0)), is_idle=True)
        w2 = _make_worker(2, Point2((1.5, 0.0)), is_idle=True)
        bot.workers = [w1, w2]

        ctrl = SpeedMiningController()
        await ctrl.step(bot, {1, 2})
        assert ctrl._worker_to_patch[1] in {10, 11}
        assert ctrl._worker_to_patch[2] in {10, 11}
        first = dict(ctrl._worker_to_patch)
        await ctrl.step(bot, {1, 2})
        assert ctrl._worker_to_patch == first

    asyncio.run(_run())


def test_speed_mining_issues_move_when_in_boost_band():
    async def _run():
        bot = MagicMock()
        hatch_pos = Point2((0.0, 0.0))
        bot._mine_anchor_pos = hatch_pos
        bot.townhalls = MagicMock()
        bot.townhalls.exists = True
        th = MagicMock()
        th.tag = 99
        th.position = hatch_pos
        bot.townhalls.first = th
        bot.townhalls.closest_to = MagicMock(return_value=th)
        bot.structures = MagicMock(return_value=MagicMock(ready=MagicMock(exists=False)))
        bot.vespene_geyser = []
        bot.do = MagicMock()

        mineral = _make_mineral(10, Point2((8.0, 0.0)))
        bot.mineral_field = [mineral]
        boost = _mineral_boost_point(mineral, hatch_pos)
        # Offset ~1.0 from boost so dist_sq ~= 1.0 (inside 0.5625..4.0)
        worker = _make_worker(
            1,
            Point2((boost.x - 1.0, boost.y)),
            is_idle=False,
            is_gathering=True,
            orders=[MagicMock()],
        )
        bot.workers = [worker]

        ctrl = SpeedMiningController()
        ctrl._worker_to_patch[1] = 10
        ctrl._patch_to_workers[10] = {1}
        await ctrl.step(bot, {1})

        worker.move.assert_called()
        assert bot.do.call_count >= 1

    asyncio.run(_run())


def test_resolve_speed_mining_controller():
    """Resolution wiring without importing ZergBuildBot (pulls cv2 / SC2 UI)."""
    import pytest

    from src.runtime.speed_mining_controller import SpeedMiningController

    pytest.importorskip("cv2")
    try:
        from src.zerg_build_bot import ZergBuildBot
    except ModuleNotFoundError as exc:
        pytest.skip(f"ZergBuildBot deps missing: {exc}")
    bot = ZergBuildBot(training_conf={"mining_controller": "speed"})
    assert isinstance(bot.mining_controller, SpeedMiningController)


def test_speed_mining_controller_constructs():
    from src.runtime.speed_mining_controller import SpeedMiningController

    assert SpeedMiningController() is not None


def test_speed_mining_fills_gas_from_busy_mineral_workers():
    """Regression: gas fill must not require idle workers (miners are almost never idle)."""

    async def _run():
        bot = MagicMock()
        hatch = Point2((0.0, 0.0))
        bot._mine_anchor_pos = hatch
        bot.townhalls = MagicMock()
        bot.townhalls.exists = True
        th = MagicMock()
        th.tag = 99
        th.position = hatch
        bot.townhalls.first = th
        bot.townhalls.closest_to = MagicMock(return_value=th)
        bot.do = MagicMock()
        bot.vespene_geyser = []
        bot._gas_worker_quota = 3

        mineral = _make_mineral(10, Point2((5.0, 0.0)))
        bot.mineral_field = [mineral]

        extractor = MagicMock()
        extractor.tag = 55
        extractor.position = Point2((3.0, 3.0))
        ready = MagicMock()
        ready.exists = True
        ready.__iter__ = lambda self: iter([extractor])
        structures = MagicMock()
        structures.ready = ready
        bot.structures = MagicMock(return_value=structures)

        workers = []
        for i in range(4):
            w = _make_worker(
                i + 1,
                Point2((1.0 + 0.1 * i, 0.0)),
                is_idle=False,
                is_gathering=True,
                orders=[MagicMock()],
                order_target=10,
            )
            workers.append(w)
        bot.workers = workers

        ctrl = SpeedMiningController()
        # Pre-assign all to the mineral patch (saturated).
        for w in workers:
            ctrl._worker_to_patch[int(w.tag)] = 10
            ctrl._patch_to_workers.setdefault(10, set()).add(int(w.tag))

        await ctrl.step(bot, {1, 2, 3, 4})

        assert len(ctrl._gas_workers) == 3
        assert any(w.gather.called for w in workers)
        gas_gathers = [
            w for w in workers if w.gather.called and w.gather.call_args[0][0] is extractor
        ]
        assert len(gas_gathers) == 3

        # Next step must keep gas workers off minerals.
        bot.do.reset_mock()
        for w in workers:
            w.gather.reset_mock()
            if int(w.tag) in ctrl._gas_workers:
                w.order_target = 55
                w.is_gathering = True
                w.is_idle = False
                w.orders = [MagicMock()]
        await ctrl.step(bot, {1, 2, 3, 4})
        assert len(ctrl._gas_workers) == 3
        for wtag in ctrl._gas_workers:
            assert wtag not in ctrl._worker_to_patch

    asyncio.run(_run())


def test_speed_mining_pulls_excess_gas_workers_down_to_quota():
    """Regression: extras must get mineral gather, not only leave the gas set."""

    async def _run():
        bot = MagicMock()
        hatch = Point2((0.0, 0.0))
        bot._mine_anchor_pos = hatch
        bot._gas_worker_quota = 3
        bot.townhalls = MagicMock()
        bot.townhalls.exists = True
        th = MagicMock()
        th.tag = 99
        th.position = hatch
        bot.townhalls.first = th
        bot.townhalls.closest_to = MagicMock(return_value=th)
        bot.do = MagicMock()
        bot.vespene_geyser = []

        mineral = _make_mineral(10, Point2((5.0, 0.0)))
        bot.mineral_field = [mineral]

        extractor = MagicMock()
        extractor.tag = 55
        extractor.position = Point2((3.0, 3.0))
        ready = MagicMock()
        ready.exists = True
        ready.__iter__ = lambda self: iter([extractor])
        structures = MagicMock()
        structures.ready = ready
        bot.structures = MagicMock(return_value=structures)

        workers = []
        for i in range(4):
            w = _make_worker(
                i + 1,
                Point2((3.0 + 0.1 * i, 3.0)),
                is_idle=False,
                is_gathering=True,
                orders=[MagicMock()],
                order_target=55,
            )
            workers.append(w)
        bot.workers = workers

        ctrl = SpeedMiningController()
        for w in workers:
            ctrl._gas_workers.add(int(w.tag))

        await ctrl.step(bot, {1, 2, 3, 4})

        assert len(ctrl._gas_workers) == 3
        mineral_gathers = [
            w
            for w in workers
            if w.gather.called and w.gather.call_args[0][0] is mineral
        ]
        assert len(mineral_gathers) == 1

    asyncio.run(_run())


def test_speed_mining_respects_zero_gas_quota():
    async def _run():
        bot = MagicMock()
        hatch = Point2((0.0, 0.0))
        bot._mine_anchor_pos = hatch
        bot._gas_worker_quota = 0
        bot.townhalls = MagicMock()
        bot.townhalls.exists = True
        th = MagicMock()
        th.tag = 99
        th.position = hatch
        bot.townhalls.first = th
        bot.townhalls.closest_to = MagicMock(return_value=th)
        bot.do = MagicMock()
        bot.vespene_geyser = []
        mineral = _make_mineral(10, Point2((5.0, 0.0)))
        bot.mineral_field = [mineral]

        extractor = MagicMock()
        extractor.tag = 55
        extractor.position = Point2((3.0, 3.0))
        ready = MagicMock()
        ready.exists = True
        ready.__iter__ = lambda self: iter([extractor])
        structures = MagicMock()
        structures.ready = ready
        bot.structures = MagicMock(return_value=structures)

        w = _make_worker(
            1,
            Point2((3.0, 3.0)),
            is_idle=False,
            is_gathering=True,
            orders=[MagicMock()],
            order_target=55,
        )
        bot.workers = [w]
        ctrl = SpeedMiningController()
        ctrl._gas_workers.add(1)
        await ctrl.step(bot, {1})
        assert ctrl._gas_workers == set()
        w.gather.assert_called_with(mineral)

    asyncio.run(_run())


def test_speed_mining_no_fourth_drone_when_gas_worker_idle_after_return():
    """Regression: post-return idle reserved gas worker must not free a 4th slot."""

    async def _run():
        bot = MagicMock()
        hatch = Point2((0.0, 0.0))
        bot._mine_anchor_pos = hatch
        bot._gas_worker_quota = 3
        bot.townhalls = MagicMock()
        bot.townhalls.exists = True
        th = MagicMock()
        th.tag = 99
        th.position = hatch
        bot.townhalls.first = th
        bot.townhalls.closest_to = MagicMock(return_value=th)
        bot.do = MagicMock()
        bot.vespene_geyser = []

        mineral = _make_mineral(10, Point2((5.0, 0.0)))
        bot.mineral_field = [mineral]

        extractor = MagicMock()
        extractor.tag = 55
        extractor.position = Point2((3.0, 3.0))
        ready = MagicMock()
        ready.exists = True
        ready.__iter__ = lambda self: iter([extractor])
        structures = MagicMock()
        structures.ready = ready
        bot.structures = MagicMock(return_value=structures)

        # A briefly idle after return boost; B/C still on extractor; D on minerals.
        a = _make_worker(1, Point2((1.0, 0.0)), is_idle=True, orders=[], order_target=None)
        b = _make_worker(
            2,
            Point2((3.0, 3.0)),
            is_idle=False,
            is_gathering=True,
            orders=[MagicMock()],
            order_target=55,
        )
        c = _make_worker(
            3,
            Point2((3.1, 3.0)),
            is_idle=False,
            is_gathering=True,
            orders=[MagicMock()],
            order_target=55,
        )
        d = _make_worker(
            4,
            Point2((5.0, 0.0)),
            is_idle=False,
            is_gathering=True,
            orders=[MagicMock()],
            order_target=10,
        )
        bot.workers = [a, b, c, d]

        ctrl = SpeedMiningController()
        ctrl._gas_workers = {1, 2, 3}
        ctrl._worker_to_patch[4] = 10
        ctrl._patch_to_workers[10] = {4}

        await ctrl.step(bot, {1, 2, 3, 4})

        assert ctrl._gas_workers == {1, 2, 3}
        assert not d.gather.called or (
            d.gather.called and d.gather.call_args[0][0] is not extractor
        )
        # Idle reserved worker is re-queued onto the extractor (not replaced).
        a.gather.assert_called_with(extractor)

    asyncio.run(_run())


def test_speed_mining_caps_gas_cycle_when_returner_pushes_over_quota():
    """Regression: 3 on extractor + 1 returning must not keep 4 reserved forever."""

    async def _run():
        bot = MagicMock()
        hatch = Point2((0.0, 0.0))
        bot._mine_anchor_pos = hatch
        bot._gas_worker_quota = 3
        bot.townhalls = MagicMock()
        bot.townhalls.exists = True
        th = MagicMock()
        th.tag = 99
        th.position = hatch
        bot.townhalls.first = th
        bot.townhalls.closest_to = MagicMock(return_value=th)
        bot.do = MagicMock()
        bot.vespene_geyser = []

        mineral = _make_mineral(10, Point2((5.0, 0.0)))
        bot.mineral_field = [mineral]

        extractor = MagicMock()
        extractor.tag = 55
        extractor.position = Point2((3.0, 3.0))
        ready = MagicMock()
        ready.exists = True
        ready.__iter__ = lambda self: iter([extractor])
        structures = MagicMock()
        structures.ready = ready
        bot.structures = MagicMock(return_value=structures)

        on_ext = []
        for i in range(3):
            on_ext.append(
                _make_worker(
                    i + 1,
                    Point2((3.0 + 0.1 * i, 3.0)),
                    is_idle=False,
                    is_gathering=True,
                    orders=[MagicMock()],
                    order_target=55,
                )
            )
        # 4th is returning with gas — old logic kept all 4 in _gas_workers.
        ret = _make_worker(
            4,
            Point2((1.0, 0.0)),
            is_idle=False,
            is_returning=True,
            orders=[MagicMock()],
            order_target=99,
        )
        ret.is_carrying_vespene = True
        ret.is_carrying_resource = True
        bot.workers = on_ext + [ret]

        ctrl = SpeedMiningController()
        ctrl._gas_workers = {1, 2, 3, 4}

        await ctrl.step(bot, {1, 2, 3, 4})

        assert len(ctrl._gas_workers) == 3
        # Prefer releasing an empty gas drone — never interrupt the returner.
        pulled = [
            w
            for w in on_ext
            if w.gather.called and w.gather.call_args[0][0] is mineral
        ]
        assert len(pulled) == 1
        assert int(pulled[0].tag) not in ctrl._gas_workers
        assert not (
            ret.gather.called and ret.gather.call_args[0][0] is mineral
        )

    asyncio.run(_run())


def test_zero_gas_quota_delivers_vespene_before_minerals():
    """Pulled gas drones with cargo must return first — no hatch↔mineral zigzag."""

    async def _run():
        bot = MagicMock()
        hatch = Point2((0.0, 0.0))
        bot._mine_anchor_pos = hatch
        bot._gas_worker_quota = 0
        bot.townhalls = MagicMock()
        bot.townhalls.exists = True
        th = MagicMock()
        th.tag = 99
        th.position = hatch
        bot.townhalls.first = th
        bot.townhalls.closest_to = MagicMock(return_value=th)
        bot.do = MagicMock()
        bot.vespene_geyser = []
        mineral = _make_mineral(10, Point2((5.0, 0.0)))
        bot.mineral_field = [mineral]

        extractor = MagicMock()
        extractor.tag = 55
        extractor.position = Point2((3.0, 3.0))
        ready = MagicMock()
        ready.exists = True
        ready.__iter__ = lambda self: iter([extractor])
        structures = MagicMock()
        structures.ready = ready
        bot.structures = MagicMock(return_value=structures)

        # Mid-return after quota drops (100 gas banked).
        w = _make_worker(
            1,
            Point2((1.5, 1.5)),
            is_idle=False,
            is_returning=False,
            orders=[MagicMock()],
            order_target=55,
        )
        w.is_carrying_vespene = True
        w.is_carrying_resource = True
        w.is_gathering = False
        bot.workers = [w]

        ctrl = SpeedMiningController()
        ctrl._gas_workers.add(1)
        await ctrl.step(bot, {1})

        assert ctrl._gas_workers == set()
        assert not w.gather.called
        # Return boost / SMART to townhall — not a mineral gather.
        assert bot.do.called

        # After cargo drop: empty drone finally goes to minerals (gather or boost).
        w.is_carrying_vespene = False
        w.is_carrying_resource = False
        w.is_returning = False
        w.is_idle = True
        w.orders = []
        w.order_target = None
        w.gather.reset_mock()
        w.move.reset_mock()
        bot.do.reset_mock()
        await ctrl.step(bot, {1})
        assert w.gather.called or w.move.called

    asyncio.run(_run())


def test_sticky_gas_does_not_recruit_while_slot_temporarily_missing():
    """Regression: drone missing one frame must not free a slot for a 4th."""

    async def _run():
        bot = MagicMock()
        hatch = Point2((0.0, 0.0))
        bot._mine_anchor_pos = hatch
        bot._gas_worker_quota = 3
        bot.townhalls = MagicMock()
        bot.townhalls.exists = True
        th = MagicMock()
        th.tag = 99
        th.position = hatch
        bot.townhalls.first = th
        bot.townhalls.closest_to = MagicMock(return_value=th)
        bot.do = MagicMock()
        bot.vespene_geyser = []

        mineral = _make_mineral(10, Point2((5.0, 0.0)))
        bot.mineral_field = [mineral]

        extractor = MagicMock()
        extractor.tag = 55
        extractor.position = Point2((3.0, 3.0))
        extractor.assigned_harvesters = 2
        ready = MagicMock()
        ready.exists = True
        ready.__iter__ = lambda self: iter([extractor])
        structures = MagicMock()
        structures.ready = ready
        bot.structures = MagicMock(return_value=structures)

        a = _make_worker(
            1, Point2((3.0, 3.0)), is_gathering=True, orders=[MagicMock()], order_target=55
        )
        b = _make_worker(
            2, Point2((3.1, 3.0)), is_gathering=True, orders=[MagicMock()], order_target=55
        )
        # Tag 3 is sticky but absent from bot.workers this frame (inside extractor).
        mineral_drone = _make_worker(
            4, Point2((5.0, 0.0)), is_gathering=True, orders=[MagicMock()], order_target=10
        )
        bot.workers = [a, b, mineral_drone]

        ctrl = SpeedMiningController()
        ctrl._gas_workers = {1, 2, 3}
        await ctrl.step(bot, {1, 2, 4})

        assert ctrl._gas_workers == {1, 2, 3}
        assert 4 not in ctrl._gas_workers
        assert ctrl._gas_missing_steps.get(3, 0) == 1
        assert not mineral_drone.gather.called or (
            mineral_drone.gather.call_args[0][0] is not extractor
        )

    asyncio.run(_run())


def test_sticky_gas_slots_never_grow_past_three_when_undercounted():
    """Regression: 3 sticky + 1 rogue on gas must not recruit a 5th from minerals."""

    async def _run():
        bot = MagicMock()
        hatch = Point2((0.0, 0.0))
        bot._mine_anchor_pos = hatch
        bot._gas_worker_quota = 3
        bot.townhalls = MagicMock()
        bot.townhalls.exists = True
        th = MagicMock()
        th.tag = 99
        th.position = hatch
        bot.townhalls.first = th
        bot.townhalls.closest_to = MagicMock(return_value=th)
        bot.do = MagicMock()
        bot.vespene_geyser = []

        mineral = _make_mineral(10, Point2((5.0, 0.0)))
        bot.mineral_field = [mineral]

        extractor = MagicMock()
        extractor.tag = 55
        extractor.position = Point2((3.0, 3.0))
        extractor.assigned_harvesters = 4
        ready = MagicMock()
        ready.exists = True
        ready.__iter__ = lambda self: iter([extractor])
        structures = MagicMock()
        structures.ready = ready
        bot.structures = MagicMock(return_value=structures)

        reserved = [
            _make_worker(
                i + 1,
                Point2((3.0 + 0.1 * i, 3.0)),
                is_idle=False,
                is_gathering=True,
                orders=[MagicMock()],
                order_target=55,
            )
            for i in range(3)
        ]
        rogue = _make_worker(
            4,
            Point2((3.4, 3.0)),
            is_idle=False,
            is_gathering=True,
            orders=[MagicMock()],
            order_target=55,
        )
        mineral_drone = _make_worker(
            5,
            Point2((5.0, 0.0)),
            is_idle=False,
            is_gathering=True,
            orders=[MagicMock()],
            order_target=10,
        )
        bot.workers = reserved + [rogue, mineral_drone]

        ctrl = SpeedMiningController()
        ctrl._gas_workers = {1, 2, 3}
        await ctrl.step(bot, {1, 2, 3, 4, 5})

        assert len(ctrl._gas_workers) == 3
        assert 4 not in ctrl._gas_workers
        assert 5 not in ctrl._gas_workers
        # Rogue forced off gas; mineral drone never recruited.
        assert rogue.gather.called and rogue.gather.call_args[0][0] is mineral
        assert not mineral_drone.gather.called or (
            mineral_drone.gather.call_args[0][0] is not extractor
        )

    asyncio.run(_run())


def test_speed_mining_counts_queued_gather_as_on_gas():
    """Move + queued gather must count toward the cap (else a 4th is sent)."""

    async def _run():
        bot = MagicMock()
        hatch = Point2((0.0, 0.0))
        bot._mine_anchor_pos = hatch
        bot._gas_worker_quota = 3
        bot.townhalls = MagicMock()
        bot.townhalls.exists = True
        th = MagicMock()
        th.tag = 99
        th.position = hatch
        bot.townhalls.first = th
        bot.townhalls.closest_to = MagicMock(return_value=th)
        bot.do = MagicMock()
        bot.vespene_geyser = []

        mineral = _make_mineral(10, Point2((5.0, 0.0)))
        bot.mineral_field = [mineral]

        extractor = MagicMock()
        extractor.tag = 55
        extractor.position = Point2((3.0, 3.0))
        ready = MagicMock()
        ready.exists = True
        ready.__iter__ = lambda self: iter([extractor])
        structures = MagicMock()
        structures.ready = ready
        bot.structures = MagicMock(return_value=structures)

        # 3 drones: current order is move (Point2), queued target is extractor.
        workers = []
        for i in range(3):
            move_order = MagicMock()
            move_order.target = Point2((3.0, 3.0))
            gather_order = MagicMock()
            gather_order.target = 55
            w = _make_worker(
                i + 1,
                Point2((2.0 + 0.1 * i, 2.0)),
                is_idle=False,
                is_gathering=False,
                orders=[move_order, gather_order],
                order_target=None,  # current order is a Point2 move
            )
            workers.append(w)
        # 4th already on minerals — must NOT be pulled to gas.
        fourth = _make_worker(
            4,
            Point2((5.0, 0.0)),
            is_idle=False,
            is_gathering=True,
            orders=[MagicMock()],
            order_target=10,
        )
        workers.append(fourth)
        bot.workers = workers

        ctrl = SpeedMiningController()
        await ctrl.step(bot, {1, 2, 3, 4})

        assert len(ctrl._gas_workers) == 3
        assert 4 not in ctrl._gas_workers
        assert not fourth.gather.called or (
            fourth.gather.called and fourth.gather.call_args[0][0] is not extractor
        )

    asyncio.run(_run())


def test_speed_mining_counts_geyser_order_target_as_on_gas():
    """SC2 often keeps the geyser tag as order_target — must still cap at 3."""

    async def _run():
        bot = MagicMock()
        hatch = Point2((0.0, 0.0))
        bot._mine_anchor_pos = hatch
        bot._gas_worker_quota = 3
        bot.townhalls = MagicMock()
        bot.townhalls.exists = True
        th = MagicMock()
        th.tag = 99
        th.position = hatch
        bot.townhalls.first = th
        bot.townhalls.closest_to = MagicMock(return_value=th)
        bot.do = MagicMock()

        mineral = _make_mineral(10, Point2((5.0, 0.0)))
        bot.mineral_field = [mineral]

        extractor = MagicMock()
        extractor.tag = 55
        extractor.position = Point2((3.0, 3.0))
        extractor.distance_to = lambda p, _pos=extractor.position: (
            (_pos.x - getattr(p, "position", p).x) ** 2
            + (_pos.y - getattr(p, "position", p).y) ** 2
        ) ** 0.5
        geyser = MagicMock()
        geyser.tag = 77
        geyser.position = Point2((3.0, 3.0))
        geyser.distance_to = extractor.distance_to
        bot.vespene_geyser = [geyser]

        ready = MagicMock()
        ready.exists = True
        ready.__iter__ = lambda self: iter([extractor])
        structures = MagicMock()
        structures.ready = ready
        bot.structures = MagicMock(return_value=structures)

        workers = []
        for i in range(4):
            w = _make_worker(
                i + 1,
                Point2((3.0 + 0.1 * i, 3.0)),
                is_idle=False,
                is_gathering=True,
                orders=[MagicMock()],
                order_target=77,  # geyser tag, not extractor
            )
            workers.append(w)
        bot.workers = workers

        ctrl = SpeedMiningController()
        await ctrl.step(bot, {1, 2, 3, 4})

        assert len(ctrl._gas_workers) == 3
        mineral_gathers = [
            w
            for w in workers
            if w.gather.called and w.gather.call_args[0][0] is mineral
        ]
        assert len(mineral_gathers) == 1

    asyncio.run(_run())


def test_speed_mining_steals_non_reserved_drone_off_extractor():
    """Regression: a 4th drone on gas (not in _gas_workers) must be forced to minerals."""

    async def _run():
        bot = MagicMock()
        hatch = Point2((0.0, 0.0))
        bot._mine_anchor_pos = hatch
        bot._gas_worker_quota = 3
        bot.townhalls = MagicMock()
        bot.townhalls.exists = True
        th = MagicMock()
        th.tag = 99
        th.position = hatch
        bot.townhalls.first = th
        bot.townhalls.closest_to = MagicMock(return_value=th)
        bot.do = MagicMock()
        bot.vespene_geyser = []

        mineral = _make_mineral(10, Point2((5.0, 0.0)))
        bot.mineral_field = [mineral]

        extractor = MagicMock()
        extractor.tag = 55
        extractor.position = Point2((3.0, 3.0))
        ready = MagicMock()
        ready.exists = True
        ready.__iter__ = lambda self: iter([extractor])
        structures = MagicMock()
        structures.ready = ready
        bot.structures = MagicMock(return_value=structures)

        reserved = [
            _make_worker(
                i + 1,
                Point2((3.0 + 0.1 * i, 3.0)),
                is_idle=False,
                is_gathering=True,
                orders=[MagicMock(), MagicMock()],  # multi-order queue
                order_target=55,
            )
            for i in range(3)
        ]
        # 4th has multi-order gas gather and is NOT reserved — old code early-returned.
        fourth = _make_worker(
            4,
            Point2((3.3, 3.0)),
            is_idle=False,
            is_gathering=True,
            orders=[MagicMock(), MagicMock()],
            order_target=55,
        )
        bot.workers = reserved + [fourth]

        ctrl = SpeedMiningController()
        ctrl._gas_workers = {1, 2, 3}

        await ctrl.step(bot, {1, 2, 3, 4})

        assert ctrl._gas_workers == {1, 2, 3}
        fourth.gather.assert_called_with(mineral)
        assert fourth.gather.call_args[0][0] is mineral

    asyncio.run(_run())


def test_sticky_gas_keeps_inside_drone_when_extractor_still_full():
    """Regression: drone inside extractor (missing from workers) must not expire
    while assigned_harvesters is still at quota — that was recruiting a 4th and
    yanking the original back to minerals every cycle."""

    async def _run():
        bot = MagicMock()
        hatch = Point2((0.0, 0.0))
        bot._mine_anchor_pos = hatch
        bot._gas_worker_quota = 3
        bot.townhalls = MagicMock()
        bot.townhalls.exists = True
        th = MagicMock()
        th.tag = 99
        th.position = hatch
        bot.townhalls.first = th
        bot.townhalls.closest_to = MagicMock(return_value=th)
        bot.do = MagicMock()
        bot.vespene_geyser = []

        mineral = _make_mineral(10, Point2((5.0, 0.0)))
        bot.mineral_field = [mineral]

        extractor = MagicMock()
        extractor.tag = 55
        extractor.position = Point2((3.0, 3.0))
        # SC2 still counts the inside drone.
        extractor.assigned_harvesters = 3
        ready = MagicMock()
        ready.exists = True
        ready.__iter__ = lambda self: iter([extractor])
        structures = MagicMock()
        structures.ready = ready
        bot.structures = MagicMock(return_value=structures)

        a = _make_worker(
            1, Point2((3.0, 3.0)), is_gathering=True, orders=[MagicMock()], order_target=55
        )
        b = _make_worker(
            2, Point2((3.1, 3.0)), is_gathering=True, orders=[MagicMock()], order_target=55
        )
        mineral_drone = _make_worker(
            4, Point2((5.0, 0.0)), is_gathering=True, orders=[MagicMock()], order_target=10
        )
        bot.workers = [a, b, mineral_drone]

        ctrl = SpeedMiningController()
        ctrl._gas_workers = {1, 2, 3}
        # Past the old grace window — previously this dropped tag 3 and recruited 4.
        for _ in range(SpeedMiningController._GAS_MISSING_GRACE_STEPS + 2):
            await ctrl.step(bot, {1, 2, 4})

        assert ctrl._gas_workers == {1, 2, 3}
        assert 4 not in ctrl._gas_workers
        assert ctrl._gas_missing_steps.get(3, 0) >= SpeedMiningController._GAS_MISSING_GRACE_STEPS
        assert not mineral_drone.gather.called or (
            mineral_drone.gather.call_args[0][0] is not extractor
        )

    asyncio.run(_run())


def test_sticky_gas_expires_missing_only_when_extractor_has_vacancy():
    """Dead / truly gone drone: assigned drops → sticky tag may expire → recruit."""

    async def _run():
        bot = MagicMock()
        hatch = Point2((0.0, 0.0))
        bot._mine_anchor_pos = hatch
        bot._gas_worker_quota = 3
        bot.townhalls = MagicMock()
        bot.townhalls.exists = True
        th = MagicMock()
        th.tag = 99
        th.position = hatch
        bot.townhalls.first = th
        bot.townhalls.closest_to = MagicMock(return_value=th)
        bot.do = MagicMock()
        bot.vespene_geyser = []

        mineral = _make_mineral(10, Point2((5.0, 0.0)))
        bot.mineral_field = [mineral]

        extractor = MagicMock()
        extractor.tag = 55
        extractor.position = Point2((3.0, 3.0))
        extractor.assigned_harvesters = 2
        ready = MagicMock()
        ready.exists = True
        ready.__iter__ = lambda self: iter([extractor])
        structures = MagicMock()
        structures.ready = ready
        bot.structures = MagicMock(return_value=structures)

        a = _make_worker(
            1, Point2((3.0, 3.0)), is_gathering=True, orders=[MagicMock()], order_target=55
        )
        b = _make_worker(
            2, Point2((3.1, 3.0)), is_gathering=True, orders=[MagicMock()], order_target=55
        )
        mineral_drone = _make_worker(
            4, Point2((5.0, 0.0)), is_gathering=True, orders=[MagicMock()], order_target=10
        )
        bot.workers = [a, b, mineral_drone]

        ctrl = SpeedMiningController()
        ctrl._gas_workers = {1, 2, 3}
        for _ in range(SpeedMiningController._GAS_MISSING_GRACE_STEPS):
            await ctrl.step(bot, {1, 2, 4})

        assert 3 not in ctrl._gas_workers
        assert 4 in ctrl._gas_workers
        assert len(ctrl._gas_workers) == 3

    asyncio.run(_run())


def _make_townhall(tag: int, pos: Point2, *, is_ready: bool = True):
    th = MagicMock()
    th.tag = tag
    th.position = pos
    th.is_ready = is_ready
    th.build_progress = 1.0 if is_ready else 0.4
    th.distance_to = lambda p, _pos=pos: (
        (_pos.x - (getattr(p, "position", p).x)) ** 2
        + (_pos.y - (getattr(p, "position", p).y)) ** 2
    ) ** 0.5
    return th


def test_long_distance_prefers_minerals_closest_to_any_base():
    """E2 LD: pick the expo line nearest a Hatch, not nearest the surplus drone."""

    async def _run():
        main = Point2((0.0, 0.0))
        th_main = _make_townhall(100, main)

        bot = MagicMock()
        bot._mine_anchor_pos = main
        bot._allow_long_distance_mining = True
        bot._gas_worker_quota = 0
        bot.townhalls = [th_main]
        bot.structures = MagicMock(return_value=MagicMock(ready=MagicMock(exists=False)))
        bot.vespene_geyser = []
        bot.do = MagicMock()

        # Full local line (16 seats) so surplus must LD.
        local = [
            _make_mineral(10 + i, Point2((5.0 + 0.4 * i, 0.0))) for i in range(8)
        ]
        for m in local:
            m.mineral_contents = 1500
        # Far third (closer to worker spawn) vs nearer natural (closer to main).
        far_third = _make_mineral(90, Point2((120.0, 0.0)))
        far_third.mineral_contents = 1500
        near_natural = _make_mineral(80, Point2((40.0, 0.0)))
        near_natural.mineral_contents = 1500
        bot.mineral_field = local + [far_third, near_natural]

        # 16 on main + 2 surplus standing near the far third.
        workers = [
            _make_worker(i, Point2((2.0 + 0.05 * i, 0.0)), is_idle=True)
            for i in range(1, 17)
        ]
        surplus = [
            _make_worker(100, Point2((115.0, 0.0)), is_idle=True),
            _make_worker(101, Point2((116.0, 0.0)), is_idle=True),
        ]
        bot.workers = workers + surplus

        ctrl = SpeedMiningController()
        await ctrl.step(bot, {int(w.tag) for w in bot.workers})

        assert ctrl._worker_to_patch[100] == 80
        assert ctrl._worker_to_patch[101] == 80
        assert 90 not in ctrl._worker_to_patch.values()

    asyncio.run(_run())


def test_long_distance_workers_use_plain_gather_not_speed_boost():
    """E2 LD: surplus on distant patches must gather, not boost-jitter."""

    async def _run():
        main = Point2((0.0, 0.0))
        th_main = _make_townhall(100, main)

        bot = MagicMock()
        bot._mine_anchor_pos = main
        bot._allow_long_distance_mining = True
        bot._gas_worker_quota = 0
        bot.townhalls = [th_main]
        bot.structures = MagicMock(return_value=MagicMock(ready=MagicMock(exists=False)))
        bot.vespene_geyser = []
        bot.do = MagicMock()

        # One local patch → 2 seats; rest must LD.
        local = _make_mineral(10, Point2((5.0, 0.0)))
        local.mineral_contents = 1500
        distant = _make_mineral(80, Point2((90.0, 0.0)))
        distant.mineral_contents = 1500
        bot.mineral_field = [local, distant]

        workers = [
            _make_worker(i, Point2((2.0 + 0.05 * i, 0.0)), is_idle=True)
            for i in range(1, 5)
        ]
        bot.workers = workers

        ctrl = SpeedMiningController()
        await ctrl.step(bot, {int(w.tag) for w in workers})

        assert ctrl._worker_to_patch[3] == 80 or ctrl._worker_to_patch[4] == 80
        # Distant drones: gather only — no move() boost orders.
        ld_tags = {
            wtag for wtag, mtag in ctrl._worker_to_patch.items() if mtag == 80
        }
        assert ld_tags
        for w in workers:
            if int(w.tag) not in ld_tags:
                continue
            w.move.assert_not_called()
            w.gather.assert_called()

    asyncio.run(_run())


def test_unfinished_natural_does_not_steal_drones_while_main_underfilled():
    """
    E2: a still-building Hatch is not a local mining base.

    After roach-transition expand, unfinished naturals used to enter
    ``_iter_townhalls`` so their patches counted as local seats. With ~12
    drones that spread miners onto the morphing expo (~10 left on main) where
    they wait for the Hatch instead of saturating the ready main line.
    """

    async def _run():
        main = Point2((0.0, 0.0))
        natural = Point2((40.0, 0.0))
        th_main = _make_townhall(100, main, is_ready=True)
        th_nat = _make_townhall(101, natural, is_ready=False)

        bot = MagicMock()
        bot._mine_anchor_pos = main
        bot._allow_long_distance_mining = True
        bot._gas_worker_quota = 0
        bot.townhalls = [th_main, th_nat]
        bot.structures = MagicMock(return_value=MagicMock(ready=MagicMock(exists=False)))
        bot.vespene_geyser = []
        bot.do = MagicMock()

        main_mins = [
            _make_mineral(10 + i, Point2((5.0 + 0.5 * i, 0.0))) for i in range(8)
        ]
        nat_mins = [
            _make_mineral(50 + i, Point2((45.0 + 0.5 * i, 0.0))) for i in range(8)
        ]
        for m in main_mins + nat_mins:
            m.mineral_contents = 1500
        bot.mineral_field = main_mins + nat_mins

        workers = [
            _make_worker(i, Point2((2.0 + 0.05 * i, 0.0)), is_idle=True)
            for i in range(1, 13)  # 12 < 16 main seats
        ]
        bot.workers = workers

        ctrl = SpeedMiningController()
        await ctrl.step(bot, {int(w.tag) for w in workers})

        main_tags = {int(m.tag) for m in main_mins}
        nat_tags = {int(m.tag) for m in nat_mins}
        on_main = sum(
            1 for mtag in ctrl._worker_to_patch.values() if mtag in main_tags
        )
        on_nat = sum(
            1 for mtag in ctrl._worker_to_patch.values() if mtag in nat_tags
        )
        assert on_main == 12
        assert on_nat == 0

    asyncio.run(_run())


def test_one_base_underfilled_does_not_park_drones_at_hatch():
    """
    E2: open local seats must gather — never rally idle drones to the Hatch.

    Late-assign used to ``move(open_townhall)`` whenever seats were still open
    (inverted full-line park). On 1-base that left the mineral line starved
    while drones stood on the Hatch.
    """

    async def _run():
        main = Point2((0.0, 0.0))
        th_main = _make_townhall(100, main)

        bot = MagicMock()
        bot._mine_anchor_pos = main
        bot._allow_long_distance_mining = True  # minerals < Hatch bank
        bot._gas_worker_quota = 0
        bot.townhalls = [th_main]
        bot.structures = MagicMock(return_value=MagicMock(ready=MagicMock(exists=False)))
        bot.vespene_geyser = []
        bot.do = MagicMock()

        local = [
            _make_mineral(10 + i, Point2((5.0 + 0.5 * i, 0.0))) for i in range(8)
        ]
        for m in local:
            m.mineral_contents = 1500
        # Distant expo present — must not steal drones while main has seats.
        distant = [
            _make_mineral(80 + i, Point2((90.0 + 0.5 * i, 0.0))) for i in range(8)
        ]
        for m in distant:
            m.mineral_contents = 1500
        bot.mineral_field = local + distant

        workers = [
            _make_worker(i, Point2((2.0 + 0.05 * i, 0.0)), is_idle=True)
            for i in range(1, 13)  # 12 < 16 seats
        ]
        bot.workers = workers

        ctrl = SpeedMiningController()
        await ctrl.step(bot, {int(w.tag) for w in workers})

        local_tags = {int(m.tag) for m in local}
        on_local = sum(
            1 for mtag in ctrl._worker_to_patch.values() if mtag in local_tags
        )
        assert on_local == 12
        for w in workers:
            assert int(w.tag) in ctrl._worker_to_patch
            for call in w.move.call_args_list:
                dest = call[0][0] if call[0] else None
                if isinstance(dest, Point2):
                    assert float(dest.distance_to(main)) > 1.0, (
                        f"worker {w.tag} parked at hatch {dest}"
                    )

    asyncio.run(_run())


def test_long_distance_reclaimed_when_local_seats_reopen():
    """
    E2: sticky LD must come home when the main is under 2/field.

    Builders / gas / flee used to leave distant sticky intact while the main
    sat at ~9 miners with open seats — reclaim before re-assign.
    """

    async def _run():
        main = Point2((0.0, 0.0))
        th_main = _make_townhall(100, main)

        bot = MagicMock()
        bot._mine_anchor_pos = main
        bot._allow_long_distance_mining = True
        bot._gas_worker_quota = 0
        bot.townhalls = [th_main]
        bot.structures = MagicMock(return_value=MagicMock(ready=MagicMock(exists=False)))
        bot.vespene_geyser = []
        bot.do = MagicMock()

        local = [
            _make_mineral(10 + i, Point2((5.0 + 0.5 * i, 0.0))) for i in range(8)
        ]
        for m in local:
            m.mineral_contents = 1500
        distant = [
            _make_mineral(80 + i, Point2((90.0 + 0.5 * i, 0.0))) for i in range(8)
        ]
        for m in distant:
            m.mineral_contents = 1500
        bot.mineral_field = local + distant

        # 9 mineral drones — under local capacity (16). Plus 8 "builders" that
        # must not inflate seat pressure into keeping LD sticky.
        mineral_workers = [
            _make_worker(i, Point2((2.0 + 0.05 * i, 0.0)), is_idle=True)
            for i in range(1, 10)
        ]
        builders = []
        for i in range(20, 28):
            b = _make_worker(i, Point2((1.0, 1.0)), is_idle=False)
            b.is_constructing = True
            builders.append(b)
        bot.workers = mineral_workers + builders

        ctrl = SpeedMiningController()
        # Poison sticky: 4 on main, 5 on a far expo — simulate post-builder drain.
        for w, m in zip(mineral_workers[:4], local[:4]):
            ctrl._worker_to_patch[int(w.tag)] = int(m.tag)
            ctrl._patch_to_workers.setdefault(int(m.tag), set()).add(int(w.tag))
        for w, m in zip(mineral_workers[4:], distant[:5]):
            ctrl._worker_to_patch[int(w.tag)] = int(m.tag)
            ctrl._patch_to_workers.setdefault(int(m.tag), set()).add(int(w.tag))

        await ctrl.step(bot, {int(w.tag) for w in mineral_workers})

        local_tags = {int(m.tag) for m in local}
        distant_tags = {int(m.tag) for m in distant}
        on_distant = sum(
            1 for mtag in ctrl._worker_to_patch.values() if mtag in distant_tags
        )
        on_local = sum(
            1 for mtag in ctrl._worker_to_patch.values() if mtag in local_tags
        )
        assert on_distant == 0
        assert on_local == 9

    asyncio.run(_run())


def test_speed_mining_gas_pulloff_stays_on_main_when_seats_open():
    """
    Metabolic Boost bank (quota 0) must not send drones to a future third.

    Early minerals < 300 used to allow LD in the assign pool even while the
    main still had open 2/field seats → jitter on empty expo patches.
    """

    async def _run():
        main = Point2((0.0, 0.0))
        th_main = _make_townhall(100, main)

        bot = MagicMock()
        bot._mine_anchor_pos = main
        bot._allow_long_distance_mining = True  # minerals < Hatch cost
        bot._gas_worker_quota = 0
        bot.townhalls = [th_main]
        bot.structures = MagicMock(return_value=MagicMock(ready=MagicMock(exists=False)))
        bot.vespene_geyser = []
        bot.do = MagicMock()

        local = [
            _make_mineral(10 + i, Point2((5.0 + 0.5 * i, 0.0))) for i in range(8)
        ]
        for m in local:
            m.mineral_contents = 1500
        # Future third — must not receive drones while main has seats.
        third = [
            _make_mineral(80 + i, Point2((90.0 + 0.5 * i, 0.0))) for i in range(8)
        ]
        for m in third:
            m.mineral_contents = 1500
        bot.mineral_field = local + third

        workers = [
            _make_worker(i, Point2((2.0 + 0.05 * i, 0.0)), is_idle=True)
            for i in range(1, 13)
        ]
        bot.workers = workers

        ctrl = SpeedMiningController()
        await ctrl.step(bot, {int(w.tag) for w in workers})

        local_tags = {int(m.tag) for m in local}
        third_tags = {int(m.tag) for m in third}
        on_third = sum(
            1 for mtag in ctrl._worker_to_patch.values() if mtag in third_tags
        )
        on_local = sum(
            1 for mtag in ctrl._worker_to_patch.values() if mtag in local_tags
        )
        assert on_third == 0
        assert on_local == 12

    asyncio.run(_run())


def test_speed_mining_partial_line_caps_at_two_per_patch_and_long_distance():
    """E2: 5 local patches → 10 seats; surplus goes LD, never stacks 40 on 5."""

    async def _run():
        main = Point2((0.0, 0.0))
        th_main = _make_townhall(100, main)

        bot = MagicMock()
        bot._mine_anchor_pos = main
        bot._allow_long_distance_mining = True
        bot.townhalls = [th_main]
        bot.structures = MagicMock(return_value=MagicMock(ready=MagicMock(exists=False)))
        bot.vespene_geyser = []
        bot.do = MagicMock()

        local = [_make_mineral(10 + i, Point2((5.0 + 0.5 * i, 0.0))) for i in range(5)]
        for m in local:
            m.mineral_contents = 1500
        distant = [
            _make_mineral(50 + i, Point2((80.0 + 0.5 * i, 0.0))) for i in range(8)
        ]
        for m in distant:
            m.mineral_contents = 1500
        bot.mineral_field = local + distant

        workers = [
            _make_worker(i, Point2((1.0 + 0.02 * i, 0.0)), is_idle=True)
            for i in range(1, 41)
        ]
        bot.workers = workers

        ctrl = SpeedMiningController()
        await ctrl.step(bot, {int(w.tag) for w in workers})

        local_tags = {int(m.tag) for m in local}
        distant_tags = {int(m.tag) for m in distant}
        on_local = sum(
            1 for mtag in ctrl._worker_to_patch.values() if mtag in local_tags
        )
        on_distant = sum(
            1 for mtag in ctrl._worker_to_patch.values() if mtag in distant_tags
        )
        assert on_local == 10  # 5 patches × 2
        assert on_distant == 16  # 8 × 2
        assert on_local + on_distant == 26
        for mtag in local_tags:
            assert len(ctrl._patch_to_workers.get(mtag, ())) <= 2

    asyncio.run(_run())


def test_speed_mining_single_patch_base_does_not_stack_ten():
    """E2: one remaining local patch seats 2; extras go long-distance."""

    async def _run():
        main = Point2((0.0, 0.0))
        th_main = _make_townhall(100, main)

        bot = MagicMock()
        bot._mine_anchor_pos = main
        bot._allow_long_distance_mining = True
        bot.townhalls = [th_main]
        bot.structures = MagicMock(return_value=MagicMock(ready=MagicMock(exists=False)))
        bot.vespene_geyser = []
        bot.do = MagicMock()

        local = _make_mineral(10, Point2((5.0, 0.0)))
        local.mineral_contents = 400
        distant = [
            _make_mineral(50 + i, Point2((70.0 + i, 0.0))) for i in range(4)
        ]
        for m in distant:
            m.mineral_contents = 1500
        bot.mineral_field = [local] + distant

        workers = [
            _make_worker(i, Point2((1.0 + 0.05 * i, 0.0)), is_idle=True)
            for i in range(1, 11)
        ]
        bot.workers = workers

        ctrl = SpeedMiningController()
        await ctrl.step(bot, {int(w.tag) for w in workers})

        assert len(ctrl._patch_to_workers.get(10, ())) == 2
        on_distant = sum(
            1 for mtag in ctrl._worker_to_patch.values() if mtag != 10
        )
        assert on_distant == 8

    asyncio.run(_run())


def test_speed_mining_spreads_drones_across_bases_cap_16():
    """Main saturated at 16 → surplus mineral drones go to the natural."""

    async def _run():
        main = Point2((0.0, 0.0))
        natural = Point2((40.0, 0.0))
        th_main = _make_townhall(100, main)
        th_nat = _make_townhall(101, natural)

        bot = MagicMock()
        bot._mine_anchor_pos = main
        bot.townhalls = [th_main, th_nat]
        bot.structures = MagicMock(return_value=MagicMock(ready=MagicMock(exists=False)))
        bot.vespene_geyser = []
        bot.do = MagicMock()

        # 8 patches at main, 8 at natural — room for 16 each.
        main_mins = [_make_mineral(10 + i, Point2((5.0 + 0.5 * i, 0.0))) for i in range(8)]
        nat_mins = [_make_mineral(30 + i, Point2((45.0 + 0.5 * i, 0.0))) for i in range(8)]
        bot.mineral_field = main_mins + nat_mins

        workers = [
            _make_worker(i, Point2((1.0 + 0.05 * i, 0.0)), is_idle=True)
            for i in range(1, 25)
        ]
        bot.workers = workers

        ctrl = SpeedMiningController()
        await ctrl.step(bot, {int(w.tag) for w in workers})

        main_tags = {int(m.tag) for m in main_mins}
        nat_tags = {int(m.tag) for m in nat_mins}
        on_main = sum(1 for mtag in ctrl._worker_to_patch.values() if mtag in main_tags)
        on_nat = sum(1 for mtag in ctrl._worker_to_patch.values() if mtag in nat_tags)
        assert on_main == 16
        assert on_nat == 8
        assert on_main + on_nat == 24

    asyncio.run(_run())


def test_speed_mining_leaves_depleted_main_for_natural():
    """Empty main patches are dropped; drones reassign to a live natural line."""

    async def _run():
        main = Point2((0.0, 0.0))
        natural = Point2((40.0, 0.0))
        th_main = _make_townhall(100, main)
        th_nat = _make_townhall(101, natural)

        bot = MagicMock()
        bot._mine_anchor_pos = main
        bot.townhalls = [th_main, th_nat]
        bot.structures = MagicMock(return_value=MagicMock(ready=MagicMock(exists=False)))
        bot.vespene_geyser = []
        bot.do = MagicMock()

        dead = _make_mineral(10, Point2((5.0, 0.0)))
        dead.mineral_contents = 0
        live = _make_mineral(30, Point2((45.0, 0.0)))
        live.mineral_contents = 1500
        bot.mineral_field = [dead, live]

        workers = [
            _make_worker(1, Point2((2.0, 0.0)), is_idle=True),
            _make_worker(2, Point2((2.5, 0.0)), is_idle=True),
        ]
        bot.workers = workers

        ctrl = SpeedMiningController()
        # Pretend they were sticky on the depleted main patch.
        ctrl._worker_to_patch = {1: 10, 2: 10}
        ctrl._patch_to_workers = {10: {1, 2}}
        await ctrl.step(bot, {1, 2})

        assert ctrl._worker_to_patch[1] == 30
        assert ctrl._worker_to_patch[2] == 30
        assert 10 not in ctrl._patch_to_workers

    asyncio.run(_run())


def test_speed_mining_reissues_gather_when_sticky_moves_off_main():
    """Surplus drones with a 2-order main queue must be yanked to the natural."""

    async def _run():
        main = Point2((0.0, 0.0))
        natural = Point2((40.0, 0.0))
        th_main = _make_townhall(100, main)
        th_nat = _make_townhall(101, natural)

        bot = MagicMock()
        bot._mine_anchor_pos = main
        bot.townhalls = [th_main, th_nat]
        bot.structures = MagicMock(return_value=MagicMock(ready=MagicMock(exists=False)))
        bot.vespene_geyser = []
        bot.do = MagicMock()

        main_mins = [_make_mineral(10 + i, Point2((5.0 + 0.5 * i, 0.0))) for i in range(8)]
        nat_mins = [_make_mineral(30 + i, Point2((45.0 + 0.5 * i, 0.0))) for i in range(8)]
        bot.mineral_field = main_mins + nat_mins

        workers = []
        for i in range(1, 21):
            # Simulate speed-mining queue stuck on a main patch.
            main_patch = main_mins[(i - 1) % 8]
            order = MagicMock()
            order.target = main_patch.tag
            w = _make_worker(
                i,
                Point2((2.0 + 0.05 * i, 0.0)),
                is_idle=False,
                is_gathering=True,
                orders=[order, order],
                order_target=main_patch.tag,
            )
            workers.append(w)
        bot.workers = workers

        ctrl = SpeedMiningController()
        # All 20 sticky on main (over the 16 cap) before the natural existed.
        for i, w in enumerate(workers):
            mtag = int(main_mins[i % 8].tag)
            ctrl._worker_to_patch[int(w.tag)] = mtag
            ctrl._patch_to_workers.setdefault(mtag, set()).add(int(w.tag))

        await ctrl.step(bot, {int(w.tag) for w in workers})

        main_tags = {int(m.tag) for m in main_mins}
        nat_tags = {int(m.tag) for m in nat_mins}
        on_main = sum(1 for mtag in ctrl._worker_to_patch.values() if mtag in main_tags)
        on_nat = sum(1 for mtag in ctrl._worker_to_patch.values() if mtag in nat_tags)
        assert on_main == 16
        assert on_nat == 4

        # At least one surplus drone must receive a new gather/move (not keep
        # the old 2-order main queue silently).
        redirected = 0
        for w in workers:
            mtag = ctrl._worker_to_patch.get(int(w.tag))
            if mtag in nat_tags and bot.do.called:
                redirected += 1
        assert redirected >= 1
        # Specific: a worker remapped to natural must have been ordered.
        nat_workers = [
            w for w in workers if ctrl._worker_to_patch.get(int(w.tag)) in nat_tags
        ]
        assert nat_workers
        assert any(w.move.called or w.gather.called for w in nat_workers) or bot.do.called

    asyncio.run(_run())


def test_ready_extractors_includes_natural_base():
    """Gas at the natural must be mined after expand (not spawn-only)."""
    bot = MagicMock()
    main = Point2((0.0, 0.0))
    natural = Point2((40.0, 0.0))
    th_main = MagicMock()
    th_main.position = main
    th_main.tag = 1
    th_nat = MagicMock()
    th_nat.position = natural
    th_nat.tag = 2
    bot.townhalls = [th_main, th_nat]
    bot._spawn_hatchery_pos = main
    bot._mine_anchor_pos = main

    ext_main = MagicMock()
    ext_main.position = Point2((5.0, 0.0))
    ext_main.tag = 10
    ext_nat = MagicMock()
    ext_nat.position = Point2((45.0, 0.0))
    ext_nat.tag = 11
    structures = MagicMock()
    structures.ready = [ext_main, ext_nat]
    structures.exists = True
    bot.structures = MagicMock(return_value=structures)

    got = SpeedMiningController._ready_extractors(bot)
    assert ext_main in got
    assert ext_nat in got


def test_speed_mining_clears_ghost_sticky_when_nobody_on_gas():
    """Sticky tags for dead/missing drones must not block recruit forever."""

    async def _run():
        bot = MagicMock()
        hatch = Point2((0.0, 0.0))
        bot._mine_anchor_pos = hatch
        bot._gas_worker_quota = 3
        bot.townhalls = MagicMock()
        bot.townhalls.exists = True
        th = MagicMock()
        th.tag = 99
        th.position = hatch
        bot.townhalls.first = th
        bot.townhalls.closest_to = MagicMock(return_value=th)
        bot.do = MagicMock()
        bot.vespene_geyser = []

        mineral = _make_mineral(10, Point2((5.0, 0.0)))
        bot.mineral_field = [mineral]

        extractor = MagicMock()
        extractor.tag = 55
        extractor.position = Point2((3.0, 3.0))
        extractor.assigned_harvesters = 3  # stale
        ready = MagicMock()
        ready.exists = True
        ready.__iter__ = lambda self: iter([extractor])
        structures = MagicMock()
        structures.ready = ready
        bot.structures = MagicMock(return_value=structures)

        # Live workers are all on minerals; sticky points at dead tags 101-103.
        workers = [
            _make_worker(
                i + 1,
                Point2((1.0 + 0.1 * i, 0.0)),
                is_idle=False,
                is_gathering=True,
                is_carrying_minerals=False,
                orders=[MagicMock()],
                order_target=10,
            )
            for i in range(4)
        ]
        bot.workers = workers

        ctrl = SpeedMiningController()
        ctrl._gas_workers = {101, 102, 103}
        for t in (101, 102, 103):
            ctrl._gas_missing_steps[t] = SpeedMiningController._GAS_MISSING_GRACE_STEPS

        await ctrl.step(bot, {1, 2, 3, 4})

        assert 101 not in ctrl._gas_workers
        assert len(ctrl._gas_workers) == 3
        assert ctrl._gas_workers.issubset({1, 2, 3, 4})

    asyncio.run(_run())


def test_speed_mining_recruits_when_assigned_stale_and_sticky_empty():
    """
    After quota-0 / flee, SC2 can keep assigned_harvesters>0 while nobody is
    on gas. Recruit must restart (iter3: flat 22g/76g banks for minutes).
    """

    async def _run():
        bot = MagicMock()
        hatch = Point2((0.0, 0.0))
        bot._mine_anchor_pos = hatch
        bot._gas_worker_quota = 3
        bot.townhalls = MagicMock()
        bot.townhalls.exists = True
        th = MagicMock()
        th.tag = 99
        th.position = hatch
        bot.townhalls.first = th
        bot.townhalls.closest_to = MagicMock(return_value=th)
        bot.do = MagicMock()
        bot.vespene_geyser = []

        mineral = _make_mineral(10, Point2((5.0, 0.0)))
        bot.mineral_field = [mineral]

        extractor = MagicMock()
        extractor.tag = 55
        extractor.position = Point2((3.0, 3.0))
        # Stale: reports 3 assigned, but no worker is actually on gas.
        extractor.assigned_harvesters = 3
        ready = MagicMock()
        ready.exists = True
        ready.__iter__ = lambda self: iter([extractor])
        structures = MagicMock()
        structures.ready = ready
        bot.structures = MagicMock(return_value=structures)

        workers = []
        for i in range(4):
            w = _make_worker(
                i + 1,
                Point2((1.0 + 0.1 * i, 0.0)),
                is_idle=False,
                is_gathering=True,
                is_carrying_minerals=True,
                orders=[MagicMock()],
                order_target=10,
            )
            workers.append(w)
        bot.workers = workers

        ctrl = SpeedMiningController()
        for w in workers:
            ctrl._worker_to_patch[int(w.tag)] = 10
            ctrl._patch_to_workers.setdefault(10, set()).add(int(w.tag))

        await ctrl.step(bot, {1, 2, 3, 4})

        assert len(ctrl._gas_workers) == 3
        gas_gathers = [
            w
            for w in workers
            if w.gather.called and w.gather.call_args[0][0] is extractor
        ]
        assert len(gas_gathers) == 3

    asyncio.run(_run())


def test_executor_owns_gas_does_not_steal_forced_gather():
    """Under-quota non-sticky gas drones stay (force-gas sticky sync).

    Iter3–14: SpeedMining redirected every force-gas gather onto minerals →
    flat ~22g. Only steal non-sticky when assigned already exceeds quota (4th).
    """

    async def _run():
        bot = MagicMock()
        hatch = Point2((0.0, 0.0))
        bot._mine_anchor_pos = hatch
        bot._gas_worker_quota = 3
        bot._executor_owns_gas = True
        bot.townhalls = MagicMock()
        bot.townhalls.exists = True
        th = MagicMock()
        th.tag = 99
        th.position = hatch
        bot.townhalls.first = th
        bot.townhalls.closest_to = MagicMock(return_value=th)
        bot.do = MagicMock()
        bot.vespene_geyser = []
        bot.enemy_units = []
        bot.enemy_structures = []

        mineral = _make_mineral(10, Point2((5.0, 0.0)))
        bot.mineral_field = [mineral]

        extractor = MagicMock()
        extractor.tag = 55
        extractor.position = Point2((3.0, 3.0))
        extractor.assigned_harvesters = 2  # under quota — do not steal
        ready = MagicMock()
        ready.exists = True
        ready.__iter__ = lambda self: iter([extractor])
        structures = MagicMock()
        structures.ready = ready
        bot.structures = MagicMock(return_value=structures)

        # Forced onto gas last frame but not yet in sticky.
        gas_drone = _make_worker(
            1,
            Point2((2.5, 2.5)),
            is_idle=False,
            is_gathering=True,
            orders=[MagicMock()],
            order_target=55,
        )
        mineral_drone = _make_worker(
            2,
            Point2((4.0, 0.0)),
            is_idle=False,
            is_gathering=True,
            orders=[MagicMock()],
            order_target=10,
        )
        bot.workers = [gas_drone, mineral_drone]

        ctrl = SpeedMiningController()
        ctrl._worker_to_patch[2] = 10
        ctrl._patch_to_workers.setdefault(10, set()).add(2)

        await ctrl.step(bot, {1, 2})

        # Must NOT redirect the under-quota forced gas drone onto minerals.
        assert gas_drone.gather.call_count == 0
        mineral_gathers = [
            c
            for c in bot.do.call_args_list
            if c.args and c.args[0] == gas_drone.gather.return_value
        ]
        assert mineral_gathers == []

    asyncio.run(_run())


def test_executor_owns_gas_steals_nonsicky_fourth_when_over_quota():
    """G3: non-sticky 4th on gas must be yanked when assigned > quota."""

    async def _run():
        bot = MagicMock()
        hatch = Point2((0.0, 0.0))
        bot._mine_anchor_pos = hatch
        bot._gas_worker_quota = 3
        bot._executor_owns_gas = True
        bot.townhalls = MagicMock()
        bot.townhalls.exists = True
        th = MagicMock()
        th.tag = 99
        th.position = hatch
        bot.townhalls.first = th
        bot.townhalls.closest_to = MagicMock(return_value=th)
        bot.do = MagicMock()
        bot.vespene_geyser = []
        bot.enemy_units = []
        bot.enemy_structures = []

        mineral = _make_mineral(10, Point2((5.0, 0.0)))
        bot.mineral_field = [mineral]

        extractor = MagicMock()
        extractor.tag = 55
        extractor.position = Point2((3.0, 3.0))
        extractor.assigned_harvesters = 4
        ready = MagicMock()
        ready.exists = True
        ready.__iter__ = lambda self: iter([extractor])
        structures = MagicMock()
        structures.ready = ready
        bot.structures = MagicMock(return_value=structures)

        sticky = [
            _make_worker(
                i,
                Point2((3.0, 3.0)),
                is_idle=False,
                is_gathering=True,
                orders=[MagicMock()],
                order_target=55,
            )
            for i in (1, 2, 3)
        ]
        fourth = _make_worker(
            4,
            Point2((2.8, 2.8)),
            is_idle=False,
            is_gathering=True,
            orders=[MagicMock()],
            order_target=55,
        )
        bot.workers = sticky + [fourth]

        ctrl = SpeedMiningController()
        ctrl._gas_workers = {1, 2, 3}
        await ctrl.step(bot, {1, 2, 3, 4})

        # Fourth (non-sticky) redirected to minerals; sticky left alone.
        assert fourth.gather.called
        assert fourth.gather.call_args[0][0] is mineral
        for w in sticky:
            assert not (
                w.gather.called and w.gather.call_args[0][0] is mineral
            )

    asyncio.run(_run())


def test_executor_owns_gas_skips_inter_extractor_rebalance():
    """Sticky gas drones must not be gather()'d onto the other geyser."""

    async def _run():
        bot = MagicMock()
        hatch = Point2((0.0, 0.0))
        bot._mine_anchor_pos = hatch
        bot._gas_worker_quota = 6
        bot._executor_owns_gas = True
        bot.townhalls = MagicMock()
        bot.townhalls.exists = True
        th = MagicMock()
        th.tag = 99
        th.position = hatch
        bot.townhalls.first = th
        bot.townhalls.closest_to = MagicMock(return_value=th)
        bot.do = MagicMock()
        bot.vespene_geyser = []
        bot.enemy_units = []
        bot.enemy_structures = []

        mineral = _make_mineral(10, Point2((5.0, 0.0)))
        bot.mineral_field = [mineral]

        e1 = MagicMock()
        e1.tag = 55
        e1.position = Point2((3.0, 3.0))
        e1.assigned_harvesters = 4  # stale overfull
        e2 = MagicMock()
        e2.tag = 56
        e2.position = Point2((6.0, 3.0))
        e2.assigned_harvesters = 0
        ready = MagicMock()
        ready.exists = True
        ready.__iter__ = lambda self: iter([e1, e2])
        structures = MagicMock()
        structures.ready = ready
        bot.structures = MagicMock(return_value=structures)

        # Four sticky drones already targeting e1 — must NOT be moved to e2.
        drones = []
        for i in range(1, 5):
            w = _make_worker(
                i,
                Point2((3.0, 3.0)),
                is_idle=False,
                is_gathering=True,
                orders=[MagicMock()],
                order_target=55,
            )
            drones.append(w)
        bot.workers = drones

        ctrl = SpeedMiningController()
        ctrl._gas_workers = {1, 2, 3, 4}
        await ctrl.step(bot, {1, 2, 3, 4})

        for w in drones:
            w.gather.assert_not_called()
        bot.do.assert_not_called()

    asyncio.run(_run())


def test_executor_owns_gas_skips_evacuate_for_on_gas_drones():
    """On-gas drones must not flee when executor owns saturation."""

    async def _run():
        bot = MagicMock()
        hatch = Point2((0.0, 0.0))
        bot._mine_anchor_pos = hatch
        bot._gas_worker_quota = 3
        bot._executor_owns_gas = True
        bot.townhalls = MagicMock()
        bot.townhalls.exists = True
        th = MagicMock()
        th.tag = 99
        th.position = hatch
        bot.townhalls.first = th
        bot.townhalls.closest_to = MagicMock(return_value=th)
        bot.do = MagicMock()
        bot.vespene_geyser = []

        mineral = _make_mineral(10, Point2((5.0, 0.0)))
        bot.mineral_field = [mineral]

        extractor = MagicMock()
        extractor.tag = 55
        extractor.position = Point2((1.0, 1.0))
        extractor.assigned_harvesters = 1
        ready = MagicMock()
        ready.exists = True
        ready.__iter__ = lambda self: iter([extractor])
        structures = MagicMock()
        structures.ready = ready
        bot.structures = MagicMock(return_value=structures)

        enemy = MagicMock()
        enemy.position = Point2((1.5, 1.5))  # on top of gas drone
        enemy.can_attack_ground = True
        enemy.type_id = MagicMock(name="MARINE")
        bot.enemy_units = [enemy]
        bot.enemy_structures = []

        gas_drone = _make_worker(
            1,
            Point2((1.0, 1.0)),
            is_idle=False,
            is_gathering=True,
            orders=[MagicMock()],
            order_target=55,
        )
        gas_drone.move = MagicMock(return_value="flee-1")
        bot.workers = [gas_drone]

        ctrl = SpeedMiningController()
        ctrl._gas_workers = {1}

        await ctrl.step(bot, {1})

        assert 1 in ctrl._gas_workers
        gas_drone.move.assert_not_called()

    asyncio.run(_run())

