"""Combat status goes to in-game chat, not console spam."""

from unittest.mock import AsyncMock

import pytest
from sc2.position import Point2

from src.agent.commands import Command, CommandType
from src.teacher.army_planner import ArmyIntent, ArmyMode
from src.teacher.bot import TeacherBot, format_combat_status_chat
from src.teacher.kernel import TeacherStepResult


def _defend_result() -> TeacherStepResult:
    return TeacherStepResult(
        strategy="ling_rush",
        switched_to=None,
        macro=None,
        standing=[
            Command(
                command_type=CommandType.DEFEND,
                target_pos=Point2((130.0, 26.0)),
                detachment_size=2,
                rest_forward=True,
            )
        ],
        macro_gap=None,
        army_intent=ArmyIntent(
            mode=ArmyMode.DEFEND,
            target_pos=Point2((130.0, 26.0)),
            engage_army=False,
            reason="ling_runby_split",
            detachment_size=2,
            rest_forward=True,
        ),
    )


def test_format_combat_status_chat_attack():
    result = TeacherStepResult(
        strategy="ling_rush",
        switched_to=None,
        macro=None,
        standing=[
            Command(
                command_type=CommandType.ATTACK,
                target_pos=Point2((130.0, 26.0)),
                force_forward=True,
            )
        ],
        macro_gap=None,
        army_intent=ArmyIntent(
            mode=ArmyMode.PUSH_MAIN,
            target_pos=Point2((130.0, 26.0)),
            engage_army=True,
            reason="ling_worker_pressure",
            force_forward=True,
        ),
    )
    msg = format_combat_status_chat(result)
    assert msg is not None
    assert "ling_rush" in msg
    assert "ATTACK" in msg
    assert "at (130,26)" in msg
    assert "full pack dive" in msg
    assert "diving main for workers" in msg
    assert "ff=" not in msg
    assert "d=" not in msg


def test_format_combat_status_chat_ling_flood_expanded():
    result = TeacherStepResult(
        strategy="ling_rush",
        switched_to=None,
        macro=None,
        standing=[
            Command(
                command_type=CommandType.ATTACK,
                target_pos=Point2((80.0, 50.0)),
                force_forward=True,
            )
        ],
        macro_gap=None,
        army_intent=ArmyIntent(
            mode=ArmyMode.PUSH_MAIN,
            target_pos=Point2((80.0, 50.0)),
            engage_army=False,
            reason="ling_flood_expanded",
            force_forward=True,
        ),
    )
    msg = format_combat_status_chat(result)
    assert msg is not None
    assert "full pack dive" in msg
    assert "flooding natural (enemy expanded)" in msg


def test_format_combat_status_chat_none_without_combat():
    result = TeacherStepResult(
        strategy="ling_rush",
        switched_to=None,
        macro=None,
        standing=[],
        macro_gap=None,
    )
    assert format_combat_status_chat(result) is None


@pytest.mark.asyncio
async def test_combat_status_sent_to_ingame_chat_with_debounce():
    bot = TeacherBot(strategy="ling_rush")
    bot.chat_send = AsyncMock()
    result = _defend_result()

    await bot._maybe_send_combat_chat(45, result)
    bot.chat_send.assert_awaited_once()
    args, kwargs = bot.chat_send.await_args
    assert "DEFEND" in args[0]
    assert "at (130,26)" in args[0]
    assert "tip 2" in args[0]
    assert "rest forward" in args[0]
    assert "run-by" in args[0]
    assert kwargs.get("team_only") is True

    bot.chat_send.reset_mock()
    await bot._maybe_send_combat_chat(90, result)
    bot.chat_send.assert_not_awaited()

    bot.chat_send.reset_mock()
    await bot._maybe_send_combat_chat(44, result)
    bot.chat_send.assert_not_awaited()


@pytest.mark.asyncio
async def test_intent_chat_sends_hard_defense_and_switch():
    """Durable latches go to team chat (replay analyzer), not console INFO."""
    bot = TeacherBot(strategy="ling_rush")
    bot.chat_send = AsyncMock()

    await bot._intent_chat(
        "hard defense → tech switch (race=Protoss army={ZEALOT:1})"
    )
    await bot._intent_chat("switch → roach_contain")

    assert bot.chat_send.await_count == 2
    first = bot.chat_send.await_args_list[0].args[0]
    second = bot.chat_send.await_args_list[1].args[0]
    assert first.startswith("hard defense → tech switch")
    assert second == "switch → roach_contain"
    assert bot.chat_send.await_args_list[0].kwargs.get("team_only") is True
