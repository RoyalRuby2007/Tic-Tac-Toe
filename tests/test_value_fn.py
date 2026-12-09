"""Test hàm giá trị (E6) và rollout="value" ở cả hai bản MCTS.
Chạy: uv run pytest -q tests/test_value_fn.py
"""
import pytest

from uctlab.agents.fast_mcts import FastMCTSAgent
from uctlab.agents.mcts import MCTSAgent, reward
from uctlab.games.mnk import MNKState
from uctlab.value_fn import value

EXAMPLE = ["OX.", ".O.", "X.."]          # thế cờ trong đề, X đi, đáp án c1


def test_empty_board_is_even():
    assert value(MNKState(9, 9, 5)) == 0.5


def test_immediate_win_is_one():
    # X có XXXX. ở hàng dưới, X đến lượt -> thắng ngay
    s = MNKState.from_rows(["XXXX.....", "OOO......", "O........"] + ["." * 9] * 6,
                           k=5, player=1)
    assert value(s) == 1.0


def test_two_threats_of_opponent_is_zero():
    # O đến lượt nhưng không có nước thắng; X có 2 ô thắng khác nhau (.XXXX.)
    s = MNKState.from_rows([".XXXX....", "OO.......", "O.O......"] + ["." * 9] * 6,
                           k=5, player=2)
    assert value(s) == 0.0


def test_one_threat_is_not_lost():
    s = MNKState.from_rows(["OXXXX....", "O........", "O........"] + ["." * 9] * 6,
                           k=5, player=2)
    assert 0.0 < value(s) < 1.0


def test_value_is_antisymmetric_in_colours():
    # đổi màu mọi quân và đổi người đến lượt -> điểm đối xứng qua 0.5
    rows = ["..X......", "...O.....", "....X....", "...OX...."] + ["." * 9] * 5
    swap = [r.translate(str.maketrans("XO", "OX")) for r in rows]
    a = value(MNKState.from_rows(rows, k=5, player=2))
    b = value(MNKState.from_rows(swap, k=5, player=1))
    assert a == pytest.approx(b)


def test_finished_game_gives_true_result():
    s = MNKState.from_rows(["XXX", "OO.", "..."], player=2)
    assert s.result() == 1
    assert value(s) == 0.0               # O đến lượt nhưng X đã thắng


def test_reward_accepts_float_score_of_x():
    assert reward(0.8, 1) == 0.8
    assert reward(0.8, 2) == pytest.approx(0.2)
    assert reward(1, 1) == 1.0 and reward(0, 2) == 0.5      # như cũ


@pytest.mark.parametrize("cls", [MCTSAgent, FastMCTSAgent])
def test_value_agent_finds_example_answer(cls):
    s = MNKState.from_rows(EXAMPLE)
    agent = cls(iterations=1000, seed=0, rollout="value")
    assert s.move_str(agent.select_move(s.clone())) == "c1"
    assert sum(ch.N for ch in agent.root.children) == 1000
