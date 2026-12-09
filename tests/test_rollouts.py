"""Test rollout heuristic / pattern (Thảo Hương).
Chạy: uv run pytest -q tests/test_rollouts.py
"""
import numpy as np
import pytest

from uctlab.games.mnk import MNKState
from uctlab.games.mnk_kernels import ROLLOUT_IDS, guided_move, seed_numba, simulate

GUIDED = ["heuristic", "pattern"]


def move(state, policy):
    b = state.board.copy()
    cand = np.empty(b.size, np.int64)
    w = np.empty(b.size, np.float64)
    return int(guided_move(b, state.k, state.player, ROLLOUT_IDS[policy], cand, w))


@pytest.mark.parametrize("policy", GUIDED)
def test_takes_immediate_win(policy):
    s = MNKState.from_rows(["XX.", "OO.", "..."], player=1)     # X thắng ở c3 (ô 2)
    seed_numba(0)
    assert all(move(s, policy) == 2 for _ in range(20))


@pytest.mark.parametrize("policy", GUIDED)
def test_blocks_immediate_loss(policy):
    s = MNKState.from_rows(["XX.", "O..", "..."], player=2)     # O phải chặn ô 2
    seed_numba(0)
    assert all(move(s, policy) == 2 for _ in range(20))


@pytest.mark.parametrize("policy", ["random"] + GUIDED)
def test_rollout_returns_valid_result_and_keeps_state(policy):
    s = MNKState(9, 9, 5)
    s.play(40)
    before = s.board.copy()
    seed_numba(1)
    results = {s.rollout(policy) for _ in range(50)}
    assert results <= {0, 1, 2}
    assert np.array_equal(s.board, before)                      # rollout chạy trên bản sao


def test_simulate_on_full_board_is_draw():
    b = MNKState.from_rows(["XOX", "XOO", "OXX"]).board.copy()
    assert simulate(b, 3, 1, ROLLOUT_IDS["heuristic"]) == 0
