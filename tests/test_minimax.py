"""Test Minimax và Alpha-Beta (issue #2, #3). Chạy: uv run pytest -q tests/test_minimax.py

Gồm 4 nhóm:
  - chơi đúng      : thắng ngay khi có thể; chặn khi đối thủ sắp thắng
  - cùng kết quả   : Alpha-Beta (bật/tắt sắp xếp nước, bảng chuyển vị) cho
                     CÙNG điểm với Minimax thuần, nhưng duyệt ít nút hơn
  - an toàn        : không để lại thay đổi trên bàn; reset() xoá bảng
  - thực chiến     : 3x3 chơi hoàn hảo là hoà; không thua Random; bàn 9x9 có độ sâu
"""
import random
from functools import partial

from uctlab.agents.mcts import MCTSAgent
from uctlab.agents.minimax import WIN, AlphaBetaAgent, MinimaxAgent
from uctlab.agents.random_agent import RandomAgent
from uctlab.arena import play_match, random_opening
from uctlab.games.mnk import MNKState

TTT = partial(MNKState, 3, 3, 3)
AB = partial(AlphaBetaAgent)                       # AB(seed) == AlphaBetaAgent(seed)


def position(history, m=3, n=3, k=3):
    """Dựng thế cờ từ danh sách nước (X đi trước)."""
    s = MNKState(m, n, k)
    for mv in history:
        s.play(mv)
    return s


# ------------------------------------------------------------------ chơi đúng
def test_takes_immediate_win():
    #  X X .      X tới lượt: đi ô 2 là thắng ngay (O cũng đang dọa ô 5)
    #  O O .
    #  . . .
    s = position([0, 3, 1, 4])
    for agent in (MinimaxAgent(), AlphaBetaAgent()):
        assert agent.select_move(s.clone()) == 2
        assert agent.info["value"] == WIN - 1          # thắng sau đúng 1 nước


def test_blocks_opponent_win():
    #  X X .      O tới lượt: không chặn ô 2 thì thua
    #  . O .
    #  . . .
    s = position([0, 4, 1])
    for agent in (MinimaxAgent(), AlphaBetaAgent()):
        assert agent.select_move(s.clone()) == 2


# --------------------------------------------------------------- cùng kết quả
def test_alphabeta_same_value_as_minimax_fewer_nodes():
    rng = random.Random(0)
    for _ in range(10):
        s = TTT()
        for mv in random_opening(TTT, 2, rng):
            s.play(mv)
        mm = MinimaxAgent()
        mm.select_move(s.clone())
        for ordering in (False, True):
            for use_tt in (False, True):
                ab = AlphaBetaAgent(ordering=ordering, use_tt=use_tt)
                ab.select_move(s.clone())
                assert ab.info["value"] == mm.info["value"]
                assert ab.info["nodes"] < mm.info["nodes"]


def test_tt_and_ordering_reduce_nodes():
    s = TTT()
    plain = AlphaBetaAgent(ordering=False, use_tt=False)
    full = AlphaBetaAgent()
    plain.select_move(s.clone())
    full.select_move(s.clone())
    assert full.info["nodes"] < plain.info["nodes"]


# --------------------------------------------------------------------- an toàn
def test_search_leaves_state_unchanged():
    s = position([4, 0])
    before = (s.board.copy(), s.player, list(s.history), s.result())
    for agent in (MinimaxAgent(), AlphaBetaAgent()):
        agent.select_move(s)                           # đưa bàn THẬT, không clone
        assert (s.board == before[0]).all()
        assert (s.player, s.history, s.result()) == before[1:]


def test_reset_clears_transposition_table():
    ab = AlphaBetaAgent()
    ab.select_move(TTT())
    assert len(ab.tt) > 0
    ab.reset()
    assert len(ab.tt) == 0


# ------------------------------------------------------------------ thực chiến
def test_empty_board_is_a_draw():
    ab = AlphaBetaAgent()
    ab.select_move(TTT())
    assert ab.info["value"] == 0                       # 3x3 chơi hoàn hảo thì hoà


def test_alphabeta_never_loses_to_random():
    r = play_match(TTT, AB, RandomAgent, 20, seed=0)
    assert r["a_losses"] == 0


def make_mcts(seed):
    return MCTSAgent(iterations=2000, seed=seed)


def test_alphabeta_vs_mcts_all_draws():
    r = play_match(TTT, AB, make_mcts, 6, seed=0)
    assert r["draws"] == 6


def test_depth_limited_on_big_board_blocks_five():
    # 9x9, cần 5 quân. X có 4 quân ở hàng trên (ô 0..3), O tới lượt -> phải chặn ô 4.
    s = position([0, 40, 1, 41, 2, 42, 3], m=9, n=9, k=5)
    for agent in (MinimaxAgent(depth=2), AlphaBetaAgent(depth=2)):
        assert agent.select_move(s.clone()) == 4
