"""Test cho MCTS bản Python (issue #4, #5).

Chạy:  uv run pytest -q tests/test_mcts.py

Phần cuối file (issue #5) so MCTS với Minimax/Alpha-Beta: Minimax duyệt hết
cây 3x3 nên biết CHẮC nước nào thắng/hoà/thua -> dùng làm "đáp án" để chấm MCTS.
"""
import random
from functools import lru_cache, partial

from uctlab.agents.mcts import MCTSAgent
from uctlab.agents.minimax import AlphaBetaAgent, MinimaxAgent
from uctlab.arena import play_match
from uctlab.games.base import DRAW, ONGOING
from uctlab.games.mnk import MNKState

TTT = partial(MNKState, 3, 3, 3)


def board(*moves, m=3, n=3, k=3):
    """Tạo thế cờ bằng cách đi lần lượt các ô (hàng, cột), X đi trước.
    Hàng 0 là hàng trên cùng."""
    s = MNKState(m, n, k)
    for r, c in moves:
        s.play(r * n + c)
    return s


def example_from_assignment():
    """Thế cờ trong đề, X (người 1) đi:
        O | X | .
        . | O | .
        X | . | .
    """
    return board((0, 1), (0, 0), (2, 0), (1, 1))


def test_sum_of_root_visits_equals_iterations():
    agent = MCTSAgent(iterations=500, seed=0)
    agent.select_move(example_from_assignment())
    assert sum(ch.N for ch in agent.root.children) == 500
    assert agent.root.N == 500


def test_example_from_assignment_blocks_diagonal():
    s = example_from_assignment()
    move = MCTSAgent(iterations=2000, seed=1).select_move(s)
    assert move == 2 * 3 + 2            # ô (2,2) = dưới-phải
    assert s.move_str(move) == "c1"


def test_takes_immediate_win():
    # X: (0,0),(0,1)  O: (1,0),(1,1)  -> X đi (0,2) là thắng
    s = board((0, 0), (1, 0), (0, 1), (1, 1))
    assert MCTSAgent(iterations=1000, seed=2).select_move(s) == 2


def test_blocks_opponent_win():
    # X: (0,0),(2,2)  O: (1,0),(1,1)  -> O doạ (1,2), X phải chặn
    s = board((0, 0), (1, 0), (2, 2), (1, 1))
    assert MCTSAgent(iterations=2000, seed=3).select_move(s) == 1 * 3 + 2


def test_same_seed_same_move():
    s = MNKState(3, 3, 3)
    a = MCTSAgent(iterations=300, seed=42).select_move(s)
    b = MCTSAgent(iterations=300, seed=42).select_move(s)
    assert a == b


def test_does_not_modify_input_state():
    s = example_from_assignment()
    before = list(s.legal_moves())
    MCTSAgent(iterations=200, seed=0).select_move(s)
    assert list(s.legal_moves()) == before


def test_self_play_3x3_is_draw():
    for g in range(4):
        s = MNKState(3, 3, 3)
        agents = {1: MCTSAgent(iterations=3000, seed=10 + g),
                  2: MCTSAgent(iterations=3000, seed=20 + g)}
        while s.result() == ONGOING:
            s.play(agents[s.player].select_move(s))
        assert s.result() == DRAW


# ======================================================================
#   SO VỚI MINIMAX / ALPHA-BETA (issue #5)
# ======================================================================
def sign(v):
    """+1 thắng, 0 hoà, -1 thua (điểm Minimax -> kết cục)."""
    return (v > 0) - (v < 0)


def outcomes(state):
    """Kết cục CHÍNH XÁC của từng nước, theo góc nhìn người đến lượt.
    Minimax duyệt hết cây nên đây là "đáp án"."""
    mm = MinimaxAgent()
    mm.select_move(state.clone())
    return {mv: sign(v) for mv, v in mm.info["root_scores"]}


def from_history(history):
    s = TTT()
    for mv in history:
        s.play(mv)
    return s

@lru_cache(maxsize=None)
def critical_positions(n=30, seed=0):
    """n thế cờ 3x3 "có chỗ để sai": các nước KHÔNG cùng kết cục, nên đi
    sai một nước là đổi kết quả ván. Sinh bằng cách đi ngẫu nhiên 1-7 nước.
    Trả về tuple (lịch sử nước, kết cục từng nước) - lưu lịch sử chứ không
    lưu state vì state bị sửa được."""
    rng = random.Random(seed)
    found = []
    while len(found) < n:
        s = TTT()
        for _ in range(rng.randint(1, 7)):
            if s.result() != ONGOING:
                break
            s.play(rng.choice(list(s.legal_moves())))
        if s.result() != ONGOING:
            continue
        out = outcomes(s)
        if len(set(out.values())) > 1:
            found.append((tuple(s.history), out))
    return tuple(found)


def count_mistakes(iterations, seed_offset=0):
    """Số thế cờ mà MCTS chọn nước có kết cục TỆ HƠN nước tốt nhất."""
    bad = 0
    for i, (hist, out) in enumerate(critical_positions()):
        mv = MCTSAgent(iterations=iterations,
                       seed=seed_offset + i).select_move(from_history(hist))
        bad += out[mv] != max(out.values())
    return bad

def test_minimax_answer_for_example_from_assignment():
    # Kiểm tra "đáp án": trong thế cờ của đề, chỉ chặn ô (2,2) mới hoà,
    # mọi nước khác đều thua.
    out = outcomes(example_from_assignment())
    assert out == {2: -1, 3: -1, 5: -1, 7: -1, 8: 0}


def test_picks_a_minimax_optimal_move():
    # Checkpoint chính: 30 thế cờ, MCTS 3000 vòng không sai thế nào.
    assert count_mistakes(3000) == 0


def test_more_iterations_fewer_mistakes():
    # MCTS "gần đúng, tốt dần theo số vòng": 30 vòng thì sai nhiều,
    # 3000 vòng thì hết sai.
    assert count_mistakes(30) > count_mistakes(3000)

def test_hard_position_needs_more_iterations():
    #  . . .    X vừa đi cạnh dưới. O phải đi 1, 4, 6 hoặc 8 (giữ hoà);
    #  . . .    đi góc xa 0, 2 hoặc cạnh 3, 5 là thua.
    #  . X .    Đây là thế khó: 2000 vòng còn sai ~3/100 seed, 5000 vòng hết.
    s = from_history((7,))
    out = outcomes(s)
    best = {mv for mv, o in out.items() if o == max(out.values())}
    assert best == {1, 4, 6, 8}
    for seed in range(10):
        assert MCTSAgent(iterations=5000, seed=seed).select_move(s.clone()) in best

def test_same_outcome_as_alphabeta():
    # Alpha-Beta cho cùng điểm với Minimax; nước MCTS chọn có cùng kết cục
    # với nước Alpha-Beta chọn (có thể là nước khác nhưng tốt ngang nhau).
    for i, (hist, out) in enumerate(critical_positions()[:10]):
        s = from_history(hist)
        ab = AlphaBetaAgent()
        ab_move = ab.select_move(s.clone())
        assert sign(ab.info["value"]) == max(out.values())
        mv = MCTSAgent(iterations=3000, seed=i).select_move(s.clone())
        assert out[mv] == out[ab_move]

def mcts_2000(seed):
    return MCTSAgent(iterations=2000, seed=seed)


def test_converts_like_minimax_in_arena():
    # Khai cuộc 2 nước ngẫu nhiên nên có khai cuộc đã thắng sẵn cho một bên.
    # Ván 2i và 2i+1 cùng khai cuộc, đổi màu: nếu MCTS chơi đúng như Minimax
    # thì hai ván phải cùng kết quả theo MÀU (cùng màu thắng, hoặc cùng hoà).
    m = play_match(TTT, mcts_2000, MinimaxAgent, n_games=10, seed=0,
                   opening_plies=2)
    g = m["games"]
    for i in range(0, 10, 2):
        assert g[i]["winner_color"] == g[i + 1]["winner_color"]
    assert m["a_wins"] == m["a_losses"]