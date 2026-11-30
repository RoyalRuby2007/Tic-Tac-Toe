import pytest

from uctlab.games import mnk_kernels as K
from uctlab.games.base import DRAW, ONGOING
from uctlab.games.mnk import MNKState

def test_move_str_3x3():
    s = MNKState(3, 3, 3)
    assert s.move_str(0) == "a3"     # trên-trái
    assert s.move_str(2) == "c3"     # trên-phải
    assert s.move_str(6) == "a1"     # dưới-trái
    assert s.move_str(8) == "c1"     # dưới-phải


def test_parse_move_is_inverse_of_move_str():
    for m, n in [(3, 3), (9, 9), (15, 15)]:
        s = MNKState(m, n, 5 if m > 3 else 3)
        for move in range(m * n):
            assert s.parse_move(s.move_str(move)) == move

def test_x_wins_on_row():
    s = MNKState(3 , 3 , 3)
    for mv in [0 , 3 , 1 , 4 , 2]: #X: 0 1 2 (hang tren), O: 3 4
        s.play(mv)
    assert s.result() == 1 and s.legal_moves() == []

@pytest.mark.parametrize("moves" , [
        [0 , 1 , 3 , 2 , 6], # X doc cot a
        [0 , 1 , 4 , 2 , 8], # X cheo xuong phai
        [2 , 0 , 4 , 1 , 6], # X cheo xuong trai
])
def test_x_wins_on_col_or_diag(moves):
    s = MNKState(3 , 3 , 3)
    for mv in moves:
        s.play(mv)
    assert s.result() == 1

def test_full_board_draw():
    s = MNKState(3 , 3 , 3)
    for mv in [0 , 1 , 2 , 4 , 3 , 5 , 7 , 6 , 8]: # X: 0 2 4 7, O: 1 3 5 6
        s.play(mv)
    assert s.result() == DRAW

def test_play_rejects_bad_moves():
    s = MNKState(3 , 3 , 3)
    s.play(4)
    with pytest.raises(ValueError):
        s.play(4)  # o da co nguoi danh
    with pytest.raises(ValueError):
        s.play(9)  # ngoai ban co

def test_undo_restores_everything():
    s = MNKState(3 , 3 , 3)
    for mv in [0 , 3 , 1 , 4 , 2]: # X thang o nuoc cuoi
        s.play(mv)
    s.undo()  # hoan tac nuoc cuoi
    assert s.result() == ONGOING and s.player == 1 and 2 in s.legal_moves()

def test_clone_independent():
    s = MNKState(3 , 3 , 3)
    s.play(4)
    c = s.clone()
    c.play(0)
    assert s.legal_moves() == [0 , 1 , 2 , 3 , 5 , 6 , 7 , 8] and c.player == 1

def test_key_depends_on_board_and_player():
    a, b = MNKState(3, 3, 3), MNKState(3, 3, 3)
    a.play(4)
    b.play(4)
    assert a.key() == b.key()
    b.player = 1
    assert a.key() != b.key()


def test_from_rows():
    s = MNKState.from_rows(["XX.", "OO.", "..."])
    assert s.player == 1 and s.result() == ONGOING
    assert MNKState.from_rows(["XXX", "OO.", "..."]).result() == 1


def test_rollout_does_not_change_state():
    s = MNKState(9, 9, 5)
    s.play(40)
    before = s.board
    assert s.rollout() in (0, 1, 2)
    assert (s.board == before).all() and s.player == 2


def test_rollout_matches_known_rates():
    """Checkpoint #1: 50 000 van ngau nhien tren 3x3."""
    K.seed_numba(0)
    s = MNKState(3, 3, 3)
    n = 50_000
    cnt = {0: 0, 1: 0, 2: 0}
    for _ in range(n):
        cnt[s.rollout()] += 1
    assert abs(cnt[1] / n - 0.585) < 0.01
    assert abs(cnt[2] / n - 0.288) < 0.01
    assert abs(cnt[0] / n - 0.127) < 0.01