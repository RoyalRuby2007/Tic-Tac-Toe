"""Test ham luong gia cua so k o (issue #12)."""
from uctlab.games.mnk import MNKState
from uctlab.games.mnk_kernels import window_features

E = "." * 9


def nine(row):
    """Ban 9x9, k = 5, chi co mot hang giua (hang 4) khac rong."""
    return MNKState.from_rows([E] * 4 + [row] + [E] * 4, k=5)


def test_window_features_counts_open_windows():
    # Ban 1 hang x 9 cot: chi co 5 doan ngang (a-e, b-f, ..., e-i).
    s = MNKState.from_rows(["XX......."], k=5)
    f = window_features(s.board, 5)
    assert f[0, 2] == 1          # doan a-e co dung 2 quan X
    assert f[0, 1] == 1          # doan b-f co dung 1 quan X
    assert f[0].sum() == 2       # 3 doan con lai trong
    assert f[1].sum() == 0       # khong co doan nao cua O


def test_blocked_window_is_ignored():
    s = MNKState.from_rows(["XO......."], k=5)
    f = window_features(s.board, 5)
    assert f[0].sum() == 0       # doan a-e co ca X lan O: bi chan
    assert f[1, 1] == 1          # doan b-f chi co 1 quan O


def test_empty_board_is_zero():
    assert MNKState(9, 9, 5).evaluate() == 0.0


def test_center_better_than_corner():
    center, corner = MNKState(9, 9, 5), MNKState(9, 9, 5)
    center.play(40)
    corner.play(0)
    # Den luot O, nen diem am; o giua lam O thiet hon o goc.
    assert center.evaluate() < corner.evaluate() < 0


def test_more_stones_in_line_is_better():
    two = nine("..XX.....")
    three = nine("..XXX....")
    two.player = three.player = 1
    assert 0 < two.evaluate() < three.evaluate()


def test_score_is_for_side_to_move():
    s = nine("..XXX....")
    s.player = 1
    x_view = s.evaluate()
    s.player = 2
    assert s.evaluate() == -x_view


def test_between_minus_one_and_one():
    s = nine("XXXX.OOOO")
    for p in (1, 2):
        s.player = p
        assert -1 < s.evaluate() < 1


def test_terminal_value_is_one():
    s = MNKState.from_rows(["XXX", "OO.", "..."])
    assert s.result() == 1 and s.player == 2
    assert s.evaluate() == -1.0      # nguoi den luot (O) da thua