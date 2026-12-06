"""Test luật cờ tướng (uctlab/games/xiangqi.py).

  - perft: đếm số thế cờ ở độ sâu 1..4 (thế ban đầu) và 1..3 (4 thế giữa
    ván), so với con số chuẩn của cộng đồng -> bắt mọi lỗi sinh nước
  - FEN, ký hiệu nước ICCS, undo, lộ mặt tướng, chiếu bí, luật hoà,
    evaluate, rollout
Chạy: uv run pytest -q tests/test_xiangqi.py
"""
import random

import pytest

from uctlab.games.base import ONGOING, DRAW
from uctlab.games.xiangqi import XiangqiState, START_FEN


@pytest.mark.parametrize("depth,expected", [(1, 44), (2, 1920), (3, 79666), (4, 3290240)])
def test_perft_start(depth, expected):
    """Perft từ thế ban đầu. parametrize = chạy 4 lần với 4 cặp (độ sâu, số
    chuẩn). Độ sâu 4 (3,3 triệu thế) là test chậm nhất của file."""
    assert XiangqiState().perft(depth) == expected


@pytest.mark.parametrize("fen,expected", [
    ("r1ba1a3/4kn3/2n1b4/pNp1p1p1p/4c4/6P2/P1P2R2P/1CcC5/9/2BAKAB2 w", [38, 1128, 43929]),
    ("1cbak4/9/n2a5/2p1p3p/5cp2/2n2N3/6PCP/3AB4/2C6/3A1K1N1 w", [7, 281, 8620]),
    ("5a3/3k5/3aR4/9/5r3/5n3/9/3A1A3/5K3/2BC2B2 w", [25, 424, 9850]),
    ("CRN1k1b2/3ca4/4ba3/9/2nr5/9/9/4B4/4A4/4KA3 w", [28, 516, 14808]),
])
def test_perft_midgame(fen, expected):
    """Perft độ sâu 1..3 trên 4 thế giữa ván có nhiều tình huống khó (pháo
    ngòi, mã cản chân, chiếu tướng, lộ mặt tướng) mà thế ban đầu chưa có."""
    s = XiangqiState(fen)
    assert [s.perft(d) for d in (1, 2, 3)] == expected


def test_fen_roundtrip_and_move_str():
    """fen() trả lại đúng FEN đã nạp; "h2e2" (pháo đầu) đổi qua lại đúng."""
    s = XiangqiState()
    assert s.fen() == START_FEN
    mv = s.parse_move("h2e2")                 # pháo đầu
    assert mv in s.legal_moves() and s.move_str(mv) == "h2e2"


def test_undo_restores_everything():
    """Đi ngẫu nhiên tối đa 80 nước (có ăn quân) rồi undo hết: phải về đúng
    thế ban đầu, no_capture = 0, mỗi bên 11 quân tấn công (2 Xe, 2 Mã,
    2 Pháo, 5 Tốt)."""
    s, rng = XiangqiState(), random.Random(0)
    for _ in range(80):
        if s.result() != ONGOING:
            break
        s.play(rng.choice(s.legal_moves()))
    for _ in range(len(s.history)):
        s.undo()
    assert s.fen() == START_FEN and s.no_capture == 0 and s.attackers == [0, 11, 11]


def test_flying_general_forbidden():
    """Luật "lộ mặt tướng": không được đi nước làm hai tướng nhìn thẳng nhau."""
    # Tượng Đỏ ở e2 là quân duy nhất chắn giữa hai tướng -> không được rời cột e
    s = XiangqiState("4k4/9/9/9/9/9/9/4B4/9/4K4 w")
    assert all(s.move_str(m)[:2] != "e2" for m in s.legal_moves())


def test_checkmate_and_stalemate_lose():
    """Đen bị hai Xe chiếu bí: hết nước -> Đỏ (1) thắng, không còn nước đi."""
    mate = XiangqiState("3k5/4R4/4R4/9/9/9/9/9/9/4K4 b")
    assert mate.result() == 1 and mate.legal_moves() == []


def test_draw_rules():
    """Hoà khi chỉ còn hai tướng; hoà khi đã đi đủ max_plies nước."""
    s = XiangqiState("3k5/9/9/9/9/9/9/9/9/4K4 w")       # chỉ còn hai tướng
    assert s.result() == DRAW
    s = XiangqiState(max_plies=4)
    for _ in range(4):
        s.play(s.legal_moves()[0])
    assert s.result() == DRAW and s.legal_moves() == []


def test_evaluate_in_range_and_symmetric():
    """Thế ban đầu đối xứng -> 0. Đỏ hơn 1 Xe: dương khi Đỏ đến lượt, đổi
    sang Đen đến lượt thì âm (điểm theo người đến lượt), luôn trong (-1, 1)."""
    s = XiangqiState()
    assert abs(s.evaluate()) < 1e-9
    s = XiangqiState("3k5/9/9/9/9/9/9/9/9/R3K4 w")
    assert 0 < s.evaluate() < 1
    s.player = 2
    assert -1 < s.evaluate() < 0


def test_rollout_does_not_modify_state():
    """Rollout chơi tới hết ván (ra hoà/1/2) trên BẢN SAO, bàn gốc không đổi."""
    s = XiangqiState()
    assert s.rollout(rng=random.Random(1)) in (DRAW, 1, 2)
    assert s.fen() == START_FEN and s.history == []
