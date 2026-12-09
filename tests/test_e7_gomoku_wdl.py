"""Test E7 (Hoàng Gia): bảng LaTeX và thời gian mỗi nước, trên dữ liệu giả.
Chạy: uv run pytest -q tests/test_e7_gomoku_wdl.py
"""
from experiments import e7_gomoku_wdl as e7


def test_ms_per_move_counts_moves_of_each_side():
    # 5 nước sau khai cuộc, A cầm X: A đi 3 nước, B đi 2 nước
    games = [{"length": 5, "a_is_x": True, "time_a": 0.3, "time_b": 0.2}]
    assert e7.ms_per_move(games, "a") == 100.0
    assert e7.ms_per_move(games, "b") == 100.0


def test_latex_has_every_cell():
    rows = [{"rollout": r, "iterations": it, "opponent": o, "wins": 1, "draws": 2,
             "losses": 3, "ms_mcts": 1.0, "ms_opp": 2.0}
            for r, it in e7.MCTS for o in e7.OPPONENTS]
    tex = e7.latex(rows)
    assert "tab:e7" in tex
    assert tex.count("1--2--3") == len(e7.MCTS) * len(e7.OPPONENTS)
