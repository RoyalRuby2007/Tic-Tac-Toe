"""Test Arena (issue #8). Chạy: uv run pytest -q tests/test_arena.py

Gồm 3 nhóm:
  - 1 ván   : Arena trả đúng người thắng; agent gian lận không phá được bàn thật;
              nước không hợp lệ bị báo lỗi (test này cần issue #1).
  - cả trận : thống kê khớp lý thuyết; đổi màu đúng thứ tự; khai cuộc theo cặp;
              cộng số ván khớp; cùng seed cùng kết quả.
  - khác    : có file JSON đủ khoá; MCTS không thua Random; song song = tuần tự.
"""
import json
from functools import partial

import pytest

from uctlab.agents.mcts import MCTSAgent
from uctlab.agents.random_agent import RandomAgent
from uctlab.arena import play_game, play_match
from uctlab.games.mnk import MNKState

TTT = partial(MNKState, 3, 3, 3)          # hàm tạo bàn 3x3 (partial, không dùng lambda)
RANDOM = partial(RandomAgent)             # RANDOM(seed) == RandomAgent(seed)


def make_mcts(seed):
    return MCTSAgent(iterations=500, seed=seed)


def winners(match):
    """Danh sách màu thắng của từng ván, để so sánh hai trận với nhau."""
    return [g["winner_color"] for g in match["games"]]


class Cheater(RandomAgent):
    """Agent gian lận: đi xong còn tự đặt thêm quân vào bàn nó nhận được."""
    def select_move(self, state):
        mv = super().select_move(state)
        state.play(mv)
        return mv


class Illegal(RandomAgent):
    """Agent lỗi: luôn đánh vào ô 0 kể cả khi ô đó đã có quân."""
    def select_move(self, state):
        return 0


# ---------------------------------------------------------------------- 1 ván
def test_play_game_returns_winner_and_finishes_board():
    s = TTT()
    w = play_game(RandomAgent(1), RandomAgent(2), s)
    assert w in (0, 1, 2) and w == s.result()


def test_agent_cannot_change_the_real_board():
    s = TTT()
    play_game(Cheater(1), RandomAgent(2), s)       # không lỗi: Cheater chỉ sửa bản sao
    assert s.result() in (0, 1, 2)


def test_illegal_move_is_reported():
    with pytest.raises(ValueError):
        play_game(Illegal(1), Illegal(2), TTT())


# -------------------------------------------------------------------- cả trận
def test_random_vs_random_matches_known_statistics():
    """1000 ván ngẫu nhiên 3x3: X thắng 58.5%, O 28.8%, hoà 12.7% (sai số 3 điểm %)."""
    r = play_match(TTT, RANDOM, RANDOM, 1000, seed=1)
    n = r["n_games"]
    assert abs(r["x_wins"] / n - 0.585) < 0.03
    assert abs(r["o_wins"] / n - 0.288) < 0.03
    assert abs((n - r["x_wins"] - r["o_wins"]) / n - 0.127) < 0.03


def test_colors_alternate():
    r = play_match(TTT, RANDOM, RANDOM, 10, seed=0)
    assert [g["a_is_x"] for g in r["games"]] == [True, False] * 5


def test_paired_openings():
    r = play_match(TTT, RANDOM, RANDOM, 8, seed=0, opening_plies=2)
    g = r["games"]
    for i in range(0, 8, 2):
        assert len(g[i]["opening"]) == 2
        assert g[i]["opening"] == g[i + 1]["opening"]      # cặp ván cùng khai cuộc
    assert len({tuple(x["opening"]) for x in g}) > 1       # các cặp khác nhau


def test_counts_add_up_and_score():
    r = play_match(TTT, RANDOM, RANDOM, 50, seed=3)
    assert r["a_wins"] + r["draws"] + r["a_losses"] == 50
    assert r["a_score"] == (r["a_wins"] + 0.5 * r["draws"]) / 50


def test_same_seed_same_results():
    a = play_match(TTT, RANDOM, RANDOM, 20, seed=7)
    b = play_match(TTT, RANDOM, RANDOM, 20, seed=7)
    assert winners(a) == winners(b)


# ----------------------------------------------------------------------- khác
def test_writes_json(tmp_path):
    # tmp_path: thư mục tạm pytest tự tạo rồi tự xoá -> không để rác trong results/
    play_match(TTT, RANDOM, RANDOM, 4, seed=0, name="demo", out_dir=tmp_path)
    data = json.loads((tmp_path / "demo.json").read_text(encoding="utf-8"))
    for key in ("n_games", "a_wins", "draws", "a_losses", "a_score", "x_wins", "games"):
        assert key in data


def test_mcts_never_loses_to_random():
    r = play_match(TTT, make_mcts, RANDOM, 20, seed=0)
    assert r["a_losses"] == 0


def test_parallel_gives_same_results():
    a = play_match(TTT, RANDOM, RANDOM, 20, seed=5, workers=1)
    b = play_match(TTT, RANDOM, RANDOM, 20, seed=5, workers=2)
    assert winners(a) == winners(b)
