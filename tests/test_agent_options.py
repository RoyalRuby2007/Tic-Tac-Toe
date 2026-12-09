"""Test tham số mở rộng của MCTS và AgentSpec (issue #7).

Chạy:  uv run pytest -q tests/test_agent_options.py

Gồm 3 nhóm:
  - mặc định không đổi : thêm tham số mà cây/nước đi y hệt bản cũ
  - tham số          : sai tên thì báo lỗi; final="max_wn" chọn đúng
  - AgentSpec + Arena  : tạo đúng agent; chạy song song; JSON ghi đủ tham số
"""
import json
import pickle
from functools import partial

import pytest

from uctlab.agents.fast_mcts import FastMCTSAgent
from uctlab.agents.mcts import MCTSAgent
from uctlab.agents.minimax import MinimaxAgent
from uctlab.agents.spec import AgentSpec
from uctlab.arena import play_match
from uctlab.games.mnk import MNKState

TTT = partial(MNKState, 3, 3, 3)
BOTH = (MCTSAgent, FastMCTSAgent)


def example_from_assignment():
    """O X . / . O . / X . .  - X đi."""
    s = TTT()
    for mv in (1, 0, 6, 4):
        s.play(mv)
    return s


def tree(agent):
    """Thống kê các con của gốc: (nước, N, W), sắp theo nước."""
    return sorted((int(c.move), int(c.N), float(c.W)) for c in agent.root.children)


# ----------------------------------------------------- mặc định không đổi
def test_python_tree_same_as_before_issue7():
    # Số liệu chụp từ FinalBranch TRƯỚC khi sửa (commit 0a0167b).
    a = MCTSAgent(iterations=300, seed=0)
    assert a.select_move(example_from_assignment()) == 8
    assert tree(a) == [(2, 20, 4.0), (3, 26, 7.0), (5, 27, 8.0),
                       (7, 29, 9.0), (8, 198, 140.5)]


def test_fast_tree_same_as_before_issue7():
    a = FastMCTSAgent(iterations=300, seed=0)
    assert a.select_move(example_from_assignment()) == 8
    assert tree(a) == [(2, 22, 5.0), (3, 22, 5.0), (5, 27, 8.0),
                       (7, 24, 6.0), (8, 205, 145.0)]


@pytest.mark.parametrize("cls", BOTH)
def test_explicit_defaults_same_as_no_options(cls):
    s = example_from_assignment()
    a = cls(iterations=200, seed=3)
    b = cls(iterations=200, seed=3, formula="ucb1", rollout="random",
            final="max_n", solver=False)
    assert a.select_move(s.clone()) == b.select_move(s.clone())
    assert tree(a) == tree(b)
    assert a.name == b.name

# ----------------------------------------------------------------- tham số
@pytest.mark.parametrize("cls", BOTH)
@pytest.mark.parametrize("bad", [{"formula": "ucb2"}, {"rollout": "smart"},
                                 {"final": "max_q"}, {"solver": True}])
def test_unknown_option_raises(cls, bad):
    with pytest.raises(ValueError) as e:
        cls(iterations=10, **bad)
    assert "chọn một trong" in str(e.value)        # báo luôn các lựa chọn đúng


def test_options_must_be_given_by_name():
    # Tham số thứ 4 trở đi chỉ truyền bằng tên: tránh bẫy truyền theo vị trí.
    with pytest.raises(TypeError):
        MCTSAgent(100, 1.4, 0, "ucb1")


@pytest.mark.parametrize("cls", BOTH)
def test_name_shows_non_default_options(cls):
    assert "final=max_wn" in cls(iterations=10, final="max_wn").name
    assert "final" not in cls(iterations=10).name


@pytest.mark.parametrize("cls", BOTH)
def test_final_max_wn_picks_highest_win_rate(cls):
    s = TTT()
    for seed in range(10):
        a = cls(iterations=20, seed=seed, final="max_wn")
        move = a.select_move(s.clone())
        best = max(a.root.children, key=lambda ch: ch.W / ch.N)
        assert move == best.move


@pytest.mark.parametrize("cls", BOTH)
def test_max_n_and_max_wn_can_differ(cls):
    # Ít vòng thì nước có W/N cao nhất thường là nước mới thử vài lần
    # (gặp may), không phải nước được thăm nhiều nhất -> câu hỏi của E5.
    s = TTT()
    differ = 0
    for seed in range(10):
        a = cls(iterations=20, seed=seed).select_move(s.clone())
        b = cls(iterations=20, seed=seed, final="max_wn").select_move(s.clone())
        differ += a != b
    assert differ > 0


# ------------------------------------------------------- AgentSpec + Arena
def test_spec_builds_same_agent_as_direct_call():
    spec = AgentSpec("mcts", iterations=300, c=1.0)
    s = example_from_assignment()
    a = spec(seed=5)
    b = MCTSAgent(iterations=300, c=1.0, seed=5)
    assert isinstance(a, MCTSAgent)
    assert a.select_move(s.clone()) == b.select_move(s.clone())
    assert tree(a) == tree(b)


def test_spec_seed_goes_to_seed_not_c():
    # Bẫy của partial(MCTSAgent, 2000): Arena gọi make(seed) -> seed rơi vào c.
    agent = AgentSpec("mcts", iterations=2000)(123)
    assert agent.iterations == 2000 and agent.c == 1.4


def test_spec_rejects_typos_at_creation():
    with pytest.raises(ValueError):
        AgentSpec("mtcs", iterations=100)               # sai tên loại
    with pytest.raises(TypeError):
        AgentSpec("mcts", iteration=100)                # sai tên tham số
    with pytest.raises(ValueError):
        AgentSpec("fast_mcts", iterations=100, final="max_q")  # sai lựa chọn


def test_spec_dict_round_trip_and_pickle():
    spec = AgentSpec("fast_mcts", iterations=500, c=0.5, final="max_wn")
    d = spec.to_dict()
    assert d == {"kind": "fast_mcts", "iterations": 500, "c": 0.5, "final": "max_wn"}
    assert json.loads(json.dumps(d)) == d               # ghi JSON được
    assert AgentSpec.from_dict(d).to_dict() == d
    # pickle: cách ProcessPoolExecutor gửi spec sang tiến trình con
    assert pickle.loads(pickle.dumps(spec)).to_dict() == d


def test_all_kinds_build():
    for kind in ("random", "minimax", "alphabeta", "mcts", "fast_mcts"):
        agent = AgentSpec(kind)(seed=1)
        assert agent.select_move(example_from_assignment()) in (2, 3, 5, 7, 8)


def test_arena_records_specs_in_json(tmp_path):
    a = AgentSpec("mcts", iterations=200)
    b = AgentSpec("minimax")
    m = play_match(TTT, a, b, 2, seed=0, name="spec", out_dir=tmp_path)
    data = json.loads((tmp_path / "spec.json").read_text(encoding="utf-8"))
    assert data["agent_a"] == {"kind": "mcts", "iterations": 200}
    assert data["agent_b"] == {"kind": "minimax"}
    assert m["agent_a"] == data["agent_a"]


def mcts_100(seed):
    return MCTSAgent(iterations=100, seed=seed)


def test_arena_records_plain_function_name():
    m = play_match(TTT, mcts_100, MinimaxAgent, 2, seed=0)
    assert m["agent_a"] == "mcts_100"
    assert m["agent_b"] == "MinimaxAgent"


def test_spec_parallel_same_as_serial():
    a = AgentSpec("mcts", iterations=200)
    b = AgentSpec("random")
    serial = play_match(TTT, a, b, 8, seed=3, workers=1)
    parallel = play_match(TTT, a, b, 8, seed=3, workers=2)
    assert [g["winner_color"] for g in serial["games"]] == \
           [g["winner_color"] for g in parallel["games"]]