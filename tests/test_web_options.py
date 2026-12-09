"""Test tuỳ chọn agent của web demo (Sprint 3, Tiến Thành).
Chạy: uv run pytest -q tests/test_web_options.py
"""
import importlib.util
from pathlib import Path

PATH = Path(__file__).resolve().parents[1] / "web" / "server.py"
spec = importlib.util.spec_from_file_location("demo_server", PATH)
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)

EXAMPLE = [1, 0, 6, 4]          # OX. / .O. / X.., X đi; đáp án c1 = ô 8 (chặn chéo 0-4-8)


def test_example_position_mcts_answer():
    r = S.ai_move("3x3", EXAMPLE, {"type": "mcts", "iterations": 1000, "seed": 0})
    assert r["move"] == 8


def test_options_reach_agent():
    r = S.ai_move("9x9", [], {"type": "fast_mcts", "iterations": 300, "seed": 0,
                              "rollout": "pattern", "final": "max_wn"})
    assert "rollout=pattern" in r["agent"] and "final=max_wn" in r["agent"]


def test_alphabeta_quiescence_on_xiangqi():
    r = S.ai_move("xiangqi", [], {"type": "alphabeta", "depth": 1, "quiescence": True})
    assert "q" in r["agent"] and "error" not in r


def test_xiangqi_rejects_mnk_rollouts():
    r = S.ai_move("xiangqi", [], {"type": "mcts", "iterations": 10, "rollout": "pattern"})
    assert "error" in r
