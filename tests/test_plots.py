"""Test experiments/plots.py (issue #9). Chạy: uv run pytest -q tests/test_plots.py

Gồm 3 nhóm:
  - tính toán : điểm và khoảng tin cậy, đọc khoá lồng nhau, gom thành đường
  - đọc file  : load_results đọc đúng, theo thứ tự tên file
  - vẽ        : ghi đủ PDF + PNG; chạy được từ dòng lệnh; dùng với Arena thật
"""
import json
import math
from functools import partial

import pytest

from experiments.plots import get, load_results, main, plot_win_rate, score_ci, series
from uctlab.agents.spec import AgentSpec
from uctlab.arena import play_match
from uctlab.games.mnk import MNKState

TTT = partial(MNKState, 3, 3, 3)


def fake(results, **agent_a):
    """Một "trận" giả: danh sách kết quả của A, vd ["win", "draw"]."""
    return {"agent_a": {"kind": "mcts", **agent_a},
            "games": [{"a_result": r} for r in results]}


# --------------------------------------------------------------- tính toán
def test_score_ci_by_hand():
    # Điểm từng ván 1, 1, 0.5, 0 -> trung bình 0.625
    mean, ci = score_ci(fake(["win", "win", "draw", "loss"]))
    assert mean == 0.625
    var = ((1 - .625) ** 2 * 2 + (.5 - .625) ** 2 + (0 - .625) ** 2) / 3
    assert ci == pytest.approx(1.96 * math.sqrt(var / 4))


def test_score_ci_all_same_is_zero_width():
    assert score_ci(fake(["draw"] * 10)) == (0.5, 0.0)


def test_score_matches_arena_a_score():
    a, b = AgentSpec("mcts", iterations=50), AgentSpec("random")
    r = play_match(TTT, a, b, 10, seed=0)
    assert score_ci(r)[0] == pytest.approx(r["a_score"])


def test_get_nested_and_missing():
    r = fake([], iterations=500, c=1.0)
    assert get(r, "agent_a.iterations") == 500
    assert get(r, "agent_a.final") is None          # không có khoá
    assert get({"agent_a": "mcts_2000"}, "agent_a.c") is None   # hàm thường: chuỗi


def test_series_groups_and_sorts():
    rs = [fake(["win"], iterations=100, c=1.4),
          fake(["loss"], iterations=10, c=1.4),
          fake(["draw"], iterations=10, c=0.5),
          {"agent_a": "mcts_2000", "games": [{"a_result": "win"}]}]  # không có x
    lines = series(rs, "agent_a.iterations", "agent_a.c")
    assert set(lines) == {0.5, 1.4}
    assert [p[:2] for p in lines[1.4]] == [(10, 0.0), (100, 1.0)]    # sắp theo x
    assert [p[:2] for p in lines[0.5]] == [(10, 0.5)]


# ---------------------------------------------------------------- đọc file
def test_load_results_reads_in_name_order(tmp_path):
    for name in ("b", "a"):
        text = json.dumps(fake(["win"]))
        (tmp_path / f"{name}.json").write_text(text, encoding="utf-8")
    (tmp_path / "ghi_chu.txt").write_text("khong phai json", encoding="utf-8")
    rs = load_results(tmp_path / "*.json")
    assert [r["file"] for r in rs] == ["a.json", "b.json"]


# ---------------------------------------------------------------------- vẽ
def test_plot_writes_pdf_and_png(tmp_path):
    rs = [fake(["win", "draw"], iterations=it, c=c)
          for c in (0.5, 1.4) for it in (10, 100)]
    out = tmp_path / "hinh" / "e3_c1.4"    # thư mục chưa có, tên có dấu chấm
    lines = plot_win_rate(rs, "agent_a.iterations", "agent_a.c", out, logx=True)
    pdf, png = tmp_path / "hinh" / "e3_c1.4.pdf", tmp_path / "hinh" / "e3_c1.4.png"
    assert pdf.read_bytes()[:4] == b"%PDF"
    assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(lines) == 2


def test_plot_without_group_single_line(tmp_path):
    rs = [fake(["win"], iterations=it) for it in (10, 20, 40)]
    lines = plot_win_rate(rs, "agent_a.iterations", out=tmp_path / "f")
    assert list(lines) == [None] and len(lines[None]) == 3


def test_plot_errors():
    with pytest.raises(ValueError):
        plot_win_rate([fake(["win"])], "agent_a.iterations")         # không có x
    nine = [fake(["win"], iterations=10, c=c) for c in range(9)]
    with pytest.raises(ValueError):
        plot_win_rate(nine, "agent_a.iterations", "agent_a.c")       # quá 8 đường


def test_end_to_end_with_arena_and_cli(tmp_path, capsys):
    for it in (5, 50):
        play_match(TTT, AgentSpec("mcts", iterations=it, c=1.4), AgentSpec("random"),
                   6, seed=0, name=f"e_it{it}", out_dir=tmp_path)
    main([str(tmp_path / "e_*.json"), "--x", "agent_a.iterations",
          "--group", "agent_a.c", "--out", str(tmp_path / "fig" / "e"), "--logx"])
    assert (tmp_path / "fig" / "e.pdf").exists()
    assert (tmp_path / "fig" / "e.png").exists()
    printed = capsys.readouterr().out
    assert "agent_a.iterations=5" in printed and "2 file" in printed