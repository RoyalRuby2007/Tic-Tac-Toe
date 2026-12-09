"""Test cho experiments/e1_nodes.py (bảng số nút E1).

Hai tiêu chí 3x3 (549 946 nút, <= 2 000 nút) đã có test từ Sprint 1
(test_checkpoint_full_tree_3x3 trong test_minimax.py), nên ở đây chỉ test
PHÉP ĐO:
  - đo không sửa bàn; mỗi lần đo dùng agent mới; thế cờ giữa ván cố định theo seed
  - mọi cấu hình ra cùng điểm trên 9x9; same_value bắt được lỗi
  - vượt MAX_DEPTH thì bỏ qua; bảng LaTeX đúng định dạng; chạy main đầu-cuối
"""
import json

import pytest

from experiments.e1_nodes import (CONFIGS, MAX_DEPTH, latex_3x3, latex_9x9,
                                  main, measure, midgame, run_9x9, same_value)


# ---------------------------------------------------------- tính đúng của phép đo
def test_measure_does_not_change_state():
    """Đo xong, bàn cờ của người gọi phải y nguyên (agent chỉ nhận bản sao)."""
    s = midgame(1, 8, seed=0)[0]
    before = (s.board.tobytes(), s.player, list(s.history))
    measure(s, "ab_ord_tt", depth=2)
    assert (s.board.tobytes(), s.player, list(s.history)) == before


def test_fresh_agent_each_time():
    """Bảng chuyển vị không được mang sang lần đo sau: đo 2 lần ra cùng số nút."""
    s = midgame(1, 8, seed=1)[0]
    first = measure(s, "ab_ord_tt", 3)["nodes"]
    assert measure(s, "ab_ord_tt", 3)["nodes"] == first


def test_midgame_positions():
    """Cùng seed -> cùng thế cờ; mỗi thế đúng 8 nước và chưa hết ván;
    khác seed -> khác thế."""
    a, b =midgame(3, 8, seed=0), midgame(3, 8, seed=0)
    assert [s.history for s in a] == [s.history for s in b]   # cùng seed, cùng thế
    assert all(len(s.history) == 8 and s.legal_moves() for s in a)
    assert midgame(1, 8, seed=1)[0].history != a[0].history


def test_all_configs_agree_on_9x9():
    """Alpha-Beta (mọi bản) phải ra cùng điểm với Minimax; nút giảm dần."""
    table = run_9x9(midgame(3, 8, seed=2), [2], log=lambda *_: None)
    row = table[2]
    assert row["ab"]["nodes"] <= row["minimax"]["nodes"]
    assert row["ab_ord"]["nodes"] < row["ab"]["nodes"]


def test_same_value_raises_on_mismatch():
    """Cùng điểm (bỏ qua ô None) thì im lặng; khác điểm thì báo AssertionError."""
    same_value({"a": {"value": 0.5}, "b": {"value": 0.5}, "c": None})
    with pytest.raises(AssertionError):
        same_value({"a": {"value": 0.5}, "b": {"value": 0.25}})


# ------------------------------------- giới hạn độ sâu, bảng LaTeX, chạy đầu-cuối
def test_skips_above_max_depth(monkeypatch):
    """Cấu hình vượt MAX_DEPTH thì không chạy, ô trong bảng là None ("--")."""
    # monkeypatch.setitem tạm hạ MAX_DEPTH["minimax"] xuống 1 rồi tự trả lại
    # sau test -> kiểm tra được việc "bỏ qua" mà không phải chạy độ sâu lớn.
    monkeypatch.setitem(MAX_DEPTH, "minimax", 1)
    table = run_9x9(midgame(1, 8, seed=0), [1, 2], log=lambda *_: None)
    assert table[1]["minimax"] is not None and table[2]["minimax"] is None
    assert table[2]["ab"] is not None


def test_latex_tables():
    """Bảng LaTeX dựng từ số giả: định dạng {,} cho hàng nghìn, cột mức giảm
    (1000/200 = 5x), đúng 6 dòng kết thúc bằng \\\\ (tiêu đề + 5 cấu hình),
    và ô không chạy hiện "--"."""
    cells ={n: {"nodes": 1000 // (i + 1), "value": 0, "time": 0.1}
             for i, n in enumerate(CONFIGS)}
    t3 = latex_3x3(cells)
    assert "1{,}000" in t3 and "5$\\times$" in t3 and t3.count(r"\\") == 6
    table = {1: {n: {"nodes": 73.0} for n in CONFIGS},
             2: {n: None if n == "minimax" else {"nodes": 1234.4}
                 for n in CONFIGS}}
    t9 = latex_9x9(table, 10, 8)
    assert "2 & -- & 1{,}234" in t9 and "10 mid-game" in t9


def test_main_end_to_end(tmp_path, capsys):
    """Chạy cả chương trình (bản nhỏ), kiểm tra JSON, 2 file .tex và dòng in ra.
    capsys: pytest bắt lại những gì print() in ra để kiểm tra."""
    # Chạy main với 2 thế cờ, độ sâu 2, ghi vào tmp_path: không đụng results/ thật.
    out, tex = tmp_path / "e1.json", tmp_path / "tables"
    main(["--positions", "2", "--max-depth", "2",
          "--out", str(out), "--tex", str(tex)])
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["3x3"]["minimax"]["nodes"] == 549_945
    assert set(data["9x9"]) == {"1", "2"}
    assert (tex / "e1_3x3.tex").exists() and (tex / "e1_9x9.tex").exists()
    assert "da ghi" in capsys.readouterr().out
