"""E1: bảng số nút Minimax vs Alpha-Beta (Bài 1.1).

Đo hai thứ, mỗi thứ ra một bảng LaTeX cho report:
  1. Bàn 3x3 trống, duyệt toàn cây: 5 cấu hình.
  2. Bàn 9x9, k = 5, độ sâu 1..5: trung bình trên các thế cờ giữa ván
     (bàn trống đặt ngẫu nhiên `plies` quân, cố định theo seed).

Mỗi lần đo dùng một agent MỚI (bảng chuyển vị rỗng), nên số nút không phụ
thuộc lần đo trước. Số nút = info["nodes"] của agent: không tính gốc
(3x3: 549 945 + gốc = 549 946 nút như checkpoint #2).

Chạy:  uv run python -m experiments.e1_nodes

-----------------------------------------------------------------------------
 GHI CHÚ ĐỌC HIỂU
-----------------------------------------------------------------------------
E1 ĐỂ LÀM GÌ?
    Report phải CHỨNG MINH BẰNG SỐ rằng mỗi cải tiến của Alpha-Beta có tác
    dụng. "Số nút" = số thế cờ thuật toán đã thăm, không phụ thuộc máy nhanh
    hay chậm (khác với số giây), và thuật toán là tất định nên ai chạy lại
    cũng ra ĐÚNG số đó.

5 CẤU HÌNH (CONFIGS)
    minimax    MinimaxAgent()                               duyệt hết, không cắt
    ab         AlphaBetaAgent(ordering=False, use_tt=False) chỉ cắt tỉa
    ab_ord     ordering=True,  use_tt=False                 + sắp xếp nước
    ab_tt      ordering=False, use_tt=True                  + bảng chuyển vị
    ab_ord_tt  ordering=True,  use_tt=True                  bản đầy đủ (mặc định)
    So từng cặp: minimax -> ab cho thấy tác dụng của cắt tỉa; ab -> ab_ord
    tác dụng của sắp xếp nước; ab -> ab_tt tác dụng của bảng chuyển vị.

LUỒNG CHẠY (main)
    run_3x3()                 3x3 trống, 5 cấu hình, kiểm tra cùng điểm
    midgame(10, 8, seed=0)    10 thế cờ 9x9 giữa ván (cố định theo seed)
    run_9x9(..., 1..5)        mỗi độ sâu x mỗi cấu hình x mỗi thế cờ: đo,
                              lấy trung bình, kiểm tra cùng điểm TỪNG thế cờ
    ghi results/e1_nodes.json + report/tables/e1_3x3.tex, e1_9x9.tex

BẢNG SỐ VỪA LÀ KẾT QUẢ VỪA LÀ PHÉP KIỂM TRA
    Alpha-Beta (mọi bản) phải cho CÙNG ĐIỂM với Minimax ở mọi thế cờ. Lệch
    là dừng ngay với AssertionError (same_value): đó là lỗi thật trong
    Alpha-Beta / bảng chuyển vị, không được tắt kiểm tra.
"""
import argparse
import json
import random
import time
from pathlib import Path

from uctlab.agents.minimax import AlphaBetaAgent, MinimaxAgent
from uctlab.games.mnk import MNKState

# tên -> (lớp, tham số); thứ tự này là thứ tự cột trong bảng
CONFIGS = {
    "minimax":   (MinimaxAgent, {}),
    "ab":        (AlphaBetaAgent, {"ordering": False, "use_tt": False}),
    "ab_ord":    (AlphaBetaAgent, {"ordering": True, "use_tt": False}),
    "ab_tt":     (AlphaBetaAgent, {"ordering": False, "use_tt": True}),
    "ab_ord_tt": (AlphaBetaAgent, {"ordering": True, "use_tt": True}),
}
# Tên hiển thị trong bảng LaTeX (report viết tiếng Anh)
LABELS = {"minimax": "Minimax", "ab": "AB", "ab_ord": "AB+ord",
          "ab_tt": "AB+TT", "ab_ord_tt": "AB+ord+TT"}

# Độ sâu lớn nhất chạy trên 9x9. Đo trên máy nhóm, mỗi thế cờ:
#   Minimax d=4 cần ~73^4 = 28 triệu nút (vài phút)  -> dừng ở 3
#   AB không sắp xếp d=4 đã 1-5 triệu nút (5-16 s)    -> dừng ở 4
# (mỗi tầng nhân khoảng 73 lần vì bàn 9x9 sau 8 nước còn 73 ô trống)
MAX_DEPTH = {"minimax": 3, "ab": 4, "ab_tt": 4, "ab_ord": 5, "ab_ord_tt": 5}


# ----------------------------------------------------------- đo một lần
def measure(state, name, depth=None):
    """Một lần tìm nước bằng cấu hình `name`; không sửa `state`.

    Tạo agent MỚI mỗi lần: bảng chuyển vị (TT) của Alpha-Beta giữ lại giữa
    các lần select_move, dùng lại agent thì lần đo sau "ăn sẵn" kết quả lần
    trước -> số nút nhỏ giả tạo. Đưa state.clone() đúng quy ước: agent không
    được sửa bàn của người gọi. depth=None = duyệt hết cây.
    """
    cls, params = CONFIGS[name]
    agent = cls(depth=depth, **params)
    t0 = time.perf_counter()
    move = agent.select_move(state.clone())
    return {"nodes": agent.info["nodes"], "value": agent.info["value"],
            "move": move, "time": time.perf_counter() - t0}


def midgame(n, plies, seed, m=9, k=5):
    """n thế cờ m x m (k quân) sau `plies` nước ngẫu nhiên, chưa kết thúc.

    Dùng random.Random(seed) RIÊNG (không dùng `random` chung) để kết quả
    không phụ thuộc code khác có gọi random hay không -> cùng seed luôn ra
    đúng 10 thế cờ như nhau trên mọi máy. Vì sao đo thế giữa ván mà không đo
    bàn trống? Bàn trống đối xứng, ít đại diện cho lúc chơi thật; lấy trung
    bình 10 thế để một thế "may/rủi" không làm lệch kết quả.
    """
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        s = MNKState(m, m, k)
        for _ in range(plies):
            s.play(rng.choice(s.legal_moves()))
        if s.legal_moves():                    # bỏ thế đã hết ván (rất hiếm)
            out.append(s)
    return out


def same_value(cells):
    """Mọi cấu hình đã chạy phải ra CÙNG điểm (Alpha-Beta = Minimax).
    cells: {tên: {"value": ...} hoặc None}. None = cấu hình không chạy, bỏ qua."""
    values = {name: c["value"] for name, c in cells.items() if c is not None}
    if len(set(values.values())) > 1:
        raise AssertionError(f"các cấu hình ra điểm khác nhau: {values}")


# ------------------------------------------------------------- cả bảng
def run_3x3():
    """Bàn 3x3 trống, duyệt toàn cây, đủ 5 cấu hình. Trả {tên: kết quả đo}."""
    s = MNKState(3, 3, 3)
    cells = {name: measure(s, name) for name in CONFIGS}
    same_value(cells)
    return cells


def run_9x9(positions, depths, log=print):
    """{depth: {name: {"nodes": trung bình, "per_position": [...]} hoặc None}}.

    Mỗi ô (độ sâu d, cấu hình name) = trung bình trên mọi thế cờ. Giữ lại
    "per_position" (số liệu từng thế) trong JSON để sau này ai cần thì tính
    lại (vd trung vị). log=print để test truyền log=lambda *_: None cho khỏi in.
    """
    table = {}
    for d in depths:
        row = {}
        for name in CONFIGS:
            if d > MAX_DEPTH[name]:
                row[name] = None             # không chạy, bảng ghi "--"
                continue
            runs = [measure(s, name, d) for s in positions]
            row[name] = {"nodes": sum(r["nodes"] for r in runs) / len(runs),
                         "time": sum(r["time"] for r in runs) / len(runs),
                         "per_position": runs}
            log(f"9x9 d={d} {name:10s} {row[name]['nodes']:12.0f} nut"
                f"  {row[name]['time']:7.2f} s/the co")
        # Kiểm tra cùng điểm TỪNG thế cờ, không phải điểm trung bình (trung
        # bình bằng nhau chưa chắc từng thế bằng nhau). `c and ...` giữ
        # nguyên None nếu ô đó không chạy.
        for i in range(len(positions)):      # kiểm tra từng thế cờ
            same_value({n: c and c["per_position"][i] for n, c in row.items()})
        table[d] = row
    return table


# ---------------------------------------------------------- bảng LaTeX
def fmt(x):
    """1323700 -> "1{,}323{,}700";  None -> "--".
    Trong LaTeX, dấu phẩy bọc trong {,} không thêm khoảng trắng như dấu phẩy
    thường trong chế độ toán."""
    return "--" if x is None else f"{round(x):,}".replace(",", "{,}")


def latex_3x3(cells):
    """Bảng 3x3: số nút, mức giảm so với Minimax (vd 288x), thời gian."""
    base = cells["minimax"]["nodes"]
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\caption{Nodes searched on the empty $3\times3$ board"
             r" (full tree, all values $0$ = draw).",
             r"Reduction = Minimax nodes / nodes.}",
             r"\label{tab:e1-3x3}", r"\begin{tabular}{lrrr}", r"\toprule",
             r"Search & Nodes & Reduction & Time (s) \\", r"\midrule"]
    for name, c in cells.items():
        ratio = "--" if name == "minimax" else f"{base / c['nodes']:.0f}$\\times$"
        lines.append(f"{LABELS[name]} & {fmt(c['nodes'])} & {ratio}"
                     f" & {c['time']:.3f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def latex_9x9(table, n_pos, plies):
    """Bảng 9x9: mỗi hàng một độ sâu, mỗi cột một cấu hình. \\small và
    \\tabcolsep 3pt để 6 cột vừa một cột của khuôn IEEE."""
    names = list(CONFIGS)
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\caption{Mean nodes searched on $9\times9$, $k=5$, over",
             f"{n_pos} mid-game positions ({plies} random plies)."
             r" -- = not run (too slow).}",
             r"\label{tab:e1-9x9}", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{r" + "r" * len(names) + "}", r"\toprule",
             "$d$ & " + " & ".join(LABELS[n] for n in names) + r" \\",
             r"\midrule"]
    for d, row in table.items():
        cells = [fmt(row[n] and row[n]["nodes"]) for n in names]
        lines.append(f"{d} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------- chạy từ dòng lệnh
def main(argv=None):
    """Chạy cả E1 và ghi 3 file. argv=None: đọc tham số từ dòng lệnh;
    test truyền một list (vd ["--positions", "2"]) để chạy nhỏ, nhanh.

    Các tham số (đều có mặc định đúng như report):
      --positions 10   số thế cờ 9x9      --plies 8     số nước ngẫu nhiên
      --seed 0         seed sinh thế cờ   --max-depth 5 độ sâu lớn nhất thử
      --out            file JSON          --tex         thư mục bảng .tex
    """
    p = argparse.ArgumentParser(description="E1: bảng số nút Minimax/Alpha-Beta")
    p.add_argument("--positions", type=int, default=10, help="số thế cờ 9x9")
    p.add_argument("--plies", type=int, default=8, help="số nước ngẫu nhiên")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-depth", type=int, default=5)
    p.add_argument("--out", default="results/e1_nodes.json")
    p.add_argument("--tex", default="report/tables", help="thư mục ghi bảng .tex")
    a = p.parse_args(argv)

    # Luật m,n,k chạy bằng Numba: lần gọi ĐẦU TIÊN mất vài giây để biên dịch.
    # Đi trước 1 nước "khởi động" để thời gian biên dịch không bị cộng vào
    # lần đo đầu tiên (nếu không, cột giây của Minimax 3x3 sẽ sai).
    MNKState(9, 9, 5).play(0)                # chạy trước để Numba biên dịch xong
    t0 = time.perf_counter()
    cells = run_3x3()
    print(f"3x3: minimax {cells['minimax']['nodes']} nut,"
          f" ab_ord_tt {cells['ab_ord_tt']['nodes']} nut")
    positions = midgame(a.positions, a.plies, a.seed)
    table = run_9x9(positions, range(1, a.max_depth + 1))

    # JSON giữ TOÀN BỘ số liệu thô (cả từng thế cờ) để ai cũng đối chiếu
    # được. Khoá độ sâu đổi sang chuỗi ("1".."5") vì khoá JSON phải là chuỗi.
    data = {"name": "e1_nodes", "positions": a.positions, "plies": a.plies,
            "seed": a.seed, "max_depth": MAX_DEPTH, "3x3": cells,
            "9x9": {str(d): row for d, row in table.items()},
            "wall_time": time.perf_counter() - t0}
    # Mọi file ghi bằng encoding="utf-8": trên Windows mặc định không phải UTF-8
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(data, indent=1), encoding="utf-8")
    tex = Path(a.tex)
    tex.mkdir(parents=True, exist_ok=True)
    (tex / "e1_3x3.tex").write_text(latex_3x3(cells), encoding="utf-8")
    (tex / "e1_9x9.tex").write_text(latex_9x9(table, a.positions, a.plies),
                                    encoding="utf-8")
    print(f"da ghi {a.out}, {tex / 'e1_3x3.tex'}, {tex / 'e1_9x9.tex'}"
          f" ({data['wall_time']:.0f} s)")


if __name__ == "__main__":
    main()
