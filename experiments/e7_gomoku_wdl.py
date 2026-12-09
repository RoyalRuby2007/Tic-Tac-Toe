"""E7: bảng thắng/hoà/thua của MCTS trên bàn 5 quân (9x9, k=5).

Đề yêu cầu phần Kết quả có "bảng thắng/hoà/thua của MCTS (3x3 và bàn 5 quân)".
3x3 đã có ở E2. Ở đây: FastMCTS đấu 3 đối thủ cổ điển, 100 ván mỗi cặp,
2 nước khai cuộc ngẫu nhiên, Arena tự đổi màu.

    MCTS (hàng)   random rollout 1 000 / 5 000 / 20 000 vòng,
                  rollout pattern (Thảo Hương) 1 000 vòng,
                  hàm giá trị (E6) 1 000 / 5 000 vòng
    đối thủ (cột) Random, Alpha-Beta độ sâu 2, Alpha-Beta độ sâu 3
                  (sắp xếp nước + bảng chuyển vị + hàm lượng giá cửa sổ k ô)

Ghi thêm thời gian trung bình mỗi nước của hai bên, vì "mạnh hơn" chỉ có
nghĩa khi biết mỗi bên được bao nhiêu thời gian. Cuối cùng: Alpha-Beta độ
sâu 3 đấu độ sâu 2 (100 ván), để kiểm "MCTS đấu d3 tốt hơn đấu d2" không
phải do lỗi ở bản sâu hơn.

Chạy:  uv run python -m experiments.e7_gomoku_wdl --workers 4
Ghi results/e7_gomoku_wdl.json ({"rows": [...], "ab_d3_vs_d2": {...}}),
report/tables/e7.tex.
"""
import argparse
import json
from pathlib import Path

from experiments.e3_c_sweep import GOMOKU
from uctlab.agents.spec import AgentSpec
from uctlab.arena import play_match

MCTS = [("random", 1000), ("random", 5000), ("random", 20000),
        ("pattern", 1000), ("value", 1000), ("value", 5000)]
OPPONENTS = {"Random": AgentSpec("random"),
             "AB d2": AgentSpec("alphabeta", depth=2),
             "AB d3": AgentSpec("alphabeta", depth=3)}


def ms_per_move(games, key):
    """Thời gian trung bình mỗi nước (ms) của bên `key` ("a" hoặc "b")."""
    total = sum(g[f"time_{key}"] for g in games)
    moves = 0
    for g in games:           # length = số nước sau khai cuộc, X đi trước
        a_moves = (g["length"] + (1 if g["a_is_x"] else 0)) // 2
        moves += a_moves if key == "a" else g["length"] - a_moves
    return 1000 * total / max(moves, 1)


def run(games=100, workers=1, log=print):
    rows = []
    for rollout, it in MCTS:
        for name, opp in OPPONENTS.items():
            r = play_match(GOMOKU, AgentSpec("fast_mcts", iterations=it, rollout=rollout),
                           opp, games, seed=0, opening_plies=2, workers=workers)
            row = {"rollout": rollout, "iterations": it, "opponent": name,
                   "wins": r["a_wins"], "draws": r["draws"], "losses": r["a_losses"],
                   "ms_mcts": ms_per_move(r["games"], "a"),
                   "ms_opp": ms_per_move(r["games"], "b")}
            rows.append(row)
            log(f"MCTS {rollout:<6} {it:>5} vs {name:<6}: {row['wins']:>3}-{row['draws']}-"
                f"{row['losses']:<3} ({row['ms_mcts']:.1f} / {row['ms_opp']:.1f} ms moi nuoc)")
    return rows


def latex(rows):
    names = list(OPPONENTS)
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\caption{E7: wins--draws--losses of FastMCTS on $9\times9$, $k=5$"
             r" (100 games per cell, colours alternated, two random opening"
             r" moves). AB: Alpha-Beta with move ordering, transposition table"
             r" and the window evaluation. Last row: mean time per move.}",
             r"\label{tab:e7}", r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{lr" + "c" * len(names) + "}", r"\toprule",
             r"Simulation & Iter. & " + " & ".join(names) + r" \\", r"\midrule"]
    for rollout, it in MCTS:
        cells = []
        for n in names:
            r = next(x for x in rows if x["rollout"] == rollout
                     and x["iterations"] == it and x["opponent"] == n)
            cells.append(f"{r['wins']}--{r['draws']}--{r['losses']}")
        lines.append(f"{rollout} & {it:,} & ".replace(",", "{,}") + " & ".join(cells) + r" \\")
    lines.append(r"\midrule")
    ms = []
    for n in names:
        ms.append(f"{max(x['ms_opp'] for x in rows if x['opponent'] == n):.1f}")
    lines.append(r"\multicolumn{2}{l}{Opponent ms/move (max)} & " + " & ".join(ms) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description="E7: thang/hoa/thua tren ban 5 quan")
    p.add_argument("--games", type=int, default=100)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--out", default="results/e7_gomoku_wdl.json")
    p.add_argument("--tex", default="report/tables/e7.tex")
    a = p.parse_args(argv)
    rows = run(a.games, a.workers)
    r = play_match(GOMOKU, OPPONENTS["AB d3"], OPPONENTS["AB d2"], a.games, seed=0,
                   opening_plies=2, workers=a.workers)
    check = {"wins": r["a_wins"], "draws": r["draws"], "losses": r["a_losses"]}
    print(f"AB d3 vs AB d2: {check['wins']}-{check['draws']}-{check['losses']}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"rows": rows, "ab_d3_vs_d2": check}, indent=1),
                           encoding="utf-8")
    Path(a.tex).parent.mkdir(parents=True, exist_ok=True)
    Path(a.tex).write_text(latex(rows), encoding="utf-8")
    print("da ghi", a.out, a.tex)


if __name__ == "__main__":
    main()
