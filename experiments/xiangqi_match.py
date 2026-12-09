"""Cờ tướng: MCTS đấu Alpha-Beta (đề: ">= 50 ván, đổi lượt").

Mỗi trận 50 ván, 2 nước khai cuộc ngẫu nhiên (theo cặp), Arena tự đổi màu.
    ab1q_ab1      Alpha-Beta d1 + quiescence  vs  Alpha-Beta d1   (quiescence có ích?)
    ab2q_ab2      Alpha-Beta d2 + quiescence  vs  Alpha-Beta d2
    mcts_random   MCTS (Python) 100 vòng      vs  Random
    mcts_ab1q     MCTS (Python) 100 vòng      vs  Alpha-Beta d1 + quiescence
MCTS bản Numba chỉ chơi m,n,k, nên cờ tướng dùng bản Python; rollout ngẫu
nhiên tới hết ván (tối đa 200 nước) nên mỗi vòng tốn khoảng 15 ms:
100 vòng ~ 1.4 s mỗi nước. Vì vậy chỉ thử 100 vòng.

Chạy:  uv run python -m experiments.xiangqi_match --workers 4
       (--only mcts_ab1q để chạy một trận)
Ghi results/xq_<tên>.json (một file một trận), report/tables/xiangqi.tex.
"""
import argparse
import json
from pathlib import Path

from uctlab.agents.spec import AgentSpec
from uctlab.arena import play_match
from uctlab.games.xiangqi import XiangqiState

AB1Q = AgentSpec("alphabeta", depth=1, quiescence=True)
AB2Q = AgentSpec("alphabeta", depth=2, quiescence=True)
MCTS = AgentSpec("mcts", iterations=100)
MATCHES = {
    "ab1q_ab1": (AB1Q, AgentSpec("alphabeta", depth=1)),
    "ab2q_ab2": (AB2Q, AgentSpec("alphabeta", depth=2)),
    "mcts_random": (MCTS, AgentSpec("random")),
    "mcts_ab1q": (MCTS, AB1Q),
}
LABELS = {"ab1q_ab1": r"AB $d{=}1$+q vs AB $d{=}1$",
          "ab2q_ab2": r"AB $d{=}2$+q vs AB $d{=}2$",
          "mcts_random": r"MCTS$_{100}$ vs Random",
          "mcts_ab1q": r"MCTS$_{100}$ vs AB $d{=}1$+q"}


def sec_per_move(games, key):
    """Giây mỗi nước của bên `key` ("a"/"b"). length = số nước sau khai cuộc;
    khai cuộc 2 nước nên X (Đỏ) vẫn đi trước."""
    moves = 0
    for g in games:
        a = (g["length"] + (1 if g["a_is_x"] else 0)) // 2
        moves += a if key == "a" else g["length"] - a
    return sum(g[f"time_{key}"] for g in games) / max(moves, 1)


def run(names, games=50, workers=1, out_dir="results"):
    for name in names:
        a, b = MATCHES[name]
        r = play_match(XiangqiState, a, b, games, seed=0, opening_plies=2,
                       workers=workers, name=f"xq_{name}", out_dir=out_dir)
        print(f"{name:<12} {r['a_wins']}-{r['draws']}-{r['a_losses']}  "
              f"({sec_per_move(r['games'], 'a'):.2f} / {sec_per_move(r['games'], 'b'):.2f}"
              f" s moi nuoc)", flush=True)


def latex(out_dir="results"):
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\caption{Xiangqi: 50 games per match, two random opening moves,"
             r" colours alternated. q: quiescence search. W--D--L of the first"
             r" agent; s/move: mean seconds per move of each side.}",
             r"\label{tab:xiangqi}", r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{lcc}", r"\toprule",
             r"Match & W--D--L & s/move \\", r"\midrule"]
    for name in MATCHES:
        f = Path(out_dir) / f"xq_{name}.json"
        if not f.exists():
            continue
        r = json.loads(f.read_text(encoding="utf-8"))
        lines.append(f"{LABELS[name]} & {r['a_wins']}--{r['draws']}--{r['a_losses']} & "
                     f"{sec_per_move(r['games'], 'a'):.2f} / "
                     f"{sec_per_move(r['games'], 'b'):.2f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description="Co tuong: MCTS vs Alpha-Beta")
    p.add_argument("--games", type=int, default=50)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--only", nargs="*", choices=list(MATCHES), default=list(MATCHES))
    p.add_argument("--skip-run", action="store_true", help="chi viet lai bang")
    a = p.parse_args(argv)
    if not a.skip_run:
        run(a.only, a.games, a.workers)
    Path("report/tables").mkdir(parents=True, exist_ok=True)
    Path("report/tables/xiangqi.tex").write_text(latex(), encoding="utf-8")
    print("da ghi report/tables/xiangqi.tex")


if __name__ == "__main__":
    main()
