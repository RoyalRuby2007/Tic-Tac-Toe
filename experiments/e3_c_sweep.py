"""E3: quét hằng số khám phá c và số vòng lặp.

Bàn 9x9, k=5 (tic-tac-toe 5 quân). Agent A = FastMCTS(c, iterations) đấu với
một đối thủ CỐ ĐỊNH: FastMCTS(c=1.4, 1000 vòng). Mỗi điểm 100 ván, 2 nước
khai cuộc ngẫu nhiên; Arena tự đổi màu (ván 2i, 2i+1 cùng khai cuộc, đổi X/O).

Kiểm tra sẵn có: điểm (c=1.4, 1000 vòng) là A tự đấu với chính mình, phải
quanh 0.5.

Chạy:  uv run python -m experiments.e3_c_sweep --workers 4
Ghi results/e3_c<c>_it<n>.json (một file một điểm), report/figures/e3.{pdf,png},
report/tables/e3.tex.
"""
import argparse
from functools import partial
from pathlib import Path

from experiments.plots import load_results, plot_win_rate, score_ci
from uctlab.agents.spec import AgentSpec
from uctlab.arena import play_match
from uctlab.games.mnk import MNKState

GOMOKU = partial(MNKState, 9, 9, 5)
CS = [0.5, 1.0, 1.4, 2.0]
LEVELS = [100, 200, 500, 1000, 2000, 5000]
REFERENCE = AgentSpec("fast_mcts", iterations=1000, c=1.4)


def run(cs=CS, levels=LEVELS, games=100, workers=1, out_dir="results"):
    for c in cs:
        for it in levels:
            r = play_match(GOMOKU, AgentSpec("fast_mcts", iterations=it, c=c),
                           REFERENCE, games, seed=0, opening_plies=2,
                           workers=workers, name=f"e3_c{c}_it{it}", out_dir=out_dir)
            print(f"c={c:<4} {it:>5} vong: {r['a_wins']:>3}-{r['draws']}-"
                  f"{r['a_losses']:<3} diem {r['a_score']:.2f}", flush=True)


def latex(results):
    table = {}
    for r in results:
        a = r["agent_a"]
        table[(a["c"], a["iterations"])] = score_ci(r)
    cs = sorted({c for c, _ in table})
    its = sorted({i for _, i in table})
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\caption{E3: score of FastMCTS$(c,\,n)$ against a fixed"
             r" FastMCTS$(c=1.4,\,1000)$ on $9\times9$, $k=5$; 100 games per"
             r" cell, colours alternated, $\pm$ is the 95\% interval.}",
             r"\label{tab:e3}", r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{r" + "c" * len(cs) + "}", r"\toprule",
             r"Iter. & " + " & ".join(f"$c={c:g}$" for c in cs) + r" \\",
             r"\midrule"]
    for it in its:
        cells = []
        for c in cs:
            m, h = table[(c, it)]
            cells.append(f"{m:.2f} $\\pm$ {h:.2f}")
        lines.append(f"{it} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description="E3: quet c x so vong")
    p.add_argument("--games", type=int, default=100)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--out-dir", default="results")
    p.add_argument("--skip-run", action="store_true",
                   help="chi ve lai tu results/e3_*.json da co")
    a = p.parse_args(argv)
    if not a.skip_run:
        run(games=a.games, workers=a.workers, out_dir=a.out_dir)
    rs = load_results(f"{a.out_dir}/e3_*.json")
    plot_win_rate(rs, x="agent_a.iterations", group="agent_a.c",
                  out="report/figures/e3", logx=True, group_label="c",
                  xlabel="iterations of agent A",
                  title="E3: score vs FastMCTS(c=1.4, 1000 it.)")
    Path("report/tables").mkdir(parents=True, exist_ok=True)
    Path("report/tables/e3.tex").write_text(latex(rs), encoding="utf-8")
    print("da ghi report/figures/e3.pdf, e3.png, report/tables/e3.tex")


if __name__ == "__main__":
    main()