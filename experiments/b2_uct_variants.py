"""Bonus B2/B3: biến thể của công thức UCT.

Bàn 9x9, k=5. Agent A = FastMCTS(formula=f, c, 1000 vòng) đấu đối thủ CỐ ĐỊNH
FastMCTS(ucb1, c=1.4, 1000 vòng); 100 ván, 2 nước khai cuộc, đổi màu.
Mỗi công thức thử c = 0.5 và 1.4 (thang đo của số hạng khám phá mỗi công
thức một khác, một giá trị c duy nhất sẽ không công bằng). UCB1-Tuned không
có c. Cũng đo tốc độ (vòng/giây) trên 60 thế giữa ván.

    ucb1     Q + c sqrt(ln Np / N)
    no_sqrt  Q + c ln Np / N
    no_ln    Q + c sqrt(Np / N)
    tuned    Q + sqrt(ln Np / N * min(1/4, V)),  V = phương sai + sqrt(2 ln Np / N)
    puct     Q + c P sqrt(Np) / (1 + N),  P tỉ lệ với (cell_score + 1)
    rave     (1-b) Q + b Q_AMAF + c sqrt(ln Np / N),  b = sqrt(k / (3 Np + k))

Chạy:  uv run python -m experiments.b2_uct_variants --workers 4
Ghi results/b2_uct_variants.json, report/tables/b2.tex.
"""
import argparse
import json
import time
from pathlib import Path

from experiments.e3_c_sweep import GOMOKU
from experiments.e4_e5 import midgame
from experiments.plots import score_ci
from uctlab.agents.fast_mcts import FORMULA_ID, search
from uctlab.agents.spec import AgentSpec
from uctlab.arena import play_match

FORMULAS = ["ucb1", "no_sqrt", "no_ln", "tuned", "puct", "rave"]
CS = [0.5, 1.4]
REFERENCE = AgentSpec("fast_mcts", iterations=1000, c=1.4)


def speed(formula, positions, iterations=2000):
    s0 = positions[0]
    search(s0.board, s0.k, s0.player, 50, 1.4, 0, 64.0, FORMULA_ID[formula])
    t = time.perf_counter()
    for s in positions:
        search(s.board, s.k, s.player, iterations, 1.4, 0, 64.0, FORMULA_ID[formula])
    return iterations * len(positions) / (time.perf_counter() - t)


def run(games=100, workers=1, log=print):
    positions = midgame()
    data = {"rates": {}, "matches": []}
    for f in FORMULAS:
        data["rates"][f] = speed(f, positions)
        for c in ([1.4] if f == "tuned" else CS):
            r = play_match(GOMOKU, AgentSpec("fast_mcts", iterations=1000, c=c, formula=f),
                           REFERENCE, games, seed=0, opening_plies=2, workers=workers)
            score, ci = score_ci(r)
            data["matches"].append({"formula": f, "c": c, "wins": r["a_wins"],
                                    "draws": r["draws"], "losses": r["a_losses"],
                                    "score": score, "ci": ci})
            log(f"{f:<8} c={c:<4} {r['a_wins']:>3}-{r['draws']}-{r['a_losses']:<3}"
                f" diem {score:.2f} +- {ci:.2f}   ({data['rates'][f]:,.0f} vong/giay)")
    return data


def latex(data):
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\caption{UCT variants (FastMCTS, 1000 iterations) against"
             r" FastMCTS(UCB1, $c=1.4$, 1000) on $9\times9$, $k=5$; 100 games,"
             r" colours alternated; $\pm$ is the 95\% interval."
             r" UCB1-Tuned has no $c$.}",
             r"\label{tab:b2}", r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{lrcc}", r"\toprule",
             r"Formula & it./s & $c=0.5$ & $c=1.4$ \\", r"\midrule"]
    names = {"ucb1": "UCB1", "no_sqrt": r"no $\sqrt{\cdot}$", "no_ln": r"no $\ln$",
             "tuned": "UCB1-Tuned", "puct": "PUCT", "rave": "UCT-RAVE"}
    for f in FORMULAS:
        cell = {m["c"]: f"{m['score']:.2f} $\\pm$ {m['ci']:.2f}"
                for m in data["matches"] if m["formula"] == f}
        rate = f"{data['rates'][f]:,.0f}".replace(",", "{,}")
        lines.append(f"{names[f]} & {rate} & {cell.get(0.5, '--')} & {cell[1.4]} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description="B2: bien the UCT")
    p.add_argument("--games", type=int, default=100)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--out", default="results/b2_uct_variants.json")
    p.add_argument("--tex", default="report/tables/b2.tex")
    a = p.parse_args(argv)
    data = run(a.games, a.workers)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(data, indent=1), encoding="utf-8")
    Path(a.tex).parent.mkdir(parents=True, exist_ok=True)
    Path(a.tex).write_text(latex(data), encoding="utf-8")
    print("da ghi", a.out, a.tex)


if __name__ == "__main__":
    main()
