"""E4: bảng W, N, W/N ở gốc thế cờ ví dụ.  E5: chọn nước theo max N hay max W/N.

E4  Thế cờ trong đề (OX. / .O. / X.., X đi; đáp án c1). MCTS bản Python
    (4 bước rõ ràng) chạy 1 000 và 5 000 vòng, seed 0. Mỗi con của gốc:
    N, W, W/N và giá trị UCT lúc kết thúc.
E5  Hai cách chọn nước sau khi tìm kiếm xong (tham số final của MCTS):
      max_n   con được thăm nhiều nhất (mặc định)
      max_wn  con có tỉ lệ thắng W/N cao nhất
    (a) 3x3: số thế cờ (trong 4 520) mỗi cách chọn sai, cộng trên 3 seed.
    (b) 9x9, k=5: hai bản MCTS chỉ khác `final` đấu nhau 100 ván mỗi mức vòng.
    (c) 9x9: trên 60 thế cờ giữa ván, đếm bao nhiêu lần N lớn nhất bị HOÀ
        (nhiều con cùng N) và bao nhiêu lần hai cách chọn khác nhau.

Chạy:  uv run python -m experiments.e4_e5
Ghi results/e4_e5.json, report/tables/e4.tex, report/tables/e5.tex.
"""
import argparse
import json
import math
import random
from functools import partial
from pathlib import Path

import numpy as np

from experiments.e2_never_lose import all_positions, blunders
from uctlab.agents.fast_mcts import FastMCTSAgent
from uctlab.agents.mcts import MCTSAgent
from uctlab.agents.spec import AgentSpec
from uctlab.arena import play_match
from uctlab.games.base import ONGOING
from uctlab.games.mnk import MNKState

EXAMPLE = ["OX.", ".O.", "X.."]
GOMOKU = partial(MNKState, 9, 9, 5)


def e4(iterations=(1000, 5000), c=1.4, seed=0):
    out = {}
    for it in iterations:
        s = MNKState.from_rows(EXAMPLE)
        agent = MCTSAgent(iterations=it, c=c, seed=seed)
        move = s.move_str(agent.select_move(s.clone()))
        rows = agent.info["root"]
        for r in rows:
            r["UCT"] = r["Q"] + c * math.sqrt(math.log(it) / r["N"])
        out[it] = {"move": move, "rows": rows}
    return out


def e5_small(levels=(10, 50, 100, 200, 500, 1000, 2000), seeds=3):
    positions = all_positions()
    return {it: {f: sum(blunders(positions, it, sd, f) for sd in range(seeds))
                 for f in ("max_n", "max_wn")} for it in levels}


def midgame(n=60, seed=0):
    rng, out = random.Random(seed), []
    while len(out) < n:
        s = GOMOKU()
        for _ in range(rng.randrange(2, 20)):
            s.play(rng.choice(s.legal_moves()))
        if s.result() == ONGOING:
            out.append(s)
    return out


def e5_ties(levels=(100, 500, 2000, 5000)):
    positions = midgame()
    out = {}
    for it in levels:
        ties = differ = 0
        for j, s in enumerate(positions):
            a = FastMCTSAgent(iterations=it, seed=j)
            a.select_move(s.clone())
            n = np.array([ch.N for ch in a.root.children])
            w = np.array([ch.W for ch in a.root.children])
            ties += int((n == n.max()).sum() > 1)
            differ += int(np.argmax(n) != np.argmax(w / n))
        out[it] = {"positions": len(positions), "ties": ties, "differ": differ}
    return out


def e5_match(levels=(100, 200, 500, 1000, 2000, 5000), games=100, workers=1):
    out = {}
    for it in levels:
        r = play_match(GOMOKU, AgentSpec("fast_mcts", iterations=it, final="max_wn"),
                       AgentSpec("fast_mcts", iterations=it), games, seed=0,
                       opening_plies=2, workers=workers)
        out[it] = {k: r[k] for k in ("a_wins", "draws", "a_losses", "a_score")}
    return out


def latex_e4(table):
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\caption{E4: statistics of the root children in the example"
             r" position (X to move), Python MCTS, $c=1.4$, seed 0."
             r" UCT is $W/N + c\sqrt{\ln N_{\mathrm{root}}/N}$ at the end.}",
             r"\label{tab:e4}", r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{lrrrr@{\hskip 10pt}rrrr}", r"\toprule"]
    its = list(table)
    lines.append(" & " + " & ".join(
        rf"\multicolumn{{4}}{{c}}{{{it} iterations}}" for it in its) + r" \\")
    lines.append("Move & " + " & ".join(["$N$ & $W$ & $W/N$ & UCT"] * len(its)) + r" \\")
    lines.append(r"\midrule")
    by_move = [{r["move"]: r for r in table[it]["rows"]} for it in its]
    for move in [r["move"] for r in table[its[0]]["rows"]]:
        cells = []
        for b in by_move:
            r = b[move]
            cells.append(f"{r['N']} & {r['W']:g} & {r['Q']:.3f} & {r['UCT']:.3f}")
        lines.append(f"{move} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def latex_e5(small, ties, match):
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\caption{E5: final move by max $N$ or by max $W/N$. Left:"
             r" $3\times3$ blunders (positions out of 4{,}520, summed over 3"
             r" seeds). Right: $9\times9$, $k=5$: max-$W/N$ agent against"
             r" max-$N$ agent (100 games, score of max $W/N$), and over 60"
             r" mid-game positions how often the largest $N$ is tied and how"
             r" often the two rules pick different moves.}",
             r"\label{tab:e5}", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{rrr@{\hskip 12pt}rrrr}", r"\toprule",
             r"\multicolumn{3}{c}{$3\times3$ blunders} &"
             r" \multicolumn{4}{c}{$9\times9$} \\",
             r"Iter. & max $N$ & max $W/N$ & Iter. & Score & Tied & Differ \\",
             r"\midrule"]
    left = [(it, v["max_n"], v["max_wn"]) for it, v in small.items()]
    right = [(it, m["a_score"], ties.get(it)) for it, m in match.items()]
    for i in range(max(len(left), len(right))):
        l = " & ".join(str(x) for x in left[i]) if i < len(left) else " & & "
        if i < len(right):
            it, score, t = right[i]
            tie = f"{t['ties']} & {t['differ']}" if t else "-- & --"
            r = f"{it} & {score:.2f} & {tie}"
        else:
            r = " & & & "
        lines.append(f"{l} & {r} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description="E4 + E5")
    p.add_argument("--games", type=int, default=100)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--out", default="results/e4_e5.json")
    p.add_argument("--tex-dir", default="report/tables")
    a = p.parse_args(argv)

    t4 = e4()
    for it, v in t4.items():
        print(f"E4 {it} vong -> {v['move']}: " + ", ".join(
            f"{r['move']} N={r['N']} W/N={r['Q']:.3f}" for r in v["rows"]))
    small = e5_small()
    print("E5 3x3 so the co sai (max_n, max_wn):",
          {it: (v["max_n"], v["max_wn"]) for it, v in small.items()})
    ties = e5_ties()
    print("E5 9x9 hoa N / khac nhau (tren 60 the):",
          {it: (v["ties"], v["differ"]) for it, v in ties.items()})
    match = e5_match(games=a.games, workers=a.workers)
    print("E5 9x9 max_wn vs max_n:",
          {it: f"{m['a_wins']}-{m['draws']}-{m['a_losses']}" for it, m in match.items()})

    data = {"e4": t4, "e5_small": small, "e5_ties": ties, "e5_match": match}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(data, indent=1), encoding="utf-8")
    d = Path(a.tex_dir)
    d.mkdir(parents=True, exist_ok=True)
    (d / "e4.tex").write_text(latex_e4(t4), encoding="utf-8")
    (d / "e5.tex").write_text(latex_e5(small, ties, match), encoding="utf-8")
    print("da ghi", a.out, d / "e4.tex", d / "e5.tex")


if __name__ == "__main__":
    main()
