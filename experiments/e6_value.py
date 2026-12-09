"""E6: hàm giá trị thay rollout, so với 3 rollout (random/heuristic/pattern).

Bàn 9x9, k=5. Agent A = FastMCTS(rollout=p) đấu đối thủ CỐ ĐỊNH
FastMCTS(rollout=random, 1000 vòng), 100 ván, 2 nước khai cuộc, seed 1
(seed 0 đã dùng để chọn SCALE của hàm giá trị, nên không dùng lại).

(a) CÙNG SỐ VÒNG: mọi p đều 1000 vòng.
(b) CÙNG THỜI GIAN: mỗi p được số vòng sao cho một nước tốn bằng thời gian
    random cần cho 5000 vòng. Thời gian một vòng KHÔNG cố định (đổi theo độ
    đầy của bàn và độ sâu của cây, mỗi cách mô phỏng một kiểu), nên số vòng
    được hiệu chỉnh bằng ván thật: đoán n từ ms/nước ở (a), đấu thử 20 ván
    (seed 2), nhân n với (ms mục tiêu / ms đo được), lặp 3 lần.
    Thời gian phụ thuộc máy: máy khác sẽ ra số vòng hơi khác; JSON ghi lại
    số vòng đã dùng và ms/nước thật của trận chính.

Chạy:  uv run python -m experiments.e6_value --workers 4
Ghi results/e6_value.json, report/tables/e6.tex.
"""
import argparse
import json
from pathlib import Path

from experiments.e3_c_sweep import GOMOKU
from experiments.plots import score_ci
from uctlab.agents.spec import AgentSpec
from uctlab.arena import play_match

POLICIES = ["random", "heuristic", "pattern", "value"]
REFERENCE = AgentSpec("fast_mcts", iterations=1000)
BUDGET = 5000            # cùng thời gian = thời gian random chạy 5000 vòng


def match(policy, iterations, games, workers, seed=1):
    r = play_match(GOMOKU, AgentSpec("fast_mcts", iterations=iterations, rollout=policy),
                   REFERENCE, games, seed=seed, opening_plies=2, workers=workers)
    # "length" = số nước SAU khai cuộc (2 nước, nên X đi trước): A cầm X đi
    # (length + 1) // 2 nước, cầm O đi length // 2 nước.
    moves = sum((g["length"] + (1 if g["a_is_x"] else 0)) // 2 for g in r["games"])
    score, ci = score_ci(r)
    return {"iterations": iterations, "wins": r["a_wins"], "draws": r["draws"],
            "losses": r["a_losses"], "score": score, "ci": ci,
            "ms_per_move": 1000 * sum(g["time_a"] for g in r["games"]) / max(moves, 1)}


def run(games=100, workers=1, log=print):
    data = {"rates": {}, "same_iter": {}, "same_time": {}}
    for p in POLICIES:
        data["same_iter"][p] = m = match(p, 1000, games, workers)
        data["rates"][p] = 1000 / (m["ms_per_move"] / 1000)   # vòng / giây
        log(f"cung so vong  {p:<9} 1000 vong: {m['wins']}-{m['draws']}-{m['losses']}"
            f"  diem {m['score']:.2f}  {m['ms_per_move']:.2f} ms/nuoc")
    ms = {p: data["same_iter"][p]["ms_per_move"] for p in POLICIES}
    target = match("random", BUDGET, 20, workers, seed=2)["ms_per_move"]
    log(f"muc tieu: {target:.2f} ms/nuoc (random {BUDGET} vong, 20 van thu)")
    for p in POLICIES:
        it = BUDGET
        if p != "random":
            it = max(1, round(BUDGET * ms["random"] / ms[p]))
            for _ in range(3):
                got = match(p, it, 20, workers, seed=2)["ms_per_move"]
                it = max(1, round(it * target / got))
            log(f"  hieu chinh {p:<9} -> {it} vong")
        data["same_time"][p] = m = match(p, it, games, workers)
        log(f"cung thoi gian {p:<9} {it:>5} vong: {m['wins']}-{m['draws']}-{m['losses']}"
            f"  diem {m['score']:.2f}  {m['ms_per_move']:.2f} ms/nuoc")
    return data


def latex(data):
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\caption{E6: simulation step of FastMCTS on $9\times9$, $k=5$,"
             r" against a fixed FastMCTS (random rollout, 1000 iterations);"
             r" 100 games, colours alternated. Same time: iterations chosen so"
             r" that each agent gets the time random needs for 5000 iterations;"
             r" it./s and ms (mean time per move) measured in these games.}",
             r"\label{tab:e6}", r"\setlength{\tabcolsep}{2.5pt}",
             r"\begin{tabular}{lrcrcr}", r"\toprule",
             r" & & 1000 it. & \multicolumn{3}{c}{Same time} \\",
             r"Simulation & it./s & Score & Iter. & Score & ms \\", r"\midrule"]
    for p in POLICIES:
        a, b = data["same_iter"][p], data["same_time"][p]
        lines.append(f"{p} & {data['rates'][p]:,.0f} & {a['score']:.2f} $\\pm$ {a['ci']:.2f}"
                     f" & {b['iterations']} & {b['score']:.2f} $\\pm$ {b['ci']:.2f}"
                     f" & {b['ms_per_move']:.1f} \\\\".replace(",", "{,}"))
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description="E6: ham gia tri thay rollout")
    p.add_argument("--games", type=int, default=100)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--out", default="results/e6_value.json")
    p.add_argument("--tex", default="report/tables/e6.tex")
    p.add_argument("--skip-run", action="store_true",
                   help="chi viet lai bang tu file --out da co")
    a = p.parse_args(argv)
    if a.skip_run:
        data = json.loads(Path(a.out).read_text(encoding="utf-8"))
    else:
        data = run(a.games, a.workers)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(data, indent=1), encoding="utf-8")
    Path(a.tex).parent.mkdir(parents=True, exist_ok=True)
    Path(a.tex).write_text(latex(data), encoding="utf-8")
    print("da ghi", a.out, a.tex)


if __name__ == "__main__":
    main()
