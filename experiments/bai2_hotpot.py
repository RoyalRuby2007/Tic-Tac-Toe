"""Bài 2: xếp mẻ nấu cho bếp quán lẩu - so FIFO, SPT, A* (Thảo Hương).

Mô hình (uctlab/scheduling): một bếp; đơn đến theo thời gian; một mẻ nấu 1
đơn hoặc ghép 2 đơn CÙNG MÓN, thời gian nấu theo món (MENU). Mỗi khi bếp
rảnh, chính sách chọn mẻ tiếp theo trong các đơn ĐÃ ĐẾN.

(a) Luồng đơn: thời gian giữa hai đơn ~ mũ với tốc độ `rate` đơn/phút
    (làm tròn xuống phút), món chọn đều. Mỗi tốc độ 30 luồng x 40 đơn,
    cùng luồng cho cả ba chính sách. Đo thời gian chờ = lúc xong món - lúc
    gọi: trung bình, phân vị 95, lớn nhất; tỉ lệ đơn được ghép; thời gian
    máy tính của chính sách.
(b) Tối ưu: 300 hàng chờ tĩnh (<= 8 đơn), so chi phí khi nấu mẻ A* chọn
    trước với chi phí tối ưu tìm bằng vét cạn.
(c) Thời gian một lần A* chọn mẻ theo số đơn đang chờ (6..14 đơn).

Chạy:  uv run python -m experiments.bai2_hotpot
Ghi results/bai2_hotpot.json, report/tables/bai2.tex.
"""
import argparse
import json
import random
import time
from pathlib import Path

from uctlab.scheduling.astar import AStar
from uctlab.scheduling.model import MENU, Order
from uctlab.scheduling.policies import FIFO, ShortestFirst
from uctlab.scheduling.simulator import KitchenSimulator

POLICIES = {"FIFO": FIFO, "SPT": ShortestFirst, "A*": AStar}
RATES = [0.3, 0.5, 0.8]
STREAMS, ORDERS = 30, 40


def stream(rate, seed, n=ORDERS):
    rng = random.Random(seed)
    t, out = 0.0, []
    for i in range(n):
        t += rng.expovariate(rate)
        out.append(Order(f"d{i}", int(t), rng.choice(list(MENU))))
    return out


def evaluate(rate, streams=STREAMS):
    out = {}
    for name, cls in POLICIES.items():
        waits, paired, calls, seconds = [], 0, 0, 0.0
        for sd in range(streams):
            orders = stream(rate, sd)
            arrival = {o.id: o.arrival for o in orders}
            t = time.perf_counter()
            plan = KitchenSimulator().run(orders, cls())
            seconds += time.perf_counter() - t
            calls += len(plan)
            for b in plan:
                waits += [b.end - arrival[i] for i in b.ids]
                paired += len(b.ids) if len(b.ids) == 2 else 0
        waits.sort()
        out[name] = {"mean_wait": sum(waits) / len(waits),
                     "p95_wait": waits[int(0.95 * (len(waits) - 1))],
                     "max_wait": waits[-1],
                     "paired_pct": 100 * paired / len(waits),
                     "ms_per_decision": 1000 * seconds / calls}
    return out


def optimality(trials=300, seed=0):
    from tests.test_hotpot import best_cost   # vét cạn dùng chung với test
    rng = random.Random(seed)
    ok = 0
    for _ in range(trials):
        n = rng.randint(1, 8)
        q = tuple(Order(f"d{i}", 0, rng.choice(list(MENU))) for i in range(n))
        first = AStar().choose(q)
        rest = tuple(o for i, o in enumerate(q) if i not in first)
        ok += q[first[0]].duration * n + best_cost(rest) == best_cost(q)
    return {"trials": trials, "optimal": ok}


def scaling(sizes=(6, 8, 10, 12, 14), seed=0):
    rng = random.Random(seed)
    out = {}
    for n in sizes:
        q = tuple(Order(f"d{i}", 0, rng.choice(list(MENU))) for i in range(n))
        t = time.perf_counter()
        AStar().choose(q)
        out[n] = 1000 * (time.perf_counter() - t)
    return out


def latex(data):
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\caption{Hot-pot kitchen: time from order to served dish"
             r" (minutes) for 30 order streams of 40 orders per arrival rate;"
             r" paired: share of orders cooked together with another.}",
             r"\label{tab:bai2}", r"\setlength{\tabcolsep}{3.5pt}",
             r"\begin{tabular}{llrrrr}", r"\toprule",
             r"Rate & Policy & Mean & P95 & Max & Paired \\", r"\midrule"]
    for rate, res in data["streams"].items():
        for i, (name, m) in enumerate(res.items()):
            head = f"{float(rate):g}/min" if i == 0 else ""
            lines.append(f"{head} & {name} & {m['mean_wait']:.2f} & {m['p95_wait']}"
                         f" & {m['max_wait']} & {m['paired_pct']:.0f}\\% \\\\")
        lines.append(r"\midrule" if rate != list(data["streams"])[-1] else "")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(x for x in lines if x) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description="Bai 2: bep quan lau")
    p.add_argument("--out", default="results/bai2_hotpot.json")
    p.add_argument("--tex", default="report/tables/bai2.tex")
    a = p.parse_args(argv)
    data = {"streams": {}, "optimality": optimality(), "astar_ms": scaling()}
    o = data["optimality"]
    print(f"(b) A* toi uu: {o['optimal']}/{o['trials']} hang cho")
    for rate in RATES:
        data["streams"][str(rate)] = res = evaluate(rate)
        for name, m in res.items():
            print(f"(a) {rate}/phut {name:<4}: cho TB {m['mean_wait']:.2f}, P95 {m['p95_wait']},"
                  f" max {m['max_wait']}, ghep {m['paired_pct']:.0f}%,"
                  f" {m['ms_per_decision']:.2f} ms/lan chon", flush=True)
    print("(c) A* ms theo so don cho:",
          ", ".join(f"{n}: {ms:.1f}" for n, ms in data["astar_ms"].items()))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(data, indent=1), encoding="utf-8")
    Path(a.tex).parent.mkdir(parents=True, exist_ok=True)
    Path(a.tex).write_text(latex(data), encoding="utf-8")
    print("da ghi", a.out, a.tex)


if __name__ == "__main__":
    main()
