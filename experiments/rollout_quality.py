"""Chất lượng rollout trên 3x3 (Thảo Hương; số liệu cho method_rollout.tex).

(a) Bàn trống 3x3 (giá trị thật: hoà): 20 000 rollout mỗi chính sách,
    seed_numba(0); tỉ lệ hoà / X thắng / O thắng.
(b) Mọi thế chưa kết thúc của 3x3 (4 520 thế; giá trị thật từ negamax của
    E2). Mỗi thế 200 rollout; điểm ước lượng = trung bình (thắng 1, hoà 0.5,
    thua 0) theo người đến lượt; điểm thật = (giá trị + 1) / 2. Đo sai số
    tuyệt đối trung bình và tỉ lệ thế mà ước lượng "đúng phía" (cùng vùng
    thắng / hoà / thua: [0, 1/3), [1/3, 2/3], (2/3, 1]).

Chạy:  uv run python -m experiments.rollout_quality
Ghi results/rollouts.json.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from experiments.e2_never_lose import all_positions, value
from uctlab.games.mnk import MNKState
from uctlab.games.mnk_kernels import ROLLOUT_IDS, seed_numba


def empty_board(policy, n=20000):
    seed_numba(0)
    s = MNKState(3, 3, 3)
    cnt = Counter(s.rollout(policy) for _ in range(n))
    return {"draw": 100 * cnt[0] / n, "x": 100 * cnt[1] / n, "o": 100 * cnt[2] / n}


def band(score):
    return 0 if score < 1 / 3 else (2 if score > 2 / 3 else 1)


def all_states(policy, positions, n=200):
    seed_numba(0)
    err, right = 0.0, 0
    for s in positions:
        me = s.player
        est = sum(0.5 if w == 0 else float(w == me)
                  for w in (s.rollout(policy) for _ in range(n))) / n
        true = (value(s) + 1) / 2
        err += abs(est - true)
        right += band(est) == band(true)
    return {"mae": err / len(positions), "right_side": 100 * right / len(positions)}


def main(argv=None):
    p = argparse.ArgumentParser(description="Chat luong rollout tren 3x3")
    p.add_argument("--out", default="results/rollouts.json")
    a = p.parse_args(argv)
    positions = all_positions()
    data = {}
    for policy in ROLLOUT_IDS:
        data[policy] = {"empty": empty_board(policy), **all_states(policy, positions)}
        e = data[policy]["empty"]
        print(f"{policy:<9} ban trong: hoa {e['draw']:.1f}%  X {e['x']:.1f}%  O {e['o']:.1f}%"
              f" | 4520 the: sai so TB {data[policy]['mae']:.3f},"
              f" dung phia {data[policy]['right_side']:.1f}%")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(data, indent=1), encoding="utf-8")
    print("da ghi", a.out)


if __name__ == "__main__":
    main()
