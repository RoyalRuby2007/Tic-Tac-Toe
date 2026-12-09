"""E6 (thử trước): chọn SCALE của hàm giá trị, chạy TRƯỚC E6.

FastMCTS 1000 vòng, mô phỏng = hàm giá trị với SCALE thử 2, 4, 16, 64, 256,
đấu đối thủ cố định của E3 (FastMCTS c=1.4, 1000 vòng, rollout ngẫu nhiên);
60 ván mỗi giá trị, 2 nước khai cuộc, seed 0. SCALE = 64 trong
uctlab/value_fn.py được chọn từ bảng này.

Chạy:  uv run python -m experiments.e6_scale_pilot
Ghi results/e6_scale_pilot.json.
"""
import json
from functools import partial
from pathlib import Path

import numpy as np

from experiments.e3_c_sweep import GOMOKU, REFERENCE
from uctlab.agents.base import Agent
from uctlab.agents.fast_mcts import VALUE, search
from uctlab.arena import play_match
from uctlab.games.mnk_kernels import seed_numba

SCALES = [2.0, 4.0, 16.0, 64.0, 256.0]


class ScaleAgent(Agent):
    """FastMCTS 1000 vòng, mô phỏng bằng hàm giá trị với SCALE tuỳ chọn."""

    def __init__(self, scale, seed):
        super().__init__()
        self.scale, self.seed, self.calls = scale, seed, 0
        self.name = f"Value(scale={scale})"

    def select_move(self, s):
        seed_numba(self.seed * 1_000_003 + self.calls)
        self.calls += 1
        m, n, _ = search(s.board, s.k, s.player, 1000, 1.4, VALUE, self.scale)
        return int(m[np.argmax(n)])


def make(scale, seed):
    return ScaleAgent(scale, seed)


if __name__ == "__main__":
    rows = []
    for sc in SCALES:
        r = play_match(GOMOKU, partial(make, sc), REFERENCE, 60, seed=0, opening_plies=2)
        rows.append({"scale": sc, "wins": r["a_wins"], "draws": r["draws"],
                     "losses": r["a_losses"]})
        print(f"SCALE {sc:>5}: {r['a_wins']}-{r['draws']}-{r['a_losses']}")
    Path("results/e6_scale_pilot.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print("da ghi results/e6_scale_pilot.json")
