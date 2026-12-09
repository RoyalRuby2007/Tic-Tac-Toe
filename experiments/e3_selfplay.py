"""E3 (kiểm thêm): điểm (c=1.4, 1000 vòng) tự đấu với chính nó ở seed 1-4.

Ở bảng E3, ô (c=1.4, 1000) là đối thủ đấu với chính nó nên kỳ vọng 0.5;
seed 0 ra 0.39. Chạy thêm seed 1-4 (100 ván mỗi seed, như E3) để xem 0.39
có phải nhiễu lấy mẫu không.

Chạy:  uv run python -m experiments.e3_selfplay --workers 2
Ghi results/e3_selfplay.json.
"""
import argparse
import json
from pathlib import Path

from experiments.e3_c_sweep import GOMOKU, REFERENCE
from uctlab.arena import play_match

SEEDS = [1, 2, 3, 4]


def main(argv=None):
    p = argparse.ArgumentParser(description="E3: tu dau seed 1-4")
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args(argv)
    rows = []
    for s in SEEDS:
        r = play_match(GOMOKU, REFERENCE, REFERENCE, 100, seed=s, opening_plies=2,
                       workers=a.workers)
        rows.append({"seed": s, "wins": r["a_wins"], "draws": r["draws"],
                     "losses": r["a_losses"]})
        print(f"seed {s}: {r['a_wins']}-{r['draws']}-{r['a_losses']}", flush=True)
    wins = sum(r["wins"] for r in rows)
    games = 100 * len(rows)
    out = {"rows": rows, "wins": wins, "games": games, "score": wins / games}
    Path("results/e3_selfplay.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"tong: {wins} thang / {games} van, diem {wins / games:.2f}")


if __name__ == "__main__":
    main()
