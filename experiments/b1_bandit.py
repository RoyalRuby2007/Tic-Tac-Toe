"""Bonus B1: thí nghiệm multi-armed bandit - vì sao UCB1 có căn và có ln.

K máy Bernoulli, máy i trả 1 với xác suất mu_i. Mỗi bước chọn một máy.
Regret sau t bước = sum theo các lần chọn của (mu* - mu_máy_đã_chọn)
(pseudo-regret, Auer và cs. 2002). Trung bình trên RUNS lần chạy.

Thuật toán (mọi chỉ số UCB đều chơi mỗi máy 1 lần trước):
    ucb1      mu_hat + sqrt(2 ln t / n)          (c = sqrt 2)
    no_sqrt   mu_hat + 2 ln t / n                (bỏ căn)
    no_ln     mu_hat + sqrt(2 t / n)             (bỏ ln)
    tuned     UCB1-Tuned
    eps_0.1   epsilon-greedy, epsilon = 0.1
    greedy    luôn chọn mu_hat lớn nhất

Hai bài: "easy" (2 máy: 0.9, 0.6) và "hard" (10 máy: 0.55, chín máy 0.45),
giống hai cấu hình trong Auer và cs. (2002), mục 4.
Chạy:  uv run python -m experiments.b1_bandit
Ghi results/b1_bandit.json, report/figures/b1_bandit.{pdf,png}.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from numba import njit

from experiments.plots import COLORS, GRID, INK, INK2, MARKERS, plt

ALGOS = ["ucb1", "no_sqrt", "no_ln", "tuned", "eps_0.1", "greedy"]
PROBLEMS = {"easy": [0.9, 0.6], "hard": [0.55] + [0.45] * 9}
T, RUNS = 100_000, 100
CHECKS = np.unique(np.logspace(1, 5, 41).astype(np.int64))   # 10 ... 100 000


@njit(cache=True)
def simulate(algo, mu, horizon, checks, seed):
    """Một lần chạy; trả về regret tích luỹ tại các bước trong `checks`."""
    np.random.seed(seed)
    k = len(mu)
    best = mu.max()
    n = np.zeros(k)
    s = np.zeros(k)            # tổng phần thưởng
    s2 = np.zeros(k)           # tổng bình phương phần thưởng
    out = np.zeros(len(checks))
    regret = 0.0
    j = 0
    for t in range(1, horizon + 1):
        if t <= k and algo != 5:
            arm = t - 1                                  # thử mỗi máy 1 lần
        elif algo == 4 and np.random.random() < 0.1:
            arm = np.random.randint(k)                   # epsilon-greedy
        else:
            arm = 0
            top = -1e18
            lt = np.log(t)
            for i in range(k):
                if n[i] == 0:
                    v = 1e18
                else:
                    m = s[i] / n[i]
                    if algo == 0:
                        v = m + np.sqrt(2.0 * lt / n[i])
                    elif algo == 1:
                        v = m + 2.0 * lt / n[i]
                    elif algo == 2:
                        v = m + np.sqrt(2.0 * t / n[i])
                    elif algo == 3:
                        var = s2[i] / n[i] - m * m + np.sqrt(2.0 * lt / n[i])
                        v = m + np.sqrt(lt / n[i] * min(0.25, var))
                    else:
                        v = m                            # greedy / khai thác
                if v > top:
                    top = v
                    arm = i
        r = 1.0 if np.random.random() < mu[arm] else 0.0
        n[arm] += 1.0
        s[arm] += r
        s2[arm] += r * r
        regret += best - mu[arm]
        while j < len(checks) and checks[j] == t:
            out[j] = regret
            j += 1
    return out


def bound(mu, t):
    """Cận trên của Auer và cs. (2002, Định lý 1) cho UCB1."""
    mu = np.asarray(mu)
    gaps = mu.max() - mu
    gaps = gaps[gaps > 0]
    return 8 * np.log(t) * np.sum(1 / gaps) + (1 + np.pi ** 2 / 3) * gaps.sum()


def run(runs=RUNS, horizon=T, log=print):
    checks = CHECKS[CHECKS <= horizon]
    data = {"t": checks.tolist(), "runs": runs, "problems": {}}
    for name, mu in PROBLEMS.items():
        mu = np.array(mu)
        res = {}
        for a, algo in enumerate(ALGOS):
            curves = np.array([simulate(a, mu, horizon, checks, r) for r in range(runs)])
            res[algo] = {"mean": curves.mean(0).tolist(),
                         "se": (curves.std(0, ddof=1) / np.sqrt(runs)).tolist()}
            log(f"{name:<5} {algo:<8} regret t={checks[-1]}: {res[algo]['mean'][-1]:9.1f}"
                f"  (+- {1.96 * res[algo]['se'][-1]:.1f})")
        res["bound"] = [float(bound(mu, t)) for t in checks]
        log(f"{name:<5} can tren UCB1 (Auer 2002) t={checks[-1]}: {res['bound'][-1]:9.1f}")
        data["problems"][name] = res
    return data


def plot(data, out="report/figures/b1_bandit"):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=False)
    t = np.array(data["t"])
    for ax, (name, res) in zip(axes, data["problems"].items()):
        for i, algo in enumerate(ALGOS):
            ax.plot(t, res[algo]["mean"], color=COLORS[i], marker=MARKERS[i],
                    markevery=8, ms=4, lw=1.6, label=algo)
        ax.plot(t, res["bound"], color=INK2, ls="--", lw=1, label="UCB1 bound")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(f"{name}: " + ", ".join(f"{m:g}" for m in PROBLEMS[name][:2])
                     + (", ..." if len(PROBLEMS[name]) > 2 else ""), color=INK, fontsize=10)
        ax.set_xlabel("t (pulls)")
        ax.grid(True, color=GRID, lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel(f"regret (mean of {data['runs']} runs)")
    axes[1].legend(fontsize=7, frameon=False, loc="upper left")
    fig.tight_layout()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(f"{out}.pdf")
    fig.savefig(f"{out}.png", dpi=150)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description="B1: bandit")
    p.add_argument("--runs", type=int, default=RUNS)
    p.add_argument("--horizon", type=int, default=T)
    p.add_argument("--out", default="results/b1_bandit.json")
    a = p.parse_args(argv)
    data = run(a.runs, a.horizon)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(data), encoding="utf-8")
    plot(data)
    print("da ghi", a.out, "report/figures/b1_bandit.pdf/.png")


if __name__ == "__main__":
    main()
