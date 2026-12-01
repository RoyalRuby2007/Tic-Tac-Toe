"""Vẽ đồ thị dùng chung cho các thí nghiệm (issue #9).

ĐẦU VÀO
    Các file results/*.json do Arena ghi ra (play_match(..., name="...")).
    Từ #7, mỗi file có "agent_a", "agent_b": đủ tham số của agent nếu dùng
    AgentSpec, vd {"kind": "mcts", "iterations": 500, "c": 1.0}.

ĐẦU RA
    Hình PDF (để chèn vào report LaTeX) + PNG (để xem nhanh, dán vào PR)
    trong report/figures/.

CÁCH DÙNG
    from experiments.plots import load_results, plot_win_rate
    rs = load_results("results/e3_*.json")
    plot_win_rate(rs, x="agent_a.iterations", group="agent_a.c",
                  out="report/figures/e3", logx=True)

    Hoặc từ PowerShell:
    uv run python -m experiments.plots "results/e3_*.json" `
        --x agent_a.iterations --group agent_a.c --out report/figures/e3 --logx

ĐIỂM VÀ KHOẢNG TIN CẬY
    Điểm của A = (thắng + 0.5 * hoà) / số ván   (= a_score của Arena).
    Thanh sai số = khoảng tin cậy 95%:  điểm ± 1.96 * s / sqrt(n),
    với s = độ lệch chuẩn của điểm từng ván (1, 0.5 hoặc 0), n = số ván.
    100 ván thì thanh sai số rộng khoảng ± 0.1: hai điểm chênh nhau ít hơn
    thế thì CHƯA nói được bên nào hơn.
"""
import argparse
import glob
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")             # chỉ vẽ ra file: chạy được trong test, CI
import matplotlib.pyplot as plt   # noqa: E402

# Màu theo THỨ TỰ CỐ ĐỊNH (nhóm 1 luôn xanh dương, nhóm 2 luôn cam, ...),
# đã kiểm tra phân biệt được với người mù màu. Mỗi nhóm thêm một kiểu điểm
# riêng và nhãn ở cuối đường, nên in đen trắng vẫn đọc được.
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600",
          "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SCORE = {"win": 1.0, "draw": 0.5, "loss": 0.0}


# ------------------------------------------------------------ đọc dữ liệu
def load_results(pattern="results/*.json"):
    """Đọc mọi file JSON khớp `pattern`, theo thứ tự tên file.
    Mỗi kết quả có thêm khoá "file" (tên file) để biết nó từ đâu ra."""
    results = []
    for path in sorted(glob.glob(str(pattern))):
        with open(path, encoding="utf-8") as f:
            r = json.load(f)
        r["file"] = Path(path).name
        results.append(r)
    return results


def get(result, path):
    """Lấy giá trị theo đường dẫn có dấu chấm, vd "agent_a.c".
    Thiếu khoá (vd agent tạo bằng hàm thường, không có dict) -> None."""
    value = result
    for key in path.split("."):
        if not isinstance(value, dict) or key not in value:
            return None
        value = value[key]
    return value


def score_ci(result):
    """(điểm của A, nửa độ rộng khoảng tin cậy 95%) của một trận."""
    scores = [SCORE[g["a_result"]] for g in result["games"]]
    n = len(scores)
    mean = sum(scores) / n
    if n < 2:
        return mean, 0.0
    var = sum((s - mean) ** 2 for s in scores) / (n - 1)
    return mean, 1.96 * math.sqrt(var / n)


def series(results, x, group=None):
    """Gom kết quả thành các đường: {nhóm: [(x, điểm, ci), ...] sắp theo x}.
    group=None -> một đường duy nhất, khoá None. Bỏ qua kết quả không có x."""
    lines = {}
    for r in results:
        xv = get(r, x)
        if xv is None:
            continue
        g = get(r, group) if group else None
        lines.setdefault(g, []).append((xv, *score_ci(r)))
    for pts in lines.values():
        pts.sort()
    return lines

def order(g):
    """Thứ tự các nhóm: số theo giá trị (2 trước 10), còn lại theo chữ."""
    if isinstance(g, (int, float)) and not isinstance(g, bool):
        return (0, g, "")
    return (1, 0, str(g))


# --------------------------------------------------------------------- vẽ
def plot_win_rate(results, x, group=None, out=None, *, title=None,
                  xlabel=None, group_label=None, logx=False):
    """Đồ thị điểm của A theo `x`, mỗi giá trị của `group` một đường.

    x, group   : đường dẫn trong JSON, vd "agent_a.iterations", "agent_a.c"
    out        : đường dẫn KHÔNG có đuôi, vd "report/figures/e3"
                 -> ghi e3.pdf và e3.png (tự tạo thư mục). None = không ghi.
    group_label: tên hiện trong chú thích, vd "c" -> "c = 1.4"
    logx       : trục x thang log (hợp với số vòng 100 ... 5000)
    Trả về các đường đã vẽ (giống series(...)) để kiểm tra / in bảng.
    """
    lines = series(results, x, group)
    if not lines:
        raise ValueError(f"không có kết quả nào có trường {x!r}")
    if len(lines) > len(COLORS):
        raise ValueError(f"quá {len(COLORS)} đường ({len(lines)}): hãy tách hình")

    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=150)
    ax.axhline(0.5, color=INK2, lw=1, ls="--", zorder=1)      # mốc "ngang nhau"
    ax.text(0.01, 0.51, "ngang nhau", transform=ax.get_yaxis_transform(),
            va="bottom", ha="left", fontsize=8, color=INK2)

    # Nhãn ở cuối đường chỉ khi <= 4 đường VÀ các điểm cuối cách nhau đủ xa
    # (>= 0.06); sát nhau thì nhãn đè lên nhau, khi đó chỉ dùng chú thích.
    ends = sorted(pts[-1][1] for pts in lines.values())
    label_ends = (group is not None and len(lines) <= 4
                  and all(b - a >= 0.06 for a, b in zip(ends, ends[1:])))

    for i, (g, pts) in enumerate(sorted(lines.items(), key=lambda kv: order(kv[0]))):
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        es = [p[2] for p in pts]
        name = None if g is None else f"{group_label or group} = {g}"
        ax.errorbar(xs, ys, yerr=es, color=COLORS[i], marker=MARKERS[i],
                    ms=6, lw=2, elinewidth=1, capsize=3, label=name, zorder=3,
                    markeredgecolor="white", markeredgewidth=1)
        if label_ends:                                      # nhãn ngay cuối đường
            ax.annotate(name, (xs[-1], ys[-1]), xytext=(6, 0),
                        textcoords="offset points", va="center",
                        fontsize=8, color=INK)

    if logx:
        ax.set_xscale("log")
    ax.margins(x=0.12 if label_ends else 0.05)    # chừa chỗ cho nhãn cuối đường
    xs_all = sorted({p[0] for pts in lines.values() for p in pts})
    if len(xs_all) <= 8:                          # ghi đúng các giá trị đã đo
        ax.set_xticks(xs_all, [f"{v:g}" for v in xs_all])
        ax.minorticks_off()
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel(xlabel or x, color=INK)
    ax.set_ylabel("Điểm của A (thắng 1, hoà 0.5)", color=INK)
    if title:
        ax.set_title(title, color=INK, loc="left", fontsize=11)
    ax.grid(True, color=GRID, lw=0.8, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK2)
    ax.tick_params(colors=INK2)
    if any(g is not None for g in lines):
        ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()

    if out:
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        # Ghép đuôi bằng chuỗi, không dùng with_suffix: tên như "e3_c1.4"
        # có dấu chấm thì with_suffix sẽ cắt mất ".4".
        fig.savefig(f"{out}.pdf")
        fig.savefig(f"{out}.png")
    plt.close(fig)
    return lines

# ----------------------------------------------------- chạy từ dòng lệnh
def main(argv=None):
    p = argparse.ArgumentParser(description="Vẽ điểm của A từ results/*.json")
    p.add_argument("pattern", help='vd "results/e3_*.json" (nhớ để trong ngoặc kép)')
    p.add_argument("--x", required=True, help="vd agent_a.iterations")
    p.add_argument("--group", default=None, help="vd agent_a.c")
    p.add_argument("--out", required=True, help="vd report/figures/e3 (không đuôi)")
    p.add_argument("--title", default=None)
    p.add_argument("--xlabel", default=None, help='vd "Số vòng MCTS"')
    p.add_argument("--group-label", default=None, help='vd "c"')
    p.add_argument("--logx", action="store_true")
    a = p.parse_args(argv)
    results = load_results(a.pattern)
    if not results:
        p.error(f"không có file nào khớp {a.pattern!r} (chạy thí nghiệm trước)")
    lines = plot_win_rate(results, a.x, a.group, a.out, title=a.title,
                          xlabel=a.xlabel, group_label=a.group_label, logx=a.logx)
    for g, pts in sorted(lines.items(), key=lambda kv: order(kv[0])):
        for xv, s, ci in pts:
            print(f"{a.group}={g}  {a.x}={xv}  diem={s:.3f} +- {ci:.3f}")
    print(f"da ghi {a.out}.pdf va {a.out}.png ({len(results)} file)")


if __name__ == "__main__":
    main()

