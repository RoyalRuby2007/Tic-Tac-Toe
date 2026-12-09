"""Đối chiếu số trong report với results/*.json (Sprint 3).

Mỗi claim = (file .tex trong report/sections, đoạn chữ tính lại TỪ JSON,
mô tả). Script tìm đoạn chữ trong file (mọi khoảng trắng/xuống dòng coi như
một dấu cách). Thiếu một đoạn = số trong report không khớp JSON, hoặc câu
đã bị sửa: in ra chỗ sai và trả mã lỗi 1 (CI báo đỏ).

Chạy:  uv run python scripts/check_numbers.py
Thêm số mới vào report thì thêm một dòng yield ở claims().
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SECTIONS = ROOT / "report" / "sections"


def load(name):
    return json.loads((ROOT / "results" / f"{name}.json").read_text(encoding="utf-8"))


def n(x):
    """Số nguyên kiểu LaTeX của report: 1910 -> '1{,}910' (dưới 10 000 vẫn có dấu phẩy)."""
    return f"{int(round(x)):,}".replace(",", "{,}")


def f2(x):
    return f"{x:.2f}"


def pct1(x):
    return f"{x:.1f}\\%"


def wdl(d, w="wins", dr="draws", lo="losses"):
    return f"{d[w]}--{d[dr]}--{d[lo]}"


# ------------------------------------------------------------------ dữ liệu
def e2_row(it):
    return next(r for r in load("e2_never_lose")["rows"] if r["iterations"] == it)


def lost_leaves(row):
    return sum(t["loss"] for t in row["tree_x"] + row["tree_o"])


def e2_threshold():
    """Mức vòng nhỏ nhất mà mọi seed đều 0 nước sai và 0 lá thua."""
    for r in load("e2_never_lose")["rows"]:
        if sum(r["blunders"]) == 0 and lost_leaves(r) == 0:
            return r["iterations"]


def e7(rollout, it, opp):
    return next(r for r in load("e7_gomoku_wdl")["rows"]
                if r["rollout"] == rollout and r["iterations"] == it and r["opponent"] == opp)


def b2(formula, c):
    return next(m for m in load("b2_uct_variants")["matches"]
                if m["formula"] == formula and m["c"] == c)["score"]


def bandit(prob, algo):
    d = load("b1_bandit")["problems"][prob][algo]
    return d[-1] if algo == "bound" else d["mean"][-1]   # "bound" là list theo t


def sec_per_move(games, key):
    """Giây mỗi nước của bên `key` ("a"/"b"), như experiments/xiangqi_match.py."""
    moves = 0
    for g in games:
        a = (g["length"] + (1 if g["a_is_x"] else 0)) // 2
        moves += a if key == "a" else g["length"] - a
    return sum(g[f"time_{key}"] for g in games) / moves


def xq(name):
    r = load(f"xq_{name}")
    return {"wins": r["a_wins"], "draws": r["draws"], "losses": r["a_losses"],
            "games": r["games"]}


# ------------------------------------------------------------------ claims
def claims():
    e1 = load("e1_nodes")
    x3, x9 = e1["3x3"], e1["9x9"]
    mm, best = x3["minimax"]["nodes"], x3["ab_ord_tt"]["nodes"]
    r1000 = e2_row(1000)
    e4 = load("e4_e5")["e4"]["1000"]["rows"]
    c1 = next(r for r in e4 if r["move"] == "c1")
    ties, match = load("e4_e5")["e5_ties"], load("e4_e5")["e5_match"]
    ro = load("rollouts")
    e6 = load("e6_value")
    rate, si, st = e6["rates"], e6["same_iter"], e6["same_time"]
    b2r = load("b2_uct_variants")["rates"]
    pilot = load("e6_scale_pilot")
    hp = load("bai2_hotpot")
    fifo, astar = hp["streams"]["0.8"]["FIFO"], hp["streams"]["0.8"]["A*"]
    q1, q2, xr, xa = xq("ab1q_ab1"), xq("ab2q_ab2"), xq("mcts_random"), xq("mcts_ab1q")
    ab = load("e7_gomoku_wdl")["ab_d3_vs_d2"]

    # --- E1 (Tiến Thành)
    yield "results", f"Minimax visits {n(mm)} nodes", "E1 Minimax 3x3"
    yield "results", f"cuts this {round(mm / x3['ab']['nodes'])}-fold", "E1 chỉ cắt tỉa"
    yield "results", f"reach {n(best)} nodes, ${round(mm / best)}\\times$ fewer", "E1 tốt nhất"
    yield "results", f"visits {n(x9['3']['ab_ord']['nodes'])} nodes against " \
        f"{n(x9['3']['minimax']['nodes'])} for Minimax", "E1 9x9 d=3"
    # --- E2-E5 (Hoàng Gia)
    yield "results", f"Every one of the {n(load('e2_never_lose')['positions'])} reachable", "E2 số thế"
    yield "results", f"draws all {r1000['minimax']['draws']} games against Minimax", "E2 1000 vòng"
    yield "results", f"still contains {lost_leaves(r1000)} lost leaves", "E2 lá thua"
    yield "results", f"and {sum(r1000['blunders'])} blunders remain", "E2 nước sai"
    yield "results", f"Only from {n(e2_threshold())} iterations", "E2 ngưỡng"
    sp = load("e3_selfplay")
    yield "results", f"seeds 1--4 give {sp['wins']} wins in {sp['games']} games " \
        f"({f2(sp['score'])})", "E3 tự đấu seed 1-4"
    yield "results", f"$N={c1['N']}$ and $W/N={f2(c1['Q'])}$", "E4 c1"
    yield "results", f"in {ties['100']['ties']} of {ties['100']['positions']} mid-game", "E5 hoà N"
    yield "results", f"(scores {f2(match['100']['a_score'])} and {f2(match['200']['a_score'])})", \
        "E5 9x9"
    yield "results", f"tied in only {ties['5000']['ties']} positions", "E5 5000 vòng"
    # --- rollout (Thảo Hương)
    for p in ("random", "heuristic", "pattern"):
        yield "method_rollout", pct1(ro[p]["empty"]["draw"]), f"rollout hoà {p}"
        yield "method_rollout", pct1(ro[p]["right_side"]), f"rollout đúng phía {p}"
    yield "method_rollout", f"by {ro['random']['mae']:.3f} on average", "rollout sai số random"
    for p in ("heuristic", "pattern"):
        yield "method_rollout", f"{ro[p]['mae']:.3f} for \\texttt{{{p}}}", f"rollout sai số {p}"
    # --- E6 + SCALE (Hoàng Gia)
    yield "method_mcts", ", ".join(str(r["wins"]) for r in pilot[:-1]) + \
        f" and {pilot[-1]['wins']} wins", "thử SCALE"
    yield "results", f"{f2(si['random']['score'])} for random, {f2(si['heuristic']['score'])} " \
        f"for heuristic and {f2(si['pattern']['score'])} for pattern", "E6 cùng vòng"
    yield "results", f"they are {round(rate['random'] / rate['heuristic'])} and " \
        f"{round(rate['random'] / rate['pattern'])} times slower", "E6 chậm hơn"
    yield "results", f"({n(rate['heuristic'])} and {n(rate['pattern'])} iterations per second " \
        f"against {n(rate['random'])})", "E6 vòng/giây"
    yield "results", f"get only {st['heuristic']['iterations']} and " \
        f"{st['pattern']['iterations']} iterations", "E6 số vòng cùng thời gian"
    yield "results", f"score {f2(st['heuristic']['score'])} and {f2(st['pattern']['score'])}, " \
        f"while random scores {f2(st['random']['score'])}", "E6 điểm cùng thời gian"
    yield "results", f"it scores {f2(si['value']['score'])} with 1{{,}}000", "E6 value"
    yield "results", f"is {rate['value'] / rate['random']:.1f} times", "E6 value nhanh hơn"
    yield "results", f"it runs {n(st['value']['iterations'])} iterations", "E6 value cùng thời gian"
    # --- B1, B2
    yield "results", f"({n(bandit('easy', 'no_ln'))} after $10^5$", "B1 no_ln"
    yield "results", f"against {round(bandit('easy', 'ucb1'))} for UCB1", "B1 ucb1"
    yield "results", f"({round(bandit('easy', 'no_sqrt'))} and {round(bandit('hard', 'no_sqrt'))} " \
        f"against {round(bandit('easy', 'ucb1'))} and {n(bandit('hard', 'ucb1'))})", "B1 no_sqrt"
    yield "results", f"easy problem ({bandit('easy', 'tuned'):.1f})", "B1 tuned"
    yield "results", f"proven bound ({round(bandit('easy', 'bound'))} and " \
        f"{n(bandit('hard', 'bound'))})", "B1 cận trên"
    yield "results", f"worst ({f2(b2('no_ln', 0.5))} and {f2(b2('no_ln', 1.4))})", "B2 no_ln"
    yield "results", f"({f2(b2('no_sqrt', 0.5))} against {f2(b2('ucb1', 0.5))}", "B2 no_sqrt"
    yield "results", f"scores {f2(b2('puct', 0.5))} and {f2(b2('puct', 1.4))}", "B2 PUCT"
    yield "results", f"runs {round(100 * (1 - b2r['puct'] / b2r['ucb1']))}\\% fewer", "B2 PUCT tốc độ"
    yield "results", f"RAVE scores {f2(b2('rave', 0.5))} and {f2(b2('rave', 1.4))}", "B2 RAVE"
    # --- E7
    rnd = [e7("random", it, "AB d2") for it in (1000, 5000, 20000)]
    r20, v5 = e7("random", 20000, "AB d2"), e7("value", 5000, "AB d2")
    yield "results", f"wins at most {max(r['wins'] for r in rnd)} of 100 games against " \
        f"depth-2", "E7 random vs d2"
    yield "results", f"(about {round(r20['ms_mcts'])}\\,ms per move against " \
        f"{r20['ms_opp']:.1f}\\,ms)", "E7 thời gian"
    yield "results", f"takes {v5['wins']} wins and {v5['draws']} draws from depth 2 and " \
        f"{e7('value', 5000, 'AB d3')['wins']} wins", "E7 value 5000"
    yield "results", f"scores only {wdl(ab)} against depth 2", "E7 d3 vs d2"
    yield "discussion", f"in at least {min(r['losses'] for r in rnd)} of 100", "thảo luận E7"
    # --- cờ tướng (Tiến Thành)
    yield "results", f"({wdl(q1)} and {wdl(q2)})", "cờ tướng quiescence"
    yield "results", f"({xr['wins']} wins, {xr['draws']} draws, {xr['losses']} losses", \
        "cờ tướng vs Random"
    yield "results", f"it loses {xa['losses']} of 50 games", "cờ tướng vs AB"
    yield "results", f"({sec_per_move(xa['games'], 'a'):.2f}\\,s against " \
        f"{sec_per_move(xa['games'], 'b'):.3f}\\,s)", "cờ tướng thời gian"
    # --- Bài 2 (Thảo Hương)
    yield "bai2", f"in {hp['optimality']['trials']} random static queues", "Bài 2 số hàng đợi"
    yield "bai2", f"and {astar['mean_wait']:.2f} minutes against", "Bài 2 A* 0.8"
    yield "bai2", f"and {fifo['mean_wait']:.2f} for FIFO", "Bài 2 FIFO 0.8"
    yield "bai2", f"({astar['max_wait']} against {fifo['max_wait']} minutes", "Bài 2 chờ lâu nhất"
    yield "bai2", f"takes {round(hp['astar_ms']['14'])}\\,ms for 14", "Bài 2 thời gian A*"
    # --- abstract / discussion
    yield "abstract", f"in {n(best)} nodes, {round(mm / best)} times fewer", "tóm tắt E1"
    yield "abstract", f"all {n(load('e2_never_lose')['positions'])} reachable", "tóm tắt E2"
    yield "abstract", f"from {n(e2_threshold())} iterations", "tóm tắt E2"
    yield "abstract", f"scores {f2(si['value']['score'])}", "tóm tắt E6"
    yield "abstract", f"wins at most {max(r['wins'] for r in rnd)} of 100", "tóm tắt E7"
    yield "abstract", f"loses {xa['losses']} of 50", "tóm tắt cờ tướng"
    gain = 100 * (1 - astar["mean_wait"] / fifo["mean_wait"])
    yield "abstract", f"by {round(gain)}\\% against", "tóm tắt Bài 2"
    yield "discussion", f"in {n(best)} nodes, {round(mm / best)} times fewer", "thảo luận RQ1"
    yield "discussion", f"from {n(e2_threshold())} iterations", "thảo luận RQ2"
    yield "discussion", f"({round(ro['pattern']['right_side'])}\\% of $3\\times3$ positions on " \
        f"the correct side instead of {round(ro['random']['right_side'])}\\%)", "thảo luận RQ5"
    yield "discussion", f"are {round(rate['random'] / rate['heuristic'])} to " \
        f"{round(rate['random'] / rate['pattern'])} times slower", "thảo luận RQ5"
    yield "discussion", f"it won {si['value']['wins']} of 100", "thảo luận value"
    yield "discussion", f"({v5['wins']} wins and {v5['draws']} draws)", "thảo luận E7"
    yield "discussion", f"loses {xa['losses']} of 50", "thảo luận cờ tướng"


def norm(text):
    return re.sub(r"\s+", " ", text)


def check():
    """Trả danh sách (file, đoạn chữ, mô tả) KHÔNG tìm thấy, và tổng số claim."""
    texts = {p.stem: norm(p.read_text(encoding="utf-8")) for p in SECTIONS.glob("*.tex")}
    bad, total = [], 0
    for section, expected, what in claims():
        total += 1
        if norm(expected) not in texts[section]:
            bad.append((section, expected, what))
    return bad, total


def main():
    bad, total = check()
    for section, expected, what in bad:
        print(f"KHONG KHOP  {section}.tex  [{what}]  can co: {expected}")
    print(f"{total - len(bad)}/{total} so lieu khop JSON")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
