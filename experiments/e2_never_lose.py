"""E2: MCTS có bao giờ thua ở 3x3 không, và từ bao nhiêu iteration thì hết thua.

Ba cách kiểm, từ chặt tới lỏng:

1. DUYỆT MỌI CHIẾN LƯỢC ĐỐI THỦ. MCTS cầm X (hoặc O). Tới lượt MCTS: nó chọn
   một nước. Tới lượt đối thủ: rẽ nhánh theo MỌI nước hợp lệ. Mỗi lá của cây
   là một ván có thể xảy ra; không lá nào MCTS thua <=> không đối thủ nào
   (kể cả hoàn hảo, kể cả may mắn) thắng được MCTS.
   Để "nước của MCTS" là một hàm của thế cờ, mỗi quyết định dùng một agent mới
   có seed = seed gốc + CRC32 của thế cờ (cùng thế cờ, cùng nước).
2. KIỂM TỪNG THẾ CỜ. Với mọi thế cờ chưa kết thúc đi tới được từ bàn trống
   (4 520 thế), nước MCTS chọn có làm XẤU giá trị lý thuyết không (thắng ->
   hoà/thua, hoà -> thua)? Giá trị lý thuyết: giải 3x3 bằng negamax có nhớ.
3. ĐẤU THẬT. 100 ván với Alpha-Beta duyệt hết (chơi hoàn hảo) và với Random,
   qua Arena (đổi người đi trước).

Chạy:  uv run python -m experiments.e2_never_lose
Ghi results/e2_never_lose.json và report/tables/e2.tex.
"""
import argparse
import json
import time
import zlib
from functools import partial
from pathlib import Path

from uctlab.agents.fast_mcts import FastMCTSAgent
from uctlab.agents.spec import AgentSpec
from uctlab.arena import play_match
from uctlab.games.base import DRAW, ONGOING
from uctlab.games.mnk import MNKState

TTT = partial(MNKState, 3, 3, 3)
LEVELS = [10, 25, 50, 100, 200, 500, 1000, 2000, 5000]


# ----------------------------------------------------- giá trị lý thuyết
_MEMO = {}


def value(state):
    """Giá trị lý thuyết cho người ĐẾN LƯỢT: +1 thắng, 0 hoà, -1 thua (có nhớ)."""
    key = (state.board.tobytes(), state.player)
    if key not in _MEMO:
        _MEMO[key] = value_of(state)
    return _MEMO[key]


def value_of(state):
    res = state.result()
    if res != ONGOING:
        return 0 if res == DRAW else (1 if res == state.player else -1)
    best = -1
    for mv in state.legal_moves():
        state.play(mv)
        best = max(best, -value(state))
        state.undo()
        if best == 1:
            break
    return best


def all_positions():
    """Mọi thế cờ CHƯA kết thúc đi tới được từ bàn trống (mỗi thế một lần)."""
    seen, out = set(), []

    def walk(s):
        key = (s.board.tobytes(), s.player)
        if key in seen or s.result() != ONGOING:
            return
        seen.add(key)
        out.append(s.clone())
        for mv in s.legal_moves():
            s.play(mv)
            walk(s)
            s.undo()

    walk(TTT())
    return out


# ------------------------------------------------------ chiến lược MCTS
def mcts_move(state, iterations, seed, final="max_n"):
    """Nước MCTS chọn: một hàm tất định của (thế cờ, iterations, seed)."""
    pos = zlib.crc32(state.board.tobytes() + bytes([state.player]))
    agent = FastMCTSAgent(iterations=iterations, seed=seed * 7919 + pos,
                          final=final)
    return agent.select_move(state.clone())


def blunders(positions, iterations, seed, final="max_n"):
    """Số thế cờ mà nước MCTS làm xấu giá trị lý thuyết."""
    bad = 0
    for s in positions:
        before = value(s)
        mv = mcts_move(s, iterations, seed, final)
        s.play(mv)
        after = -value(s)
        s.undo()
        bad += after < before
    return bad


def strategy_tree(iterations, seed, mcts_player):
    """Đếm lá (ván) MCTS thắng / hoà / thua khi đối thủ thử MỌI nước."""
    count = {"win": 0, "draw": 0, "loss": 0}
    cache = {}

    def walk(s):
        res = s.result()
        if res != ONGOING:
            key = "draw" if res == DRAW else ("win" if res == mcts_player else "loss")
            count[key] += 1
            return
        if s.player == mcts_player:
            k = (s.board.tobytes(), s.player)
            if k not in cache:
                cache[k] = mcts_move(s, iterations, seed)
            moves = [cache[k]]
        else:
            moves = s.legal_moves()
        for mv in moves:
            s.play(mv)
            walk(s)
            s.undo()

    walk(TTT())
    return count


# ------------------------------------------------------------- chạy
def run(levels, seeds, games, log=print):
    positions = all_positions()
    log(f"{len(positions)} the co chua ket thuc; gia tri ban trong = {value(TTT())}")
    rows = []
    for it in levels:
        row = {"iterations": it, "blunders": [], "tree_x": [], "tree_o": []}
        for seed in seeds:
            row["blunders"].append(blunders(positions, it, seed))
            row["tree_x"].append(strategy_tree(it, seed, 1))
            row["tree_o"].append(strategy_tree(it, seed, 2))
        spec = AgentSpec("fast_mcts", iterations=it)
        for name, opp in (("minimax", AgentSpec("alphabeta")),
                          ("random", AgentSpec("random"))):
            r = play_match(TTT, spec, opp, games, seed=0, opening_plies=0)
            row[name] = {k: r[k] for k in ("a_wins", "draws", "a_losses")}
        lost_x = sum(t["loss"] for t in row["tree_x"])
        lost_o = sum(t["loss"] for t in row["tree_o"])
        log(f"{it:5d} vong: sai {row['blunders']} the co; cay chien luoc thua "
            f"X {lost_x}, O {lost_o}; vs minimax {row['minimax']}; "
            f"vs random {row['random']}")
        rows.append(row)
    return {"positions": len(positions), "seeds": list(seeds),
            "games": games, "rows": rows}


def latex(data):
    n = len(data["seeds"])
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\caption{E2 on $3\times3$: MCTS (Numba, $c=1.4$, max $N$)."
             f" Blunders: positions (of {data['positions']}) where the chosen"
             r" move lowers the game-theoretic value; lost leaves: games lost"
             r" when the opponent tries every move (as X / as O). Both summed"
             f" over {n} seeds. W/D/L: {data['games']} games each.}}",
             r"\label{tab:e2}", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{rrrrr}", r"\toprule",
             r"Iter. & Blunders & Lost leaves & vs Minimax & vs Random \\",
             r"\midrule"]
    for row in data["rows"]:
        bl = sum(row["blunders"])
        lx = sum(t["loss"] for t in row["tree_x"])
        lo = sum(t["loss"] for t in row["tree_o"])
        mm, rd = row["minimax"], row["random"]
        lines.append(f"{row['iterations']} & {bl} & {lx} / {lo} & "
                     f"{mm['a_wins']}/{mm['draws']}/{mm['a_losses']} & "
                     f"{rd['a_wins']}/{rd['draws']}/{rd['a_losses']} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description="E2: MCTS khong bao gio thua o 3x3?")
    p.add_argument("--levels", type=int, nargs="+", default=LEVELS)
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--games", type=int, default=100)
    p.add_argument("--out", default="results/e2_never_lose.json")
    p.add_argument("--tex", default="report/tables/e2.tex")
    a = p.parse_args(argv)
    t0 = time.perf_counter()
    data = run(a.levels, range(a.seeds), a.games)
    data["wall_time"] = time.perf_counter() - t0
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(data, indent=1), encoding="utf-8")
    Path(a.tex).parent.mkdir(parents=True, exist_ok=True)
    Path(a.tex).write_text(latex(data), encoding="utf-8")
    print(f"da ghi {a.out}, {a.tex} ({data['wall_time']:.0f} s)")


if __name__ == "__main__":
    main()
