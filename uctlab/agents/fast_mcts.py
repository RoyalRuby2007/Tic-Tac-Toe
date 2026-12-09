"""MCTS-UCT ban Numba: cay luu bang cac mang (issue #6).

Cung thuat toan voi mcts.py (ban Python), chi khac cach luu cay:
moi nut la mot chi so i, cac thong tin cua nut nam o o thu i cua cac mang.
Quy uoc giu nguyen: W cua mot nut tinh theo goc nhin `mover` (nguoi vua di
nuoc dan toi nut do); thang = 1, hoa = 0.5, thua = 0; nuoc cuoi chon theo N.
"""
import time

import numpy as np
from numba import njit

from ..games.mnk_kernels import (ROLLOUT_IDS, is_winning_move, pattern_weight,
                                 seed_numba, simulate)
from ..value_fn import SCALE, leaf_value
from .base import Agent
from .mcts import DEFAULTS, pick


ONGOING = -1
VALUE = 3     # "rollout" dac biet: khong choi tiep, hoi ham gia tri (E6, value_fn.py)

# Cong thuc Selection (bonus). Q = W/N, Np = N cua nut cha.
UCB1, NO_SQRT, NO_LN, TUNED, PUCT, RAVE = 0, 1, 2, 3, 4, 5
FORMULA_ID = {"ucb1": UCB1, "no_sqrt": NO_SQRT, "no_ln": NO_LN,
              "tuned": TUNED, "puct": PUCT, "rave": RAVE}
RAVE_K = 1000.0   # k cua Gelly & Silver (2011): N cha = k thi beta = 1/2


@njit(cache=True)
def index(formula, c, n_parent, n, w, w2, prior, an, aw):
    """Diem Selection cua mot con (con lon nhat duoc chon).
    n, w: N, W cua con; w2: tong binh phuong phan thuong (TUNED);
    prior: P (PUCT); an, aw: N, W kieu AMAF (RAVE)."""
    q = w / n
    if formula == UCB1:        # Q + c sqrt(ln Np / N)
        return q + c * np.sqrt(np.log(n_parent) / n)
    if formula == NO_SQRT:     # Q + c ln Np / N
        return q + c * np.log(n_parent) / n
    if formula == NO_LN:       # Q + c sqrt(Np / N)
        return q + c * np.sqrt(n_parent / n)
    if formula == TUNED:       # UCB1-Tuned (Auer va cs. 2002), khong dung c
        log_n = np.log(n_parent)
        v = w2 / n - q * q + np.sqrt(2.0 * log_n / n)
        return q + np.sqrt(log_n / n * min(0.25, v))
    if formula == PUCT:        # Q + c P sqrt(Np) / (1 + N)  (AlphaGo Zero)
        return q + c * prior * np.sqrt(n_parent) / (1.0 + n)
    # RAVE: (1-b) Q + b Q_amaf + c sqrt(ln Np / N),  b = sqrt(k / (3 Np + k))
    if an > 0:
        b = np.sqrt(RAVE_K / (3.0 * n_parent + RAVE_K))
        q = (1.0 - b) * q + b * aw / an
    return q + c * np.sqrt(np.log(n_parent) / n)


@njit(cache=True)
def pick_untried(board, node, first, sibling, move, used, free):
    """Bốc ngẫu nhiên một ô trống chưa có nút con tương ứng."""
    rows, cols = board.shape

    child = first[node]
    while child != -1:
        used[move[child]] = True
        child = sibling[child]

    n_free = 0
    for cell in range(rows * cols):
        if board[cell // cols, cell % cols] == 0 and not used[cell]:
            free[n_free] = cell
            n_free += 1

    child = first[node]
    while child != -1:
        used[move[child]] = False
        child = sibling[child]

    return free[np.random.randint(n_free)]


@njit(cache=True)
def search(root_board, k, player, iterations, c, policy_id=0, scale=SCALE,
           formula=UCB1):
    """Trả các nước ở gốc cùng số lượt thăm N và tổng thưởng W.
    policy_id: 0, 1, 2 = rollout của mnk_kernels; VALUE = hàm giá trị (E6).
    formula: công thức Selection (UCB1, NO_SQRT, ... ở trên)."""
    rows, cols = root_board.shape
    cells = rows * cols
    cap = iterations + 1

    move = np.full(cap, -1, np.int64)
    parent = np.full(cap, -1, np.int64)
    mover = np.zeros(cap, np.int64)

    first = np.full(cap, -1, np.int64)
    last = np.full(cap, -1, np.int64)
    sibling = np.full(cap, -1, np.int64)

    n_kids = np.zeros(cap, np.int64)
    n_legal = np.zeros(cap, np.int64)
    result = np.full(cap, ONGOING, np.int64)
    N = np.zeros(cap, np.float64)
    W = np.zeros(cap, np.float64)
    W2 = np.zeros(cap, np.float64)       # tong binh phuong phan thuong (TUNED)
    prior = np.zeros(cap, np.float64)    # P cua nut (PUCT)
    psum = np.full(cap, -1.0)            # tong (diem mau + 1) o nut; -1 = chua tinh
    AN = np.zeros(cap, np.float64)       # N, W kieu AMAF (RAVE)
    AW = np.zeros(cap, np.float64)

    empty0 = 0
    for cell in range(cells):
        if root_board[cell // cols, cell % cols] == 0:
            empty0 += 1

    mover[0] = 3 - player
    n_legal[0] = empty0
    size = 1

    board = np.empty_like(root_board)
    used = np.zeros(cells, np.bool_)
    free = np.empty(cells, np.int64)

    for _ in range(iterations):
        board[:, :] = root_board
        node = 0
        empty = empty0

        # 1. Selection
        while n_kids[node] == n_legal[node] and n_kids[node] > 0:
            best = -1
            best_value = -1.0
            child = first[node]

            while child != -1:
                value = index(formula, c, N[node], N[child], W[child], W2[child],
                              prior[child], AN[child], AW[child])

                if value > best_value:
                    best_value = value
                    best = child

                child = sibling[child]

            node = best
            mv = move[node]
            board[mv // cols, mv % cols] = mover[node]
            empty -= 1

        # 2. Expansion
        if n_kids[node] < n_legal[node]:
            mv = pick_untried(board, node, first, sibling, move, used, free)
            p = 3 - mover[node]
            row, col = mv // cols, mv % cols
            if formula == PUCT:
                # P ti le voi (pattern_weight + 1) cua Thao Huong; +1 de o nao cung P > 0
                if psum[node] < 0.0:             # lan dau mo rong `node`
                    psum[node] = 0.0
                    for cell in range(cells):
                        if board[cell // cols, cell % cols] == 0:
                            psum[node] += pattern_weight(board, cell // cols,
                                                         cell % cols, k, p) + 1.0
                prior_mv = (pattern_weight(board, row, col, k, p) + 1.0) / psum[node]
            board[row, col] = p
            empty -= 1

            child = size
            size += 1
            move[child] = mv
            parent[child] = node
            mover[child] = p
            if formula == PUCT:
                prior[child] = prior_mv

            if is_winning_move(board, row, col, k):
                result[child] = p
            elif empty == 0:
                result[child] = 0
            else:
                n_legal[child] = empty

            if first[node] == -1:
                first[node] = child
            else:
                sibling[last[node]] = child

            last[node] = child
            n_kids[node] += 1
            node = child

        # 3. Simulation -> z = diem cua X (nguoi 1): X thang 1, hoa 0.5, O thang 0
        if result[node] != ONGOING:
            winner = result[node]
            z = 0.5 if winner == 0 else (1.0 if winner == 1 else 0.0)
        elif policy_id == VALUE:
            p = 3 - mover[node]                    # nguoi den luot o la
            v = leaf_value(board, k, p, scale)     # diem cua p trong [0, 1]
            z = v if p == 1 else 1.0 - v
        else:
            winner = simulate(board, k, 3 - mover[node], policy_id)
            z = 0.5 if winner == 0 else (1.0 if winner == 1 else 0.0)

        # 4. Backpropagation: W theo goc nhin mover cua tung nut
        while node != -1:
            r = z if mover[node] == 1 else 1.0 - z
            N[node] += 1.0
            W[node] += r
            W2[node] += r * r
            if formula == RAVE:
                # AMAF: con `ch` cua nut tren duong di duoc cong neu nguoi
                # mover[ch] da dat quan vao o move[ch] o bat ky luc nao sau do
                # trong vong nay (ban co cuoi vong cho biet dieu do).
                ch = first[node]
                while ch != -1:
                    mv = move[ch]
                    if board[mv // cols, mv % cols] == mover[ch]:
                        AN[ch] += 1.0
                        AW[ch] += z if mover[ch] == 1 else 1.0 - z
                    ch = sibling[ch]
            node = parent[node]

    moves = np.empty(n_kids[0], np.int64)
    visits = np.empty(n_kids[0], np.float64)
    wins = np.empty(n_kids[0], np.float64)

    i = 0
    child = first[0]
    while child != -1:
        moves[i] = move[child]
        visits[i] = N[child]
        wins[i] = W[child]
        i += 1
        child = sibling[child]

    return moves, visits, wins


class Child:
    __slots__ = ("move", "N", "W")

    def __init__(self, move, N, W):
        self.move = move
        self.N = N
        self.W = W


class Root:
    __slots__ = ("N", "children")

    def __init__(self, N, children):
        self.N = N
        self.children = children


FAST_FORMULAS = tuple(FORMULA_ID)        # "ucb1", ... (bonus)
FAST_ROLLOUTS = tuple(ROLLOUT_IDS) + ("value",)     # + ham gia tri (E6)
POLICY_ID = {**ROLLOUT_IDS, "value": VALUE}
FAST_FINALS = ("max_n", "max_wn")
FAST_SOLVERS = (False,)


class FastMCTSAgent(Agent):
    def __init__(
        self, iterations=1000, c=1.4, seed=None, *,
        formula="ucb1", rollout="random", final="max_n", solver=False
    ):
        super().__init__()
        self.iterations = iterations
        self.c = c
        self.seed = seed
        self.calls = 0

        self.formula = FORMULA_ID[pick(FAST_FORMULAS, "formula", formula)]
        pick(FAST_ROLLOUTS, "rollout", rollout)
        self.policy_id = POLICY_ID[rollout]
        self.final = pick(FAST_FINALS, "final", final)
        pick(FAST_SOLVERS, "solver", solver)

        self.options = {
            "formula": formula,
            "rollout": rollout,
            "final": final,
            "solver": solver,
        }

        extra = "".join(
            f",{k}={v}" for k, v in self.options.items() if v != DEFAULTS[k]
        )
        self.name = f"FastMCTS(it={iterations},c={c}{extra})"
        self.root = None

    def reset(self):
        self.calls = 0
        self.root = None

    def select_move(self, state):
        t0 = time.perf_counter()

        if self.seed is not None:
            seed_numba(self.seed * 1_000_003 + self.calls)
        self.calls += 1

        moves, visits, wins = search(
            state.board,
            state.k,
            state.player,
            self.iterations,
            float(self.c),
            self.policy_id,
            SCALE,
            self.formula,
        )

        if self.final == "max_n":
            best = int(moves[np.argmax(visits)])
        else:
            best = int(moves[np.argmax(wins / visits)])

        kids = [
            Child(int(m), int(n), float(w))
            for m, n, w in zip(moves, visits, wins)
        ]

        self.root = Root(self.iterations, kids)
        self.info = {
            "iterations": self.iterations,
            "time": time.perf_counter() - t0,
            "root": self.root_stats(state),
        }
        return best

    def root_stats(self, state):
        rows = [
            {
                "move": state.move_str(ch.move),
                "N": ch.N,
                "W": ch.W,
                "Q": ch.W / ch.N if ch.N else 0.0,
            }
            for ch in self.root.children
        ]
        return sorted(rows, key=lambda r: -r["N"])