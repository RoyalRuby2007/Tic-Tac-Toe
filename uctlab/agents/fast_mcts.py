"""MCTS-UCT ban Numba: cay luu bang cac mang (issue #6).

Cung thuat toan voi mcts.py (ban Python), chi khac cach luu cay:
moi nut la mot chi so i, cac thong tin cua nut nam o o thu i cua cac mang.
Quy uoc giu nguyen: W cua mot nut tinh theo goc nhin `mover` (nguoi vua di
nuoc dan toi nut do); thang = 1, hoa = 0.5, thua = 0; nuoc cuoi chon theo N.
"""
import time

import numpy as np
from numba import njit

from ..games.mnk_kernels import is_winning_move, rollout_random, seed_numba
from .base import Agent
from .mcts import DEFAULTS, pick

ONGOING = -1  # trong mang `result`: van o nut nay chua ket thuc

@njit(cache=True)
def pick_untried(board, node, first, sibling, move, used, free):
    """Boc ngau nhien 1 o trong chua la con cua `node`."""
    rows, cols = board.shape

    child = first[node]
    while child != -1:                    # danh dau cac nuoc da co con
        used[move[child]] = True
        child = sibling[child]

    n_free = 0
    for cell in range(rows * cols):
        if board[cell // cols, cell % cols] == 0 and not used[cell]:
            free[n_free] = cell
            n_free += 1

    child = first[node]
    while child != -1:                    # xoa dau de lan sau dung lai `used`
        used[move[child]] = False
        child = sibling[child]

    return free[np.random.randint(n_free)]

@njit(cache=True)
def search(root_board, k, player, iterations, c):
    """Chay `iterations` vong MCTS tu the co root_board, nguoi `player` di.

    Tra ve (nuoc, N, W) cua cac con cua goc, theo thu tu mo rong.
    """
    rows, cols = root_board.shape
    cells = rows * cols
    cap = iterations + 1              # moi vong them toi da 1 nut

    # ---- cay: nut i nam o o thu i cua moi mang ----------------------
    move = np.full(cap, -1, np.int64)     # nuoc dan toi nut
    parent = np.full(cap, -1, np.int64)   # nut cha (goc: -1)

    mover = np.zeros(cap, np.int64)          # nguoi vua di `move`
    first = np.full(cap, -1, np.int64)       # con dau tien
    last = np.full(cap, -1, np.int64)        # con cuoi cung
    sibling = np.full(cap, -1, np.int64)     # anh/em ke tiep
    n_kids = np.zeros(cap, np.int64)         # so con da mo rong
    n_legal = np.zeros(cap, np.int64)        # so nuoc hop le o nut
    result = np.full(cap, ONGOING, np.int64) # 0 hoa, 1/2 thang
    N = np.zeros(cap, np.float64)
    W = np.zeros(cap, np.float64)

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

        # ---- 1. Selection ------------------------------------------
        while n_kids[node] == n_legal[node] and n_kids[node] > 0:
            log_n = np.log(N[node])
            best = -1
            best_value = -1.0
            child = first[node]
            while child != -1:
                value = W[child] / N[child] + c * np.sqrt(log_n / N[child])
                if value > best_value:
                    best_value = value
                    best = child
                child = sibling[child]
            node = best
            mv = move[node]
            board[mv // cols, mv % cols] = mover[node]
            empty -= 1

    # ---- 2. Expansion ------------------------------------------
        if n_kids[node] < n_legal[node]:
            mv = pick_untried(board, node, first, sibling, move, used, free)
            p = 3 - mover[node]            # nguoi den luot o `node`
            row, col = mv // cols, mv % cols
            board[row, col] = p
            empty -= 1

            child = size
            size += 1
            move[child] = mv
            parent[child] = node
            mover[child] = p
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

    # ---- 3. Simulation -----------------------------------------
        if result[node] != ONGOING:
            winner = result[node]
        else:
            winner = rollout_random(board, k, 3 - mover[node])

        # ---- 4. Backpropagation ------------------------------------
        while node != -1:
            N[node] += 1.0
            if winner == 0:
                W[node] += 0.5
            elif winner == mover[node]:
                W[node] += 1.0
            node = parent[node]

    # ---- gom thong ke cac con cua goc ----------------------------------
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
    """Mot con cua goc, cung ten thuoc tinh voi Node trong mcts.py."""
    __slots__ = ("move", "N", "W")

    def __init__(self, move, N, W):
        self.move, self.N, self.W = move, N, W


class Root:
    __slots__ = ("N", "children")

    def __init__(self, N, children):
        self.N, self.children = N, children

# Ban Numba moi co cac lua chon nay (cung ten voi mcts.py). Muon them
# bien the thi phai sua trong ham search (@njit), khong chi them mot dong.
FAST_FORMULAS = ("ucb1",)
FAST_ROLLOUTS = ("random",)
FAST_FINALS = ("max_n", "max_wn")
FAST_SOLVERS = (False,)
class FastMCTSAgent(Agent):
    def __init__(self, iterations=1000, c=1.4, seed=None, *, formula="ucb1", rollout="random", final="max_n", solver=False):
        super().__init__()
        self.iterations = iterations
        self.c = c
        self.seed = seed
        self.calls = 0
        pick(FAST_FORMULAS, "formula", formula)
        pick(FAST_ROLLOUTS, "rollout", rollout)
        self.final = pick(FAST_FINALS, "final", final)
        pick(FAST_SOLVERS, "solver", solver)
        self.options = {"formula": formula, "rollout": rollout,
                        "final": final, "solver": solver}
        extra = "".join(f",{k}={v}" for k, v in self.options.items()
                        if v != DEFAULTS[k])
        self.name = f"FastMCTS(it={iterations},c={c}{extra})"
        self.root = None

    def reset(self):
        self.calls = 0
        self.root = None

    def select_move(self, state):
        t0 = time.perf_counter()
        if self.seed is not None:
            # Dat lai hat giong moi lan goi: hai agent cung chay khong
            # lam lech day so ngau nhien cua nhau.
            seed_numba(self.seed * 1_000_003 + self.calls)
        self.calls += 1

        moves, visits, wins = search(state.board, state.k, state.player,
                                     self.iterations, float(self.c))
        if self.final == "max_n":
            best = int(moves[np.argmax(visits)])  # N lon nhat, hoa thi con som nhat
        else:
            best = int(moves[np.argmax(wins / visits)])  # W/N lon nhat (E5)

        kids = [Child(int(m), int(n), float(w))
                for m, n, w in zip(moves, visits, wins)]
        self.root = Root(self.iterations, kids)
        self.info = {"iterations": self.iterations,
                     "time": time.perf_counter() - t0,
                     "root": self.root_stats(state)}
        return best

    def root_stats(self, state):
        """Bang W, N, W/N cac con cua goc, sap theo N giam dan (giong mcts.py)."""
        rows = [{"move": state.move_str(ch.move), "N": ch.N, "W": ch.W,
                 "Q": ch.W / ch.N if ch.N else 0.0} for ch in self.root.children]
        return sorted(rows, key=lambda r: -r["N"])