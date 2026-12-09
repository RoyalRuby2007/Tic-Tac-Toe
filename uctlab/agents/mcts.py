"""MCTS-UCT, bản Python dễ đọc (issue #4).

Một vòng lặp (iteration) gồm 4 bước:
    1. Selection        từ gốc đi xuống, mỗi tầng chọn con có UCT lớn nhất
    2. Expansion        tới nút còn nước chưa thử thì thêm 1 con mới
    3. Simulation       từ con mới, hai bên đánh ngẫu nhiên tới hết ván
    4. Backpropagation  cộng kết quả vào N, W của mọi nút trên đường đi

Quy ước quan trọng nhất: W của một nút tính theo góc nhìn của `mover`,
tức người VỪA ĐI nước dẫn tới nút đó. Nhờ vậy ở mọi tầng, nút cha chỉ cần
chọn con có điểm cao nhất (không phải đổi dấu).
Phần thưởng: thắng = 1, hoà = 0.5, thua = 0.

THAM SỐ MỞ RỘNG (issue #7) - chuẩn bị cho các thí nghiệm Sprint 2:
    formula  công thức chọn con ở bước Selection    hiện có: "ucb1"
    rollout  cách chơi ở bước Simulation             hiện có: "random"
    final    cách chọn nước cuối cùng                hiện có: "max_n", "max_wn" (E5)
    solver   MCTS-Solver (đánh dấu nút đã chắc thắng/thua)   hiện chỉ có False
Mỗi lựa chọn là một mục trong từ điển FORMULAS / ROLLOUTS / FINALS bên dưới.
Thêm biến thể mới (bỏ căn, bỏ ln, PUCT, rollout heuristic, ...) = viết thêm
một hàm và thêm một dòng vào từ điển; không phải sửa thân select_move.
Mặc định (ucb1, random, max_n, False) chạy Y HỆT bản trước #7: cùng seed ra
cùng cây, cùng nước.
"""
import math
import random
import time
from functools import partial

from ..games.base import DRAW, ONGOING
from ..games.mnk_kernels import seed_numba
from ..value_fn import value
from .base import Agent


class Node:
    __slots__ = ("move", "parent", "mover", "children", "untried", "N", "W")

    def __init__(self, move, parent, mover, untried):
        self.move = move
        self.parent = parent
        self.mover = mover
        self.children = []
        self.untried = untried
        self.N = 0
        self.W = 0.0

    def uct(self, c):
        """Điểm UCT của nút đã được thăm."""
        return ucb1(self.W, self.N, self.parent.N, c)


def ucb1(W, N, N_parent, c):
    return W / N + c * math.sqrt(math.log(N_parent) / N)


def no_sqrt(W, N, N_parent, c):
    """Bỏ căn (bonus):  W/N + c * ln N_parent / N."""
    return W / N + c * math.log(N_parent) / N


def no_ln(W, N, N_parent, c):
    """Bỏ ln (bonus):  W/N + c * sqrt(N_parent / N)."""
    return W / N + c * math.sqrt(N_parent / N)


# Bản Python chỉ có các công thức cần (W, N, N cha, c). UCB1-Tuned, PUCT,
# RAVE cần thêm thống kê ở nút: chỉ có trong bản Numba (fast_mcts.py).
FORMULAS = {"ucb1": ucb1, "no_sqrt": no_sqrt, "no_ln": no_ln}


def random_rollout(state, rng):
    """Hai bên lần lượt chọn ngẫu nhiên tới cuối ván."""
    while state.result() == ONGOING:
        state.play(rng.choice(state.legal_moves()))

    return state.result()


def guided_rollout(state, rng, policy):
    """Lấy seed từ agent rồi chạy rollout Numba trên trạng thái hiện tại."""
    seed_numba(rng.getrandbits(32))
    return state.rollout(policy)


def value_rollout(state, rng):
    """Không chơi tiếp: hỏi hàm giá trị (uctlab/value_fn.py, E6).
    Trả về SỐ THỰC = điểm của X (người 1) trong [0, 1]; reward() hiểu được."""
    v = value(state)
    return v if state.player == 1 else 1.0 - v


ROLLOUTS = {
    "random": random_rollout,
    "heuristic": partial(guided_rollout, policy="heuristic"),
    "pattern": partial(guided_rollout, policy="pattern"),
    "value": value_rollout,
}


def max_n(child):
    return child.N


def max_wn(child):
    return child.W / child.N


FINALS = {"max_n": max_n, "max_wn": max_wn}
SOLVERS = (False,)


def pick(table, kind, value):
    """Kiểm tra lựa chọn và trả hàm hoặc giá trị tương ứng."""
    if value not in table:
        raise ValueError(f"{kind}={value!r} không hợp lệ, chọn một trong {list(table)}")

    return table[value] if isinstance(table, dict) else value


def reward(winner, mover):
    """winner = DRAW, 1, 2; hoặc số thực (value_rollout) = điểm của X."""
    if isinstance(winner, float):
        return winner if mover == 1 else 1.0 - winner
    if winner == DRAW:
        return 0.5
    return 1.0 if winner == mover else 0.0


DEFAULTS = {
    "formula": "ucb1",
    "rollout": "random",
    "final": "max_n",
    "solver": False,
}


class MCTSAgent(Agent):
    def __init__(
        self, iterations=1000, c=1.4, seed=None, *,
        formula="ucb1", rollout="random", final="max_n", solver=False
    ):
        super().__init__()
        self.iterations = iterations
        self.c = c
        self.rng = random.Random(seed)

        self.formula = pick(FORMULAS, "formula", formula)
        self.rollout = pick(ROLLOUTS, "rollout", rollout)
        self.final = pick(FINALS, "final", final)
        self.solver = pick(SOLVERS, "solver", solver)

        self.options = {
            "formula": formula,
            "rollout": rollout,
            "final": final,
            "solver": solver,
        }

        extra = "".join(
            f",{k}={v}" for k, v in self.options.items() if v != DEFAULTS[k]
        )
        self.name = f"MCTS(it={iterations},c={c}{extra})"
        self.root = None

    def select_move(self, state):
        t0 = time.perf_counter()
        root = Node(None, None, 3 - state.player, list(state.legal_moves()))

        for _ in range(self.iterations):
            s = state.clone()
            node = root

            # 1. Selection
            while not node.untried and node.children:
                parent = node
                node = max(
                    parent.children,
                    key=lambda ch: self.formula(ch.W, ch.N, parent.N, self.c),
                )
                s.play(node.move)

            # 2. Expansion
            if node.untried:
                i = self.rng.randrange(len(node.untried))
                move = node.untried.pop(i)
                mover = s.player
                s.play(move)

                child = Node(move, node, mover, list(s.legal_moves()))
                node.children.append(child)
                node = child

            # 3. Simulation
            winner = self.rollout(s, self.rng)

            # 4. Backpropagation
            while node is not None:
                node.N += 1
                node.W += reward(winner, node.mover)
                node = node.parent

        self.root = root
        best = max(root.children, key=self.final)
        self.info = {
            "iterations": self.iterations,
            "time": time.perf_counter() - t0,
            "root": self.root_stats(state),
        }
        return best.move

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