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

from ..games.base import ONGOING, DRAW
from .base import Agent


class Node:
    __slots__ = ("move", "parent", "mover", "children", "untried", "N", "W")

    def __init__(self, move, parent, mover, untried):
        self.move = move          # nước đi dẫn tới nút này (gốc: None)
        self.parent = parent      # nút cha (gốc: None)
        self.mover = mover        # người đã đi `move` (1 hoặc 2)
        self.children = []        # các con đã mở rộng
        self.untried = untried    # các nước hợp lệ CHƯA mở rộng thành con
        self.N = 0                # số lần thăm
        self.W = 0.0              # tổng phần thưởng, theo góc nhìn `mover`

    def uct(self, c):
        """W/N + c * sqrt(ln N_parent / N).  Chỉ gọi khi self.N > 0."""
        # TODO(1): viết đúng công thức trong đề, 1 dòng.
        return ucb1(self.W, self.N, self.parent.N, c)


# ---------------------------------------------------------- 1. formula
def ucb1(W, N, N_parent, c):
    """UCB1 áp cho cây (UCT):  W/N + c * sqrt(ln N_parent / N)."""
    return W / N + c * math.sqrt(math.log(N_parent) / N)


FORMULAS = {"ucb1": ucb1}


# ---------------------------------------------------------- 2. rollout
def random_rollout(state, rng):
    """Hai bên đi ngẫu nhiên tới hết ván (sửa `state` tại chỗ).
    Trả về người thắng: DRAW, 1 hoặc 2."""
    while state.result() == ONGOING:
        state.play(rng.choice(state.legal_moves()))
    return state.result()


ROLLOUTS = {"random": random_rollout}


# ------------------------------------------------------------ 3. final
def max_n(child):
    """Nước được thăm nhiều nhất (mặc định, khuyên dùng)."""
    return child.N


def max_wn(child):
    """Nước có tỉ lệ thắng W/N cao nhất (để so sánh trong E5)."""
    return child.W / child.N


FINALS = {"max_n": max_n, "max_wn": max_wn}


# ----------------------------------------------------------- 4. solver
SOLVERS = (False,)      # True (MCTS-Solver) sẽ thêm ở Sprint 2


def pick(table, kind, value):
    """Tra `value` trong `table`; sai tên thì báo lỗi kèm các lựa chọn đúng."""
    if value not in table:
        raise ValueError(f"{kind}={value!r} không hợp lệ, chọn một trong {list(table)}")
    return table[value] if isinstance(table, dict) else value


def reward(winner, mover):
    """Phần thưởng của `mover` khi ván kết thúc với `winner`
    (winner = DRAW, 1 hoặc 2)."""
    # TODO(2): hoà -> 0.5, mover thắng -> 1.0, còn lại -> 0.0
    if winner == DRAW:
        return 0.5
    return 1.0 if winner == mover else 0.0

DEFAULTS = {"formula": "ucb1", "rollout": "random", "final": "max_n", "solver": False}

class MCTSAgent(Agent):
    def __init__(self, iterations=1000, c=1.4, seed=None, *, formula="ucb1", rollout="random", final="max_n", solver=False):
        super().__init__()
        self.iterations = iterations
        self.c = c
        self.rng = random.Random(seed)   # MỌI lựa chọn ngẫu nhiên đều dùng self.rng
        # Tra tên -> hàm ngay khi tạo agent: gõ sai tên là báo lỗi luôn,
        # không phải đợi tới lúc chạy thí nghiệm.
        self.formula = pick(FORMULAS, "formula", formula)
        self.rollout = pick(ROLLOUTS, "rollout", rollout)
        self.final = pick(FINALS, "final", final)
        self.solver = pick(SOLVERS, "solver", solver)
        self.options = {"formula": formula, "rollout": rollout,
                        "final": final, "solver": solver}
        extra = "".join(f",{k}={v}" for k, v in self.options.items()
                        if v != DEFAULTS[k])
        self.name = f"MCTS(it={iterations},c={c}{extra})"
        self.root = None                 # giữ lại cây sau mỗi lần tìm (để test, E4)

    def select_move(self, state):
        t0 = time.perf_counter()

        # Gốc: chưa có nước nào dẫn tới, mover = người KHÔNG phải đi lúc này.
        # TODO(3): tạo root = Node(...)
        root = Node(None , None , 3 - state.player , list(state.legal_moves()))

        for _ in range(self.iterations):
            s = state.clone()     # mỗi vòng làm trên bản sao, không đụng `state`
            node = root

            # --- 1. Selection ------------------------------------------------
            # TODO(4): khi nút đã mở rộng hết (không còn untried) VÀ có con:
            #          chọn con có uct(self.c) lớn nhất, rồi s.play(con.move)
            while not node.untried and node.children:
                parent = node
                node = max(parent.children,
                       key=lambda ch: self.formula(ch.W, ch.N, parent.N, self.c))
                s.play(node.move)
            # --- 2. Expansion ------------------------------------------------
            # TODO(5): nếu node còn untried:
            #          - lấy ngẫu nhiên 1 nước ra khỏi untried (dùng self.rng)
            #          - ghi lại mover = s.player TRƯỚC khi đi
            #          - s.play(nước đó)
            #          - tạo con với untried = list(s.legal_moves()), gắn vào node
            #          - node = con
            if node.untried:
                i = self.rng.randrange(len(node.untried))
                move = node.untried.pop(i)
                mover = s.player
                s.play(move)
                child = Node(move, node, mover, list(s.legal_moves()))
                node.children.append(child)
                node = child

            # --- 3. Simulation -----------------------------------------------
            # TODO(6): trong khi s.result() == ONGOING: đi 1 nước ngẫu nhiên
            winner = self.rollout(s, self.rng) # DRAW, 1 hoặc 2

            # --- 4. Backpropagation ------------------------------------------
            # TODO(7): đi ngược từ node lên gốc (tới khi node is None):
            #          N += 1,  W += reward(winner, node.mover)
            while node is not None:
                node.N += 1
                node.W += reward(winner, node.mover)
                node = node.parent

        self.root = root
        # Chọn nước cuối cùng theo N LỚN NHẤT (không phải W/N) - xem E5.
        # TODO(8): best = con của root có N lớn nhất
        best = max(root.children, key=self.final)
        self.info = {"iterations": self.iterations,
                     "time": time.perf_counter() - t0,
                     "root": self.root_stats(state)}
        return best.move

    def root_stats(self, state):
        """Bảng W, N, W/N của các con của gốc, sắp theo N giảm dần (dùng cho E4)."""
        rows = [{"move": state.move_str(ch.move), "N": ch.N, "W": ch.W,
                 "Q": ch.W / ch.N if ch.N else 0.0} for ch in self.root.children]
        return sorted(rows, key=lambda r: -r["N"])
