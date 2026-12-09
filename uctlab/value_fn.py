"""Hàm giá trị thay cho rollout (E6, Hoàng Gia).

Ở bước Simulation, thay vì chơi tới hết ván, MCTS hỏi ngay hàm này:
"người đến lượt ở thế cờ này được bao nhiêu điểm?" (thắng 1, hoà 0.5, thua 0).
Kết quả là một số trong [0, 1], cộng vào W như phần thưởng của rollout.

leaf_value(board, k, player)  (bàn m,n,k chưa kết thúc, `player` đến lượt)
    1. `player` có đoạn dài k đã có k-1 quân mình, không có quân đối thủ
       -> đi ô còn lại là thắng ngay:                              1.0
    2. đối thủ có từ 2 Ô KHÁC NHAU mà đi vào là thắng
       -> chặn được một ô, ô kia vẫn thua:                         0.0
    3. còn lại: 0.5 + 0.5 * tanh(điểm mẫu / SCALE)
       điểm mẫu = sum theo đoạn dài k chỉ có một màu của 4^(số quân - 1),
       quân `player` cộng, quân đối thủ trừ (cùng trọng số với
       evaluate_board của Thảo Hương trong mnk_kernels.py).
Bước 1, 2 chỉ xét thắng/thua trong 1 nước nên rẻ: một lượt quét các đoạn.
"""
import math

import numpy as np
from numba import njit

DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))
SCALE = 64.0   # chọn từ experiments/e6_scale_pilot.py (thử 2..256, 60 ván, seed 0)


@njit(cache=True)
def leaf_value(board, k, player, scale):
    """Điểm của `player` (người đến lượt) trong [0, 1]. Không sửa `board`."""
    rows, cols = board.shape
    other = 3 - player
    threat = np.zeros(rows * cols, np.bool_)   # ô đối thủ đi vào là thắng
    n_threats = 0
    score = 0.0
    for dr, dc in DIRECTIONS:
        for r0 in range(rows):
            for c0 in range(cols):
                r1, c1 = r0 + (k - 1) * dr, c0 + (k - 1) * dc
                if not (0 <= r1 < rows and 0 <= c1 < cols):
                    continue
                mine = 0
                theirs = 0
                gap = -1                       # một ô trống trong đoạn
                for t in range(k):
                    rr, cc = r0 + t * dr, c0 + t * dc
                    v = board[rr, cc]
                    if v == player:
                        mine += 1
                    elif v == other:
                        theirs += 1
                    else:
                        gap = rr * cols + cc
                if theirs == 0 and mine > 0:
                    if mine == k - 1:
                        return 1.0             # 1. thắng ngay
                    score += 4.0 ** (mine - 1)
                elif mine == 0 and theirs > 0:
                    if theirs == k - 1 and not threat[gap]:
                        threat[gap] = True
                        n_threats += 1
                    score -= 4.0 ** (theirs - 1)
    if n_threats >= 2:
        return 0.0                             # 2. không chặn kịp
    return 0.5 + 0.5 * math.tanh(score / scale)


def value(state, scale=SCALE):
    """Điểm của người đến lượt ở `state` (MNKState), trong [0, 1].
    Ván đã kết thúc: điểm thật (thắng 1, hoà 0.5, thua 0)."""
    res = state.result()
    if res != -1:
        return 0.5 if res == 0 else float(res == state.player)
    return float(leaf_value(state.board, state.k, state.player, float(scale)))
