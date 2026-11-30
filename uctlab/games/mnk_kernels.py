import numpy as np
from numba import njit


# Ngang, doc, cheo xuong phai, cheo xuong trai.
DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))


@njit(cache=True)
def seed_numba(seed):
    """Khoi tao bo sinh so ngau nhien cua Numba. Goi ham nay trong `__init__` cua MNKState."""
    np.random.seed(seed)

@njit(cache=True)
def is_winning_move(board, row, col, k):
    """Kiem tra xem o vua danh co nam tren day it nhat k quan giong nhau."""
    rows, cols = board.shape
    if not (0 <= row < rows and 0 <= col < cols) or k < 1:
        return False

    player = board[row, col]
    if player == 0:
        return False
    if k == 1:
        return True

    for dr, dc in DIRECTIONS:
        count = 1

        for sign in (-1, 1):
            step_row = sign * dr
            step_col = sign * dc
            r = row + step_row
            c = col + step_col

            while 0 <= r < rows and 0 <= c < cols:
                if board[r, c] != player:
                    break

                count += 1
                if count == k:
                    return True

                r += step_row
                c += step_col

    return False


@njit(cache=True)
def rollout_random(board , k , player):
    """Choi toi khi ket thuc, tra ve nguoi thang (1 hoac 2) hoac DRAW (0)."""
    rows, cols = board.shape
    empty = np.empty((rows * cols,), dtype=np.int64)
    n_empty = 0
    for cell in range(rows * cols):
        if board[cell // cols, cell % cols] == 0:
            empty[n_empty] = cell
            n_empty += 1
    
    while n_empty > 0:
        # Boc 1 o trong ngau nhien, doi o cuoi vao cho no: O(1) moi nuoc.
        i = np.random.randint(n_empty)
        cell = empty[i]
        n_empty -= 1
        empty[i] = empty[n_empty]

        row = cell // cols
        col = cell % cols
        board[row, col] = player
        if is_winning_move(board, row, col, k):
            return player
        player = 3 - player

    return 0 # DRAW

@njit(cache=True)
def window_features(board, k):
    """Dem cac doan dai k chi co quan cua mot ben va o trong.

    features[0, p] dem doan co dung p quan X (nguoi 1).
    features[1, p] dem doan co dung p quan O (nguoi 2).
    """
    rows, cols = board.shape
    features = np.zeros((2, k + 1), dtype=np.int32)

    for dr, dc in DIRECTIONS:
        for row in range(rows):
            for col in range(cols):
                end_row = row + (k - 1) * dr
                end_col = col + (k - 1) * dc

                if not (0 <= end_row < rows and 0 <= end_col < cols):
                    continue

                x_count = 0
                o_count = 0

                for offset in range(k):
                    cell = board[row + offset * dr, col + offset * dc]
                    if cell == 1:
                        x_count += 1
                    elif cell == 2:
                        o_count += 1

                    # Doan co ca X lan O da bi chan.
                    if x_count > 0 and o_count > 0:
                        break

                if x_count > 0 and o_count == 0:
                    features[0, x_count] += 1
                elif o_count > 0 and x_count == 0:
                    features[1, o_count] += 1

    return features


@njit(cache=True)
def evaluate_board(board, k , player):
    """Luong gia mot ban chua ket thuc tu goc nhin player (1 hoac 2).
    Ket qua nam trong (-1 , 1): duong la player dang loi, am la player dang thua.
    """
    features = window_features(board, k)
    score = 0.0
    weight = 1.0

    for piece_count in range(1, k):
        x_windows = features[0, piece_count]
        o_windows = features[1, piece_count]
        score += weight * (x_windows - o_windows)
        weight *= 4.0

    if player == 2:
        score = -score

    # luc nay weight = 4^(k - 1). lay lam thang do de diem khong bi don sat 1.
    return score / (weight + abs(score))