import numpy as np
from numba import njit


# Ngang, doc, cheo xuong phai, cheo xuong trai.
DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))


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
def window_features(board, k):
    """Dem cac doan dai k chi co quan cua mot ben va o trong.

    features[0, p] dem doan co dung p quan X.
    features[1, p] dem doan co dung p quan O.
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
                    elif cell == -1:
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
def evaluate_board(board, k):
    """Luong gia mot ban chua ket thuc tu goc nhin X."""
    features = window_features(board, k)
    score = 0.0
    weight = 1.0

    for piece_count in range(1, k):
        x_windows = features[0, piece_count]
        o_windows = features[1, piece_count]
        score += weight * (x_windows - o_windows)
        weight *= 4.0

    return score / (1.0 + abs(score))