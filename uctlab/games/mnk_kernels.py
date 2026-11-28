from numba import njit


@njit(cache=True)
def is_winning_move(board, row, col, k):
    """Tra True neu o (row, col) nam tren mot day it nhat k quan giong nhau.

    board la mang NumPy hai chieu. O trong co gia tri 0.
    """
    rows, cols = board.shape

    if not (0 <= row < rows and 0 <= col < cols) or k < 1:
        return False

    player = board[row, col]
    if player == 0:
        return False

    if k == 1:
        return True

    # Ngang, doc, cheo xuong phai, cheo xuong trai.
    directions = ((0, 1), (1, 0), (1, 1), (1, -1))

    for dr, dc in directions:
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