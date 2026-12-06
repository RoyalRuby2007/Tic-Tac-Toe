import numpy as np
from numba import njit


# Ngang, dọc, chéo xuống phải, chéo xuống trái.
DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))


@njit(cache=True)
def seed_numba(seed):
    """Đặt seed cho bộ sinh số ngẫu nhiên bên trong Numba."""
    np.random.seed(seed)


@njit(cache=True)
def is_winning_move(board, row, col, k):
    """Kiểm tra dãy ít nhất k quân cùng loại đi qua ô vừa đánh."""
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
def rollout_random(board, k, player):
    """Chơi ngẫu nhiên tới cuối ván. Trả 1/2 nếu có người thắng, 0 nếu hòa."""
    rows, cols = board.shape
    empty = np.empty(rows * cols, dtype=np.int64)
    n_empty = 0

    for cell in range(rows * cols):
        if board[cell // cols, cell % cols] == 0:
            empty[n_empty] = cell
            n_empty += 1

    while n_empty > 0:
        # Bốc một ô trống rồi lấy ô cuối lấp vào vị trí vừa bốc.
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

    return 0


@njit(cache=True)
def window_features(board, k):
    """Đếm các đoạn dài k chỉ chứa quân một bên và ô trống.

    features[0, p] đếm đoạn có đúng p quân X.
    features[1, p] đếm đoạn có đúng p quân O.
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

                    if x_count > 0 and o_count > 0:
                        break

                if x_count > 0 and o_count == 0:
                    features[0, x_count] += 1
                elif o_count > 0 and x_count == 0:
                    features[1, o_count] += 1

    return features


@njit(cache=True)
def evaluate_board(board, k, player):
    """Lượng giá bàn đang chơi theo góc nhìn của player."""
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

    return score / (weight + abs(score))


# Các chính sách dùng ở bước Simulation của MCTS.
ROLLOUT_IDS = {"random": 0, "heuristic": 1, "pattern": 2}


@njit(cache=True)
def pattern_weight(board, row, col, k, player):
    """Tính trọng số của ô trống từ các đoạn dài k đi qua ô đó."""
    rows, cols = board.shape
    weight = 0.0

    for dr, dc in DIRECTIONS:
        for offset in range(k):
            # Ô ứng viên nằm ở vị trí offset trong đoạn đang xét.
            r = row - offset * dr
            c = col - offset * dc
            end_r = r + (k - 1) * dr
            end_c = c + (k - 1) * dc

            if not (
                0 <= r < rows and 0 <= c < cols
                and 0 <= end_r < rows and 0 <= end_c < cols
            ):
                continue

            own = 0
            enemy = 0
            for _ in range(k):
                piece = board[r, c]
                own += piece == player
                enemy += piece == 3 - player
                r += dr
                c += dc

            if enemy == 0:
                weight += 4.0 ** own
            if own == 0:
                weight += 4.0 ** enemy

    return weight


@njit(cache=True)
def guided_move(board, k, player, policy_id, candidates, weights):
    """Chọn một ô cho rollout. Trả chỉ số ô hoặc -1 nếu bàn đầy."""
    rows, cols = board.shape
    count = 0

    # Tìm các ô trống có quân trong 8 ô xung quanh.
    for r in range(rows):
        for c in range(cols):
            if board[r, c] != 0:
                continue

            nearby = False
            for rr in range(max(0, r - 1), min(rows, r + 2)):
                for cc in range(max(0, c - 1), min(cols, c + 2)):
                    if board[rr, cc] != 0:
                        nearby = True
                        break
                if nearby:
                    break

            if nearby:
                candidates[count] = r * cols + c
                count += 1

    # Bàn trống: chọn đều nước mở đầu. Bàn đầy: kết thúc rollout.
    if count == 0:
        for cell in range(rows * cols):
            if board[cell // cols, cell % cols] == 0:
                candidates[count] = cell
                count += 1

        if count == 0:
            return -1

        return candidates[np.random.randint(count)]

    # Thử thắng trước. Nếu mình chưa thắng được, thử tìm ô cần chặn.
    for side in (player, 3 - player):
        for i in range(count):
            cell = candidates[i]
            r, c = divmod(cell, cols)

            board[r, c] = side
            wins = is_winning_move(board, r, c, k)
            board[r, c] = 0

            if wins:
                return cell

    # Pattern: lấy mẫu theo trọng số tích lũy.
    if policy_id == 2:
        total = 0.0

        for i in range(count):
            r, c = divmod(candidates[i], cols)
            total += pattern_weight(board, r, c, k, player)
            weights[i] = total

        if total > 0:
            target = np.random.random() * total
            for i in range(count):
                if target < weights[i]:
                    return candidates[i]

    # Heuristic, hoặc tổng trọng số bằng 0: bốc đều các ô ứng viên.
    return candidates[np.random.randint(count)]


@njit(cache=True)
def simulate(board, k, player, policy_id):
    """Chạy một ván rollout trên bàn làm việc và trả kết quả cuối ván."""
    if policy_id == 0:
        return rollout_random(board, k, player)

    candidates = np.empty(board.size, dtype=np.int64)
    weights = np.empty(board.size, dtype=np.float64)

    while True:
        cell = guided_move(board, k, player, policy_id, candidates, weights)
        if cell < 0:
            return 0

        r, c = divmod(cell, board.shape[1])
        board[r, c] = player

        if is_winning_move(board, r, c, k):
            return player

        player = 3 - player