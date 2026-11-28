from __future__ import annotations

from operator import index

import numpy as np

from .base import GameState
from .mnk_kernels import is_winning_move


Move = tuple[int, int]

EMPTY = 0
X = 1
O = -1
DRAW = 0


class MNKState(GameState[Move]):
    """Trang thai ban m hang, n cot, can k quan lien tiep de thang."""

    __slots__ = ("_board", "_k", "_player", "_remaining", "_result")

    def __init__(self, m: int = 3, n: int = 3, k: int = 3) -> None:
        m, n, k = index(m), index(n), index(k)

        if m < 1 or n < 1:
            raise ValueError("So hang va so cot phai lon hon 0.")
        if not 1 <= k <= max(m, n):
            raise ValueError("k phai tu 1 den kich thuoc canh dai nhat.")

        self._board = np.zeros((m, n), dtype=np.int8)
        self._k = k
        self._player = X
        self._remaining = m * n
        self._result: int | None = None

    @property
    def m(self) -> int:
        return self._board.shape[0]

    @property
    def n(self) -> int:
        return self._board.shape[1]

    @property
    def k(self) -> int:
        return self._k

    @property
    def current_player(self) -> int:
        return self._player

    @property
    def board(self) -> np.ndarray:
        """Tra ban sao ban co de agent co the doc hoac cham diem."""
        return self._board.copy()

    def outcome(self) -> int | None:
        return self._result

    def legal_moves(self) -> list[Move]:
        if self._result is not None:
            return []

        # Lay chi so phang cua cac o trong theo thu tu tu tren xuong.
        empty_indices = np.flatnonzero(self._board == EMPTY)
        cols = self.n
        return [divmod(cell, cols) for cell in empty_indices.tolist()]

    def play(self, move: Move) -> MNKState:
        if self._result is not None:
            raise ValueError("Van da ket thuc.")

        raw_row, raw_col = move
        row, col = index(raw_row), index(raw_col)
        if not (0 <= row < self.m and 0 <= col < self.n):
            raise ValueError(f"Nuoc {move} nam ngoai ban.")
        if self._board[row, col] != EMPTY:
            raise ValueError(f"O {move} da co quan.")

        next_board = self._board.copy()
        next_board[row, col] = self._player
        remaining = self._remaining - 1

        result = None
        if is_winning_move(next_board, row, col, self._k):
            result = self._player
        elif remaining == 0:
            result = DRAW

        # Tao ban con tu mang da co, tranh cap phat them ban trong.
        child = MNKState.__new__(MNKState)
        child._board = next_board
        child._k = self._k
        child._player = -self._player
        child._remaining = remaining
        child._result = result
        return child

    def __str__(self) -> str:
        symbols = {EMPTY: ".", X: "X", O: "O"}
        return "\n".join(
            " ".join(symbols[int(cell)] for cell in row)
            for row in self._board
        )