from __future__ import annotations

from operator import index

import numpy as np

from .base import DRAW, ONGOING, GameState
from .mnk_kernels import evaluate_board, is_winning_move, rollout_random


EMPTY = 0
X = 1
O = 2
SYMBOLS = {EMPTY: ".", X: "X", O: "O"}


class MNKState(GameState):
    """Ban m hang, n cot, can it nhat k quan lien tiep de thang.

    Nuoc di la so o row * n + col (hang 0 la hang tren cung, cot 0 la cot trai cung).
    """

    __slots__ = ("_board", "_k", "player", "_remaining", "_result" , "_history")
    def __init__(self, m: int = 3, n: int = 3, k: int = 3) -> None:
        m, n, k = index(m), index(n), index(k)

        if m < 1 or n < 1:
            raise ValueError("So hang va so cot phai lon hon 0.")
        if not 1 <= k <= max(m, n):
            raise ValueError("k phai tu 1 den kich thuoc canh dai nhat.")

        self._board = np.zeros((m, n), dtype=np.int8)
        self._k = k
        self.player = X
        self._remaining = m * n
        self._result = ONGOING
        self._history: list[int] = []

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
    def history(self) -> list[int]:
        """Cac nuoc da di theo thu tu (doc thoi, dung sua)."""
        return self._history

    @property
    def board(self) -> np.ndarray:
        """Tra ve ban sao ban co de ben goi co the doc hoac dung lam dac trung."""
        return self._board.copy()

    def result(self) -> int:
        """Tra ve ONGOING, DRAW, x (1) hoac O (2) khi van ket thuc.  Khong sua self."""
        return self._result

    def evaluate(self) -> float:
        """Cham diem theo goc nhin nguoi den luot, trong [-1 , 1]. Diem cao co loi cho ho"""
        if self._result == DRAW:
            return 0.0

        if self._result != ONGOING:
            return 1.0 if self._result == self.player else -1.0

        return float(evaluate_board(self._board, self._k, self.player))

    def legal_moves(self) -> list[int]:
        if self._result != ONGOING:
            return []
        return np.flatnonzero(self._board == EMPTY).tolist()

    def play(self, move: int) -> None:
        if self._result != ONGOING:
            raise ValueError("Van da ket thuc.")

        move = index(move)
        if not 0 <= move < self.m * self.n:
            raise ValueError(f"Nuoc {move} nam ngoai ban.")
        row, col = divmod(move, self.n)
        if self._board[row, col] != EMPTY:
            raise ValueError(f"O {move} da co quan.")

        self._board[row, col] = self.player
        self._history.append(move)
        self._remaining -= 1

        if is_winning_move(self._board, row, col, self._k):
            self._result = self.player
        elif self._remaining == 0:
            self._result = DRAW

        self.player = 3 - self.player  # doi luot

    def undo(self) -> None:
        if not self._history:
            raise ValueError("Khong co nuoc nao de hoan tac.")

        move = self._history.pop()
        row, col = divmod(move, self.n)
        self._board[row, col] = EMPTY
        self._remaining += 1
        self.player = 3 - self.player
        self._result = ONGOING

    def clone(self) -> MNKState:
        child = MNKState.__new__(MNKState)
        child._board = self._board.copy()
        child._k = self._k
        child.player = self.player
        child._remaining = self._remaining
        child._result = self._result
        child._history = self._history.copy()
        return child

    def key(self):
        """Khoa cho bang chuyen vi: cung ban co va cung nguoi den luot."""
        return (self._board.tobytes(), self.player)

    def rollout(self, policy="random"):
        """Choi ngau nhien toi het van tren ban sao, tra ve nguoi thang."""
        if self._result != ONGOING:
            return self._result
        if policy != "random":
            raise ValueError(f"Chua ho tro policy {policy!r}.")

        return int(rollout_random(self._board.copy(), self._k, self.player))

    def move_str(self, move: int) -> str:
        """So o -> ten o kieu co vua. Vi du ban 3x3: 8 -> 'c1', 0 -> 'a3'"""
        row, col = divmod(move, self.n)
        return f"{chr(ord('a') + col)}{self.m - row}"
    
    def parse_move(self , text: str) -> int:
        """Ten o -> so o(nguoc lai cua move_str). Vi du 'c1' -> 8"""
        col = ord(text[0].lower()) - ord('a')
        row = self.m - int(text[1:])
        return row * self.n + col

    @classmethod
    def from_rows(cls , rows , k = None , player = None) -> MNKState:
        """Dung the co tu chuoi, vi du ["OX." , ".O." , "X.."]."""
        m , n = len(rows) , len(rows[0])
        state = cls(m , n , k if k is not None else min(m , n))
        counts = {X: 0 , O: 0}

        for row , line in enumerate(rows):
            for col , ch in enumerate(line):
                value = {"X" : X , "O" : O}.get(ch.upper() , EMPTY)
                if value != EMPTY:
                    state._board[row , col] = value
                    state._history.append(row * n + col)
                    counts[value] += 1

        state._remaining = m * n - counts[X] - counts[O]
        if player is not None:
            state.player = player
        else:
            state.player = X if counts[X] == counts[O] else O

        for move in state._history:
            row , col = divmod(move , n)
            if is_winning_move(state._board , row , col , state._k):
                state._result = int(state._board[row , col])
                break
        else:
            if state._remaining == 0:
                state._result = DRAW

        return state

    def __str__(self) -> str:
        return "\n".join(
            " ".join(SYMBOLS[int(cell)] for cell in row)
            for row in self._board
        )
