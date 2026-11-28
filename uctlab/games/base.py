from __future__ import annotations

from typing import Protocol, TypeVar


MoveT = TypeVar("MoveT")


class GameState(Protocol[MoveT]):
    """Giao dien chung de agent doc va mo rong trang thai tro choi."""

    @property
    def current_player(self) -> int:
        """Tra ve nguoi sap di."""
        ...

    def legal_moves(self) -> list[MoveT]:
        """Tra ve cac nuoc hop le, hoac danh sach rong neu van da ket thuc."""
        ...

    def play(self, move: MoveT) -> GameState[MoveT]:
        """Tra ve trang thai moi sau nuoc di va giu nguyen trang thai hien tai."""
        ...

    def outcome(self) -> int | None:
        """Tra ve nguoi thang, 0 neu hoa, hoac None neu van con tiep dien."""
        ...