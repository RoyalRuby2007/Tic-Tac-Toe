from __future__ import annotations

from typing import Protocol, TypeVar


MoveT = TypeVar("MoveT")


class GameState(Protocol[MoveT]):
    """Giao dien ma agent dung de doc va mo rong mot trang thai."""

    @property
    def current_player(self) -> int:
        """Nguoi sap di tai trang thai hien tai."""
        ...

    def legal_moves(self) -> list[MoveT]:
        """Tra ve cac nuoc hop le. Van da ket thuc tra danh sach rong."""
        ...

    def play(self, move: MoveT) -> GameState[MoveT]:
        """Tao trang thai moi sau nuoc di, giu nguyen trang thai hien tai."""
        ...

    def outcome(self) -> int | None:
        """Tra nguoi thang, 0 neu hoa, hoac None neu con choi."""
        ...