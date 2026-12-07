from typing import Protocol

from .model import Order


class Policy(Protocol):
    """Một chính sách nhận hàng chờ và trả chỉ số các đơn sẽ nấu chung."""

    def choose(self, queue: tuple[Order, ...]) -> tuple[int, ...]: ...


def pair_with_first_match(queue, first):
    """Ghép đơn đã chọn với đơn cùng món đến sớm nhất, nếu có."""
    for j, other in enumerate(queue):
        if j != first and other.broth == queue[first].broth:
            return first, j
    return (first,)


class FIFO:
    def choose(self, queue):
        # Hàng chờ đã được xếp theo thời điểm gọi.
        return pair_with_first_match(queue, 0)


class ShortestFirst:
    def choose(self, queue):
        first = min(range(len(queue)), key=lambda i: queue[i].duration)
        return pair_with_first_match(queue, first)