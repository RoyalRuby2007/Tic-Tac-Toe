from .model import Batch, Order
from .policies import Policy


class KitchenSimulator:
    def run(self, orders: list[Order], policy: Policy) -> list[Batch]:
        stream = sorted(orders, key=lambda order: order.arrival)
        ready = []
        history = []
        now = 0
        cursor = 0

        while ready or cursor < len(stream):
            if not ready:
                now = max(now, stream[cursor].arrival)

            # Nhận tất cả đơn đã đến trước hoặc đúng lúc bếp rảnh.
            while cursor < len(stream) and stream[cursor].arrival <= now:
                ready.append(stream[cursor])
                cursor += 1

            indexes = policy.choose(tuple(ready))
            chosen = [ready[i] for i in indexes]

            # Xóa chỉ số lớn trước để các chỉ số nhỏ giữ đúng vị trí.
            for i in sorted(indexes, reverse=True):
                ready.pop(i)

            end = now + chosen[0].duration
            history.append(
                Batch(
                    start=now,
                    end=end,
                    ids=tuple(order.id for order in chosen),
                )
            )
            now = end

        return history