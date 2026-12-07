from functools import lru_cache
from heapq import heappop, heappush
from itertools import combinations, count


class AStar:
    """Tìm lịch tối ưu cho các đơn đang chờ rồi chọn mẻ đầu tiên."""

    def choose(self, queue):
        n = len(queue)
        durations = [order.duration for order in queue]

        # Các mẻ hợp lệ gồm một đơn hoặc hai đơn có cùng loại nước dùng.
        groups = [(i,) for i in range(n)]
        groups.extend(
            (i, j)
            for i, j in combinations(range(n), 2)
            if queue[i].broth == queue[j].broth
        )

        actions = [
            (group, sum(1 << i for i in group), durations[group[0]])
            for group in groups
        ]

        @lru_cache(None)
        def lower_bound(mask):
            # Mỗi đơn còn lại phải chờ ít nhất thời gian nấu món của nó.
            return sum(
                duration
                for i, duration in enumerate(durations)
                if mask & (1 << i)
            )

        # Bit i bằng 1 nghĩa là đơn i chưa được nấu.
        initial = (1 << n) - 1
        serial = count()

        # Mỗi phần tử: (f, số thứ tự, g, các đơn còn lại, mẻ đầu tiên).
        frontier = [(lower_bound(initial), next(serial), 0, initial, ())]
        best = {initial: 0}

        while frontier:
            _, _, cost, mask, first = heappop(frontier)

            if cost != best[mask]:
                continue

            if mask == 0:
                return first

            for group, bits, duration in actions:
                if mask & bits != bits:
                    continue

                child = mask ^ bits

                # Mọi đơn chưa nhận món đều chờ trong thời gian nấu mẻ.
                new_cost = cost + duration * mask.bit_count()

                if new_cost < best.get(child, float("inf")):
                    best[child] = new_cost
                    priority = new_cost + lower_bound(child)
                    heappush(
                        frontier,
                        (
                            priority,
                            next(serial),
                            new_cost,
                            child,
                            first or group,
                        ),
                    )

        raise RuntimeError("Không tìm được lịch.")