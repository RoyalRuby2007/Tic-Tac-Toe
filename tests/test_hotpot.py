"""Test Bài 2 - xếp mẻ nấu quán lẩu (Thảo Hương).
Chạy: uv run pytest -q tests/test_hotpot.py
"""
import random
from functools import lru_cache

import pytest

from uctlab.scheduling.astar import AStar
from uctlab.scheduling.model import MENU, Order
from uctlab.scheduling.policies import FIFO, ShortestFirst
from uctlab.scheduling.simulator import KitchenSimulator

BROTHS = list(MENU)


def best_cost(queue):
    """Vét cạn (quy hoạch động trên tập con): tổng thời điểm xong món của các
    đơn trong hàng chờ, nhỏ nhất có thể, với mẻ 1 đơn hoặc 2 đơn cùng món."""
    n = len(queue)

    @lru_cache(None)
    def f(mask):
        if mask == 0:
            return 0
        left = [i for i in range(n) if mask >> i & 1]
        best = None
        for a in left:
            groups = [(a,)] + [(a, b) for b in left if b > a and queue[a].broth == queue[b].broth]
            for g in groups:
                cost = queue[a].duration * len(left) + f(mask ^ sum(1 << i for i in g))
                best = cost if best is None else min(best, cost)
        return best

    return f((1 << n) - 1)


def random_queue(rng, n):
    return tuple(Order(f"d{i}", 0, rng.choice(BROTHS)) for i in range(n))


def test_astar_first_batch_is_optimal():
    """A* chỉ trả mẻ ĐẦU của lịch tối ưu: nấu mẻ đó trước rồi xếp phần còn lại
    tối ưu phải ra đúng chi phí tối ưu của cả hàng chờ (300 hàng chờ, <= 8 đơn)."""
    rng = random.Random(0)
    for _ in range(300):
        q = random_queue(rng, rng.randint(1, 8))
        first = AStar().choose(q)
        rest = tuple(o for i, o in enumerate(q) if i not in first)
        assert q[first[0]].duration * len(q) + best_cost(rest) == best_cost(q)


@pytest.mark.parametrize("policy", [FIFO(), ShortestFirst(), AStar()])
def test_batches_are_valid(policy):
    """Mỗi mẻ: 1 hoặc 2 đơn cùng món; không nấu trước khi đơn đến; bếp nấu
    một mẻ một lúc; mỗi đơn được nấu đúng một lần."""
    rng = random.Random(1)
    orders = [Order(f"d{i}", rng.randint(0, 30), rng.choice(BROTHS)) for i in range(25)]
    by_id = {o.id: o for o in orders}
    plan = KitchenSimulator().run(orders, policy)
    seen = [i for b in plan for i in b.ids]
    assert sorted(seen) == sorted(by_id)
    for prev, b in zip([None] + plan, plan):
        assert 1 <= len(b.ids) <= 2
        assert len({by_id[i].broth for i in b.ids}) == 1
        assert all(by_id[i].arrival <= b.start for i in b.ids)
        assert b.end - b.start == MENU[by_id[b.ids[0]].broth]
        assert prev is None or prev.end <= b.start


def test_fifo_pairs_same_broth():
    q = (Order("a", 0, "Nam"), Order("b", 0, "Tom Yum"), Order("c", 0, "Nam"))
    assert FIFO().choose(q) == (0, 2)
    assert ShortestFirst().choose(q) == (0, 2)       # Nam nấu nhanh nhất (2 phút)


def test_astar_prefers_pairing_and_short_batches():
    # 2 đơn Nam ghép được (2 phút cho cả hai) nên nấu trước Tom Yum (4 phút)
    q = (Order("a", 0, "Tom Yum"), Order("b", 0, "Nam"), Order("c", 0, "Nam"))
    assert sorted(AStar().choose(q)) == [1, 2]
