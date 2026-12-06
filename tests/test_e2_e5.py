from experiments import e2_never_lose, e4_e5
from uctlab.games.mnk import MNKState


def test_e2_positions_and_threshold():
    positions = e2_never_lose.all_positions()
    assert len(positions) == 4520
    assert e2_never_lose.value(MNKState(3, 3, 3)) == 0          # hoà nếu chơi đúng
    assert e2_never_lose.blunders(positions, 2000, 0) == 0      # kết luận của E2


def test_e2_strategy_tree_counts_leaves():
    for player in (1, 2):
        leaves = e2_never_lose.strategy_tree(2000, 0, mcts_player=player)
        assert leaves["loss"] == 0 and leaves["draw"] > 0


def test_e4_example_position():
    t = e4_e5.e4(iterations=(1000,))
    rows = t[1000]["rows"]
    assert t[1000]["move"] == "c1"
    assert sum(r["N"] for r in rows) == 1000
    assert rows[0]["move"] == "c1"                 # sắp theo N giảm dần
    assert "tab:e4" in e4_e5.latex_e4(t)


def test_e5_ties_shape():
    out = e4_e5.e5_ties(levels=(100,))
    assert out[100]["positions"] == 60
    assert 0 <= out[100]["differ"] <= out[100]["positions"]
