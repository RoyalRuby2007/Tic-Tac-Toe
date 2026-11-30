"""Test MCTS ban Numba (issue #6). Chay: uv run pytest -q tests/test_fast_mcts.py

Checkpoint cua issue: cung nuoc di voi ban Python, ti le luot tham lech < 5%.
"""
from functools import partial

from uctlab.agents.fast_mcts import FastMCTSAgent
from uctlab.agents.mcts import MCTSAgent
from uctlab.agents.random_agent import RandomAgent
from uctlab.arena import play_match
from uctlab.games.base import DRAW, ONGOING
from uctlab.games.mnk import MNKState

TTT = partial(MNKState, 3, 3, 3)
E = "." * 9


def board(*moves):
    """Ban 3x3, di lan luot cac o (hang, cot), X di truoc."""
    s = MNKState(3, 3, 3)
    for r, c in moves:
        s.play(r * 3 + c)
    return s


def example_from_assignment():
    return board((0, 1), (0, 0), (2, 0), (1, 1))


def shares(agent, state):
    """Ti le luot tham cua tung nuoc o goc: {nuoc: N / tong N}."""
    agent.select_move(state.clone())
    total = sum(ch.N for ch in agent.root.children)
    return {ch.move: ch.N / total for ch in agent.root.children}


def max_gap(a, b):
    return max(abs(a.get(m, 0) - b.get(m, 0)) for m in set(a) | set(b))


def fast_2000(seed):          # Arena goi make_a(seed): seed la tham so vi tri
    return FastMCTSAgent(iterations=2000, seed=seed)


def fast_3000(seed):
    return FastMCTSAgent(iterations=3000, seed=seed)


def python_3000(seed):
    return MCTSAgent(iterations=3000, seed=seed)

# ---------------------------------------------------------- dung luat
def test_root_visits_sum_to_iterations():
    agent = FastMCTSAgent(iterations=500, seed=0)
    agent.select_move(example_from_assignment())
    assert sum(ch.N for ch in agent.root.children) == 500
    assert agent.root.N == 500


def test_example_from_assignment_blocks_diagonal():
    s = example_from_assignment()
    move = FastMCTSAgent(iterations=2000, seed=1).select_move(s)
    assert s.move_str(move) == "c1"


def test_takes_immediate_win():
    s = board((0, 0), (1, 0), (0, 1), (1, 1))
    assert FastMCTSAgent(iterations=1000, seed=2).select_move(s) == 2


def test_blocks_opponent_win():
    s = board((0, 0), (1, 0), (2, 2), (1, 1))
    assert FastMCTSAgent(iterations=2000, seed=3).select_move(s) == 5


def test_does_not_modify_input_state():
    s = example_from_assignment()
    before = (s.board.copy(), s.player, list(s.history))
    FastMCTSAgent(iterations=500, seed=0).select_move(s)
    assert (s.board == before[0]).all()
    assert (s.player, s.history) == before[1:]


def test_same_seed_same_move_and_tree():
    s = MNKState(3, 3, 3)
    a, b = FastMCTSAgent(300, seed=42), FastMCTSAgent(300, seed=42)
    assert a.select_move(s) == b.select_move(s)
    assert [ch.N for ch in a.root.children] == [ch.N for ch in b.root.children]


# ----------------------------------------- checkpoint: so voi ban Python
def test_same_move_as_python_version():
    for s in [example_from_assignment(), MNKState(3, 3, 3)]:
        py = MCTSAgent(iterations=5000, seed=0).select_move(s.clone())
        nb = FastMCTSAgent(iterations=5000, seed=0).select_move(s.clone())
        assert py == nb


def mean_shares(make_agent, state, seeds):
    """Trung binh ti le luot tham qua vai seed, de bot nhieu ngau nhien."""
    runs = [shares(make_agent(seed=s), state) for s in seeds]
    moves = set().union(*runs)
    return {m: sum(r.get(m, 0) for r in runs) / len(runs) for m in moves}


def test_visit_shares_close_to_python_version():
    s = MNKState(3, 3, 3)
    py = mean_shares(partial(MCTSAgent, iterations=20_000), s, seeds=[0, 1, 2])
    nb = mean_shares(partial(FastMCTSAgent, iterations=20_000), s, seeds=[0, 1, 2])
    assert max_gap(py, nb) < 0.05

# ---------------------------------------------------------- choi ca van
def test_self_play_3x3_is_draw():
    for g in range(4):
        s = MNKState(3, 3, 3)
        agents = {1: FastMCTSAgent(3000, seed=10 + g),
                  2: FastMCTSAgent(3000, seed=20 + g)}
        while s.result() == ONGOING:
            s.play(agents[s.player].select_move(s))
        assert s.result() == DRAW


def test_never_loses_to_random_in_arena():
    m = play_match(TTT, fast_2000, partial(RandomAgent),
                   n_games=10, seed=0)
    assert m["a_losses"] == 0


def test_draws_python_mcts_in_arena():
    m = play_match(TTT, fast_3000, python_3000,
                   n_games=6, seed=0)
    assert m["draws"] == 6


# ------------------------------------------------------------------ 9x9
def test_9x9_takes_win():
    s = MNKState.from_rows([E, "O........", ".O.......", E, "..XXXX...",
                            E, "......O..", E, "........O"], k=5)
    move = FastMCTSAgent(iterations=20_000, seed=0).select_move(s)
    assert s.move_str(move) in ("b5", "g5")


def test_9x9_blocks_four():
    s = MNKState.from_rows(["X........", E, "........X", E, "XOOOO....",
                            E, E, "X........", E], k=5)
    move = FastMCTSAgent(iterations=20_000, seed=0).select_move(s)
    assert s.move_str(move) == "f5"