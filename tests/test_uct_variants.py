"""Test các biến thể công thức UCT (bonus B2/B3).
Chạy: uv run pytest -q tests/test_uct_variants.py
"""
import math

import numpy as np
import pytest

from experiments import b1_bandit
from uctlab.agents.fast_mcts import FAST_FORMULAS, FastMCTSAgent, index
from uctlab.agents.mcts import FORMULAS, MCTSAgent
from uctlab.games.mnk import MNKState

EXAMPLE = ["OX.", ".O.", "X.."]


def test_python_formulas():
    assert FORMULAS["no_sqrt"](3, 4, 20, 1.4) == pytest.approx(0.75 + 1.4 * math.log(20) / 4)
    assert FORMULAS["no_ln"](3, 4, 20, 1.4) == pytest.approx(0.75 + 1.4 * math.sqrt(5))


@pytest.mark.parametrize("name,fid", [("ucb1", 0), ("no_sqrt", 1), ("no_ln", 2)])
def test_numba_index_same_as_python(name, fid):
    assert index(fid, 1.4, 20.0, 4.0, 3.0, 0.0, 0.0, 0.0, 0.0) == \
        pytest.approx(FORMULAS[name](3.0, 4.0, 20.0, 1.4))


def test_tuned_caps_variance_at_quarter():
    # V lớn (phần thưởng 0/1 xen kẽ) -> min(1/4, V) = 1/4
    v = index(3, 0.0, 100.0, 4.0, 2.0, 2.0, 0.0, 0.0, 0.0)
    assert v == pytest.approx(0.5 + math.sqrt(math.log(100) / 4 * 0.25))


def test_puct_and_rave_formulas():
    assert index(4, 1.4, 100.0, 4.0, 2.0, 0.0, 0.3, 0.0, 0.0) == \
        pytest.approx(0.5 + 1.4 * 0.3 * 10 / 5)
    # N cha = k = 1000 -> beta = 1/2
    q = index(5, 0.0, 1000.0, 10.0, 2.0, 0.0, 0.0, 50.0, 40.0)
    assert q == pytest.approx(0.5 * 0.2 + 0.5 * 0.8)


@pytest.mark.parametrize("formula", FAST_FORMULAS)
def test_every_formula_runs_and_counts(formula):
    s = MNKState.from_rows(EXAMPLE)
    agent = FastMCTSAgent(iterations=2000, seed=0, formula=formula)
    move = agent.select_move(s.clone())
    assert sum(ch.N for ch in agent.root.children) == 2000
    assert s.move_str(move) == "c1"


@pytest.mark.parametrize("formula", ["no_sqrt", "no_ln"])
def test_python_has_simple_variants(formula):
    s = MNKState.from_rows(EXAMPLE)
    agent = MCTSAgent(iterations=500, seed=0, formula=formula)
    agent.select_move(s.clone())
    assert sum(ch.N for ch in agent.root.children) == 500


@pytest.mark.parametrize("formula", ["tuned", "puct", "rave"])
def test_python_rejects_numba_only_variants(formula):
    with pytest.raises(ValueError):
        MCTSAgent(iterations=10, formula=formula)


def test_default_formula_unchanged():
    s = MNKState(9, 9, 5)
    a = FastMCTSAgent(iterations=500, seed=1)
    b = FastMCTSAgent(iterations=500, seed=1, formula="ucb1")
    assert a.select_move(s.clone()) == b.select_move(s.clone())
    assert [(c.move, c.N, c.W) for c in a.root.children] == \
        [(c.move, c.N, c.W) for c in b.root.children]


def test_bandit_ln_matters():
    mu = np.array([0.9, 0.6])
    checks = np.array([2000])
    ucb1 = np.mean([b1_bandit.simulate(0, mu, 2000, checks, s)[0] for s in range(20)])
    no_ln = np.mean([b1_bandit.simulate(2, mu, 2000, checks, s)[0] for s in range(20)])
    assert ucb1 < b1_bandit.bound(mu, 2000)        # dưới cận của Auer và cs.
    assert no_ln > 5 * ucb1                        # bỏ ln: khám phá mãi, regret tuyến tính
