from experiments import e3_c_sweep


def test_e3_latex_from_fake_results():
    games = [{"a_result": "win"}] * 3 + [{"a_result": "loss"}]
    rs = [{"agent_a": {"c": c, "iterations": it}, "games": games}
          for c in (0.5, 1.4) for it in (100, 200)]
    tex = e3_c_sweep.latex(rs)
    assert "tab:e3" in tex and tex.count("0.75") == 4