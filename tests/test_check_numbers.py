"""Số trong report phải khớp results/*.json (scripts/check_numbers.py)."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("check_numbers", ROOT / "scripts" / "check_numbers.py")
cn = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cn)


def test_report_numbers_match_json():
    bad, total = cn.check()
    assert total >= 60
    assert bad == [], "\n".join(f"{s}.tex [{w}]: {e}" for s, e, w in bad)


def test_checker_catches_a_changed_number(monkeypatch):
    real = cn.load

    def fake(name):
        d = real(name)
        if name == "e1_nodes":
            d["3x3"]["ab_ord_tt"]["nodes"] += 1      # 1910 -> 1911
        return d

    monkeypatch.setattr(cn, "load", fake)
    bad, _ = cn.check()
    assert {w for _, _, w in bad} >= {"E1 tốt nhất", "tóm tắt E1", "thảo luận RQ1"}
