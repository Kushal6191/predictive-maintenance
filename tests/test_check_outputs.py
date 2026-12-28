import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "check_outputs", Path(__file__).resolve().parents[1] / "tools" / "check_outputs.py")
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
same = _mod.same_within_tolerance


def test_last_digit_rounding_is_accepted():
    assert same("logreg,11.4844,0.669\n", "logreg,11.4843,0.669\n")


def test_real_changes_are_rejected():
    assert not same("logreg,11.4844,0.669\n", "logreg,11.4844,0.676\n")
    assert not same("logreg,11.4844\n", "boosting,11.4844\n")
    assert not same("a,1.0\n", "a,1.0\na,1.0\n")
