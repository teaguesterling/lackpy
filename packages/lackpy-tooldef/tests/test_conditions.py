"""R73: a condition is a bool. The test of if, of a conditional expression and of a comprehension filter, and each operand
of and, or and not, must have type bool. Truth of an empty list, dict or record differs between Python and JavaScript."""
import pytest
from conftest import FIT, TOOLS
from tooldef.check import check
from tooldef.source import load_file, load_source

HEAD = "from tooldef import tool, Record, coalesce\nclass R(Record):\n    n: int\n"


def rules(body, params="xs: list[int], s: str, o: int | None, r: R, d: dict[str, int]"):
    src = f"{HEAD}@tool\ndef t({params}) -> int:\n{body}\n    return 1\n"
    return {d.rule for d in check(load_source(src))}


@pytest.mark.parametrize("cond", ["xs", "s", "o", "r", "d"])
def test_a_non_bool_is_refused_in_every_condition_place(cond):
    assert "refused" in rules(f"    if {cond}:\n        a = 1")
    assert "refused" in rules(f"    a = 1 if {cond} else 2")
    assert "refused" in rules(f"    a = [x for x in xs if {cond}]")
    assert "refused" in rules(f"    if {cond} and True:\n        a = 1")
    assert "refused" in rules(f"    if True or {cond}:\n        a = 1")
    assert "refused" in rules(f"    if not {cond}:\n        a = 1")


def test_a_value_of_unknown_type_is_refused_too():
    assert "refused" in rules("    x = d['a']\n    if x:\n        a = 1")
    assert "refused" in rules("    x = d['a']\n    a = [y for y in xs if x]")


def test_the_explicit_tests_are_accepted():
    assert rules("    if len(xs) > 0 and s != '' and o is not None:\n        a = 1") == set()
    assert rules("    a = [x for x in xs if x > 1 and not (x == 3)]") == set()
    assert rules("    a = 1 if len(s) > 0 else 2") == set()


def test_the_fitted_tools_pass_the_check_unchanged():
    for f in TOOLS:
        assert check(load_file(FIT / f"{f}.py")) == [], f
