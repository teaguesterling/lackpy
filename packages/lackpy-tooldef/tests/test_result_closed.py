"""R96 (spec 8.3.9 to 8.3.13): `Result[T]` is a closed local type with two states. Only attempt makes one. It is not a parameter, a
return, a record field, a list item or a store type, and a tool does not construct one. `value` is read only where ok is known;
`kind`, `message` and `status` only where failed is known. The checker narrows by `r.ok` / `r.failed` in an if, a conditional
expression and the left side of `and`."""
import pytest
from tooldef.check import check
from tooldef.source import load_source

HEAD = '''from tooldef import tool, fn, Record, Result, attempt, fail, store, coalesce
@fn
def g(x: int) -> int:
    return x
'''


def rules(body):
    return sorted({d.rule for d in check(load_source(HEAD + body))})


def tool(body):
    return "@tool\ndef t() -> str:\n    r = attempt(g, 1)\n" + body


# ---- where a Result may not appear ------------------------------------------------------------------------------
@pytest.mark.parametrize("what,src", [
    ("a parameter", "@fn\ndef f(r: Result[int]) -> int:\n    return 1\n"),
    ("a return type", "@fn\ndef f(x: int) -> Result[int]:\n    return attempt(g, x)\n"),
    ("a record field", "class R(Record):\n    r: Result[int]\n"),
    ("a list item", "@fn\ndef f(x: list[Result[int]]) -> int:\n    return 1\n"),
    ("a list item of a return", "@fn\ndef f(x: int) -> list[Result[int]]:\n    return [attempt(g, x)]\n"),
    ("an optional parameter", "@fn\ndef f(r: Result[int] | None = None) -> int:\n    return 1\n"),
    ("a store value", "s = store('k', Result[int])\n"),
    ("a store list item", "s = store('k', list[Result[int]], default=[])\n"),
    ("a local annotation", "@tool\ndef t() -> int:\n    r: Result[int] = attempt(g, 1)\n    return 1\n"),
])
def test_a_result_is_a_local_value_only(what, src):
    assert "result-type" in rules(src), what


def test_a_tool_does_not_construct_a_result():
    assert "result-type" in rules("@tool\ndef t() -> int:\n    r = Result(1)\n    return 1\n")


def test_attempt_into_a_local_is_still_fine():
    assert rules(tool("    if r.failed:\n        return r.kind\n    return 'x'\n")) == []


# ---- the two states -----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("field", ["kind", "message"])
def test_a_failed_field_is_not_readable_outside_the_failed_state(field):
    assert "optional-access" in rules(tool(f"    return r.{field}\n"))
    assert "optional-access" in rules(tool(f"    if r.ok:\n        return r.{field}\n    return 'x'\n"))


def test_status_is_not_readable_outside_the_failed_state():
    src = "@tool\ndef t() -> int | None:\n    r = attempt(g, 1)\n%s"
    assert "optional-access" in rules(src % "    return r.status\n")
    assert "optional-access" not in rules(src % "    if r.failed:\n        return r.status\n    return None\n")


@pytest.mark.parametrize("name,body", [
    ("if", "    if r.failed:\n        return r.kind\n    return 'x'\n"),
    ("else of ok", "    if r.ok:\n        return 'x'\n    else:\n        return r.kind\n"),
    ("early exit", "    if r.ok:\n        return 'x'\n    return r.message\n"),
    ("conditional expression", "    return r.kind if r.failed else 'x'\n"),
    ("the left of and", "    return 'a' if r.failed and r.kind == 'a' else 'x'\n"),
])
def test_a_failed_field_is_readable_where_failed_is_known(name, body):
    assert rules(tool(body)) == [], name


@pytest.mark.parametrize("name,body", [
    ("conditional expression, wrong arm", "    return r.kind if r.ok else 'x'\n"),
    ("the left of and, wrong state", "    return 'a' if r.ok and r.kind == 'a' else 'x'\n"),
    ("the right of and", "    return 'a' if r.kind == 'a' and r.failed else 'x'\n"),
])
def test_a_failed_field_is_refused_in_the_wrong_state(name, body):
    assert "optional-access" in rules(tool(body)), name


@pytest.mark.parametrize("name,body", [
    ("if", "    if r.ok:\n        return 'x'\n    return 'y'\n"),
    ("conditional expression", "    return 'a' if r.ok else 'b'\n"),
])
def test_ok_and_failed_are_readable_anywhere(name, body):
    assert rules(tool(body)) == [], name
