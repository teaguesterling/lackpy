"""R102 D1: the checker refuses + - * / // % and sum on an operand whose declared type is not int or float at that point.

Why: the TypeScript target picks the int form or the float form from the declared types, never from the value. An operand of
unknown type (`int | None`, even after a narrowing test, a Json value) would make it pick from the value, and float 2**52 + 2**52
would then fail in JavaScript only. Concatenation of two strings or two lists is not arithmetic and stays."""
import pytest
from tooldef.check import check
from tooldef.source import load_source

HEAD = "from tooldef import tool, fn, Record, Json, coalesce, sum\n"


def rules(body, params="a: int | None = None", ret="int"):
    src = HEAD + f'@tool\ndef t({params}) -> {ret}:\n    """One."""\n' + "".join("    " + ln + "\n" for ln in body.splitlines())
    return sorted({d.rule for d in check(load_source(src))})


REFUSED = {
    "an optional int before a test": ("return a + 1", "int"),
    "an optional float before a test": ("return a * 2.0", "float"),
    "an optional int after a narrowing test": ("if a is None:\n    return 0\nreturn a + a", "int"),
    "an optional int inside a test": ("return a + 1 if a is not None else 0", "int"),
    "a subtraction": ("return 1 - a", "int"),
    "a division": ("return a / 2", "float"),
    "a floor division": ("return a // 2", "int"),
    "a remainder": ("return a % 2", "int"),
    "a sum of an optional list": ("return sum(b)", "int"),
}
PARAMS = {"a": "a: int | None = None", "b": "b: list[int] | None = None"}


@pytest.mark.parametrize("row", REFUSED)
def test_an_operand_of_unknown_numeric_type_is_refused(row):
    body, ret = REFUSED[row]
    params = PARAMS["b"] if "sum(b)" in body else PARAMS["a"]
    assert "arith-type" in rules(body, params, ret), row


def test_a_json_operand_is_refused():
    assert "arith-type" in rules("return a + 1", "a: Json", "int")


@pytest.mark.parametrize("body,params,ret", [
    ("return a + 1", "a: int", "int"),
    ("return a * 2.5", "a: float", "float"),
    ("return a + b", "a: int, b: float", "float"),
    ("return a / 2", "a: int", "float"),
    ("return sum(b)", "b: list[int]", "int"),
    ("return sum(b)", "b: list[float]", "float"),
    ('return a + "x"', "a: str", "str"),
    ("return a + b", "a: list[str], b: list[str]", "list[str]"),
    ("return coalesce(a, 0) + 1", "a: int | None = None", "int"),
])
def test_known_int_and_float_operands_and_concatenation_are_accepted(body, params, ret):
    assert "arith-type" not in rules(body, params, ret)
