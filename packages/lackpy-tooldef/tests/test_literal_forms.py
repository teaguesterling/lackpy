"""A `Literal[...]` holds constants. Anything else is a checker problem, never a raw AttributeError from the loader."""
import pytest
from tooldef.check import check
from tooldef.source import load_source

HEAD = "from tooldef import tool, Literal, Record\n"

ROWS = {
    "a call": 'Literal[f(1)]',
    "a name": "Literal[x]",
    "an attribute": "Literal[a.b]",
    "a list": "Literal[[1, 2]]",
    "a call among constants": 'Literal["a", f(1)]',
}


@pytest.mark.parametrize("row", ROWS)
def test_a_literal_that_holds_a_non_constant_is_a_problem_not_a_crash(row):
    src = HEAD + f'@tool\ndef t(k: {ROWS[row]}) -> int:\n    """One."""\n    return 1\n'
    assert check(load_source(src)), row


def test_a_literal_of_constants_is_still_accepted():
    src = HEAD + '@tool\ndef t(k: Literal["a", "b"] = "a") -> int:\n    """One."""\n    return 1\n'
    assert check(load_source(src)) == []


def test_a_negative_number_in_a_literal_is_a_constant():
    src = HEAD + '@tool\ndef t(k: Literal[-1, 2] = 2) -> int:\n    """One."""\n    return 1\n'
    assert check(load_source(src)) == []


@pytest.mark.parametrize("ann", ['"x"', '"list[int]"', "'__import__(\"os\")'"])
def test_a_string_in_a_local_annotation_in_a_tool_body_is_a_problem(ann):
    """R104 b: a string is a type only as a constant inside Literal[...]; the body is held to the same rule as the top level."""
    src = HEAD + f'@tool\ndef t() -> int:\n    """One."""\n    r: {ann} = 1\n    return r\n'
    assert check(load_source(src)), ann


def test_a_local_annotation_with_a_real_type_is_still_accepted():
    src = HEAD + '@tool\ndef t() -> int:\n    """One."""\n    r: int = 1\n    xs: list[int] = [r]\n    return xs[0]\n'
    assert check(load_source(src)) == []


@pytest.mark.parametrize("where", ["param", "return", "local"])
def test_a_bare_dunder_name_as_a_type_is_refused(where):
    """R104 d: `__import__` and the other dunder names are never a type."""
    param = "k: __import__" if where == "param" else "k: int"
    ret = "__class__" if where == "return" else "int"
    body = "    r: __builtins__ = 1\n" if where == "local" else "    r = 1\n"
    src = HEAD + f'@tool\ndef t({param}) -> {ret}:\n    """One."""\n{body}    return 1\n'
    assert check(load_source(src)), where
