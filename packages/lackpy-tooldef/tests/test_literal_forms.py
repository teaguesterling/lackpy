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
