"""R106 item 2 (rule 2.13): `Annotated[()]` has no type and no metadata. It is a checker problem, like the other annotation forms
that are wrong, and never a raw IndexError from the loader."""
import pytest
from tooldef.check import check
from tooldef.source import load_source

HEAD = "from tooldef import tool, Record\nfrom typing import Annotated\n"


@pytest.mark.parametrize("where, src", [
    ("parameter", HEAD + "@tool\ndef t(a: Annotated[()] = 1) -> int:\n    return 1\n"),
    ("return", HEAD + "@tool\ndef t() -> Annotated[()]:\n    return 1\n"),
    ("record field", HEAD + "class R(Record):\n    n: Annotated[()]\n@tool\ndef t() -> R:\n    return R(n=1)\n"),
])
def test_an_empty_annotated_is_a_checker_problem(where, src):
    diags = check(load_source(src))
    assert diags, f"no problem was reported for an empty Annotated as a {where}"
