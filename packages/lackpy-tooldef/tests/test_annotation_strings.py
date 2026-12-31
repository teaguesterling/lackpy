"""A string in an annotation is code to `Record.fields()` (it was run by eval). The checker refuses a string everywhere in a type
form except inside Literal[...], and the run time reads an annotation without eval. Canary style, as test_direct_canary."""
import pytest
from tooldef import direct
from tooldef.check import check
from tooldef.rt import Record
from tooldef.source import load_file
from test_direct_canary import BASE, ev, refused


def sub(old, new):
    return lambda EV, tmp: BASE.replace(old, new.replace("QEV", repr(EV)))


ROWS = {
    "record field string, no default": sub("    n: int\n", '    n: QEV\n'),
    "record field string, with default": sub("    n: int\n", '    n: QEV = 0\n'),
    "string inside list": sub("    n: int\n", '    n: list[QEV]\n'),
    "string inside dict value": sub("    n: int\n", '    n: dict[str, QEV]\n'),
    "string inside T | None": sub("    n: int\n", '    n: QEV | None\n'),
    "string inside Annotated": sub("    n: int\n", '    n: Annotated[QEV, P(description="x")]\n'),
    "string as parameter annotation": sub("def t(k: str)", 'def t(k: QEV)'),
    "string as return annotation": sub("def t(k: str) -> Out:", 'def t(k: str) -> QEV:'),
}


@pytest.mark.parametrize("row", ROWS)
def test_a_string_in_an_annotation_is_refused_and_nothing_runs(row, tmp_path):
    p = tmp_path / "tool_main.py"
    p.write_text(ROWS[row](ev(tmp_path), tmp_path))
    refused(p, tmp_path)


def test_literal_of_strings_is_still_accepted(tmp_path):
    p = tmp_path / "tool_main.py"
    src = BASE.replace("import tool,", "import Literal, tool,").replace("    n: int\n", '    n: Literal["x", "y"]\n    m: list[Literal["a"]] = []\n')
    p.write_text(src)
    assert check(load_file(p)) == []
    direct.load(p)


def test_record_fields_does_not_run_an_annotation_string(tmp_path):
    canary = tmp_path / "canary"

    class Hostile(Record):
        pass
    Hostile.__annotations__ = {"n": f'__import__("os").system("touch {canary}")'}
    with pytest.raises(Exception):
        Hostile.fields()
    assert not canary.exists(), "the canary was made"
