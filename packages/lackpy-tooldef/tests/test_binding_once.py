"""R99: a definition, an import and an assignment each bind a top-level name. The checker refuses a second binding of one name,
in either order and across a sibling file; `from typing import` and `from tooldef import` take only the names that tool files
use. The reason: a name that the checker read as one thing must not be another thing when the direct run executes the tree.

Each row is a valid tool plus one extra binding. `refused` (test_direct_canary) needs the checker to report and `direct.load`
to raise CheckFailed."""
import pytest
from test_direct_canary import BASE, refused
from tooldef.check import check
from tooldef.source import load_file

REC = "class {n}(Record):\n    m: int\n"

ROWS = {
    "an import, then a definition": lambda: BASE + REC.format(n="get"),
    "a definition, then an import": lambda: REC.format(n="note") + BASE + "from tooldef import note\n",
    "a secret, then a definition": lambda: BASE + 'tok = secret("k")\n' + REC.format(n="tok"),
    "a definition, then a secret": lambda: BASE + REC.format(n="tok") + 'tok = secret("k")\n',
    "a bearer, then a definition": lambda: BASE + 'tok = bearer(secret("k"))\n' + REC.format(n="tok"),
    "a definition, then a bearer": lambda: BASE + REC.format(n="tok") + 'tok = bearer(secret("k"))\n',
    "a secret, then a bearer": lambda: BASE + 'tok = secret("k")\ntok = bearer(secret("k"))\n',
    "a secret over an imported name": lambda: BASE + 'get = secret("k")\n',
    "a store over an imported name": lambda: BASE + 'get = store("g", list[str], default=[])\n',
}


@pytest.mark.parametrize("row", ROWS)
def test_a_second_binding_of_a_name_is_refused(row, tmp_path):
    p = tmp_path / "tool_main.py"
    p.write_text(ROWS[row]())
    refused(p, tmp_path)


SIB = {
    "sibling import, main definition": ("from tooldef import Record, note\n", REC.format(n="note")),
    "sibling definition, main import": (REC.format(n="note"), "from tooldef import note\n"),
    "sibling secret, main definition": ('from tooldef import secret\ntok = secret("k")\n', REC.format(n="tok")),
    "sibling definition, main secret": (REC.format(n="tok"), 'tok = secret("k")\n'),
    "sibling bearer, main secret": ('from tooldef import secret, bearer\ntok = bearer(secret("k"))\n', 'tok = secret("k")\n'),
}


@pytest.mark.parametrize("row", SIB)
def test_a_binding_across_a_sibling_is_refused(row, tmp_path):
    sib, main = SIB[row]
    (tmp_path / "helper.py").write_text("from tooldef import Record\n" + sib)
    p = tmp_path / "tool_main.py"
    # the main file takes the sibling by `from helper import <name>`; the name is the one the sibling binds
    name = "note" if "note" in sib + main else "tok"
    p.write_text(f"from helper import {name}\n" + BASE + main)
    refused(p, tmp_path)


NAMES = {
    "typing, a name that is not used": "from typing import List\n",
    "typing, Any": "from typing import Any\n",
    "typing, a dunder": "from typing import __builtins__\n",
    "tooldef, a submodule": "from tooldef import direct\n",
    "tooldef, the checker": "from tooldef import check\n",
    "tooldef, the runtime": "from tooldef import rt\n",
    "tooldef, a name that does not exist": "from tooldef import nope\n",
}


@pytest.mark.parametrize("row", NAMES)
def test_an_import_of_a_name_outside_the_closed_list_is_refused(row, tmp_path):
    p = tmp_path / "tool_main.py"
    p.write_text(NAMES[row] + BASE)
    refused(p, tmp_path)


def test_the_same_import_in_two_files_is_still_accepted(tmp_path):
    (tmp_path / "helper.py").write_text("from tooldef import Record\nfrom typing import Annotated\nclass Pair(Record):\n    m: int\n")
    p = tmp_path / "tool_main.py"
    p.write_text("from typing import Annotated\nfrom helper import Pair\n" + BASE)
    assert check(load_file(p)) == []


def test_the_names_that_fitted_tool_files_use_are_accepted(tmp_path):
    p = tmp_path / "tool_main.py"
    p.write_text("from typing import Annotated\nfrom tooldef import Literal, Settings, S, Stream, Result, Json, Path, sum, coalesce\n" + BASE)
    assert check(load_file(p)) == []
