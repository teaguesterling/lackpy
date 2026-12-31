"""R90: the closed list of top-level forms, and the second barrier of the direct run."""
import pytest
from tooldef import direct
from tooldef.check import check
from tooldef.source import load_source

OK = '''from tooldef import tool, service, Record, Settings, S, store, get
from typing import Annotated
svc = service("svc", bases={"a": "{addr}"}, config={"addr": str}, errors={404: "gone"}, timeout=10)
class Out(Record):
    n: int = 0
    tags: list[str] = []
class Cfg(Settings):
    w: Annotated[int, S("t.w", env="T_W")] = 3
@svc.op(effect="read")
def read(k: str) -> Out:
    return get("a", f"/r/{k}")
@tool(effect="read")
def t(k: str, cfg: Cfg) -> Out:
    """One read."""
    return read(k)
'''


def toplevel(src):
    return [d for d in check(load_source(src)) if d.rule == "toplevel"]


def test_a_file_of_declarations_has_no_toplevel_diagnostic():
    assert toplevel(OK) == []


@pytest.mark.parametrize("line", [
    "if True:\n    pass\n",
    "with open('x') as f:\n    pass\n",
    "try:\n    pass\nexcept Exception:\n    pass\n",
    "for i in range(3):\n    pass\n",
    "x = 1\n",
    "x = [i for i in range(3)]\n",
    "x: int = 1\n",
    "a = b = service('s')\n",
    "x = service(**{})\n",
    "x = secret(f'{1}')\n",
    "x = secret(lambda: 1)\n",
    "x = secret(svc.timeout)\n",
    "from tooldef import *\n",
    "from tooldef import tool as secret\n",
    "from . import x\n",
    "def f(x: int) -> int:\n    return x\n",
    "async def f(x: int) -> int:\n    return x\n",
    "@tool\ndef service(x: int) -> int:\n    return x\n",
    "@tool\ndef __x__(x: int) -> int:\n    return x\n",
    "@svc.op\n@evil\ndef f(x: int) -> int:\n    return x\n",
    "@svc.op(timeout=svc.timeout)\ndef f(x: int) -> int:\n    return x\n",
    "@svc.__class__\ndef f(x: int) -> int:\n    return x\n",
    "@tool\ndef f(x: int = open('y')) -> int:\n    return x\n",
    "class R(Out):\n    n: int\n",
    "@svc.op\nclass R(Record):\n    n: int\n",
    "class R(Record):\n    n: int\n    def m(self):\n        pass\n",
    "class R(Record):\n    n = 1\n",
    "class R(Record):\n    n: int = open('y')\n",
    "class R(Record):\n    n: int = [x for x in []]\n",
    "class R(Record):\n    n: svc.timeout\n",
    "class R(Record):\n    n: list[open('y')]\n",
    "class R(Record):\n    n: __import__('os')\n",
])
def test_every_other_top_level_form_is_refused(line):
    assert toplevel(OK + line), line


def test_the_second_barrier_leaves_no_import_open_eval_exec_or_compile():
    b = direct._builtins({})
    for n in direct.REMOVED_BUILTINS:
        assert n not in b, n
    assert {"open", "eval", "exec", "compile", "getattr"} <= set(direct.REMOVED_BUILTINS)
    assert "__build_class__" in b                       # a record is a class: the barrier keeps it
    with pytest.raises(ImportError):
        b["__import__"]("os")
    with pytest.raises(ImportError):
        b["__import__"]("subprocess")
    assert b["__import__"]("tooldef", fromlist=("tool",)).tool is not None


def test_every_fixture_tool_file_has_only_declarations_at_the_top_level():
    """R90 on the second-service files too: no fixture file needed a change to meet the closed list."""
    import pathlib
    from tooldef.source import load_file
    files = sorted((pathlib.Path(__file__).parent / "tools").glob("*.py"))
    assert len(files) >= 20
    for f in files:
        assert [d for d in check(load_file(f)) if d.rule == "toplevel"] == [], f.name
