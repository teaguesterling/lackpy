"""R90: the direct run executes only a tree that the checker passed whole. One test for each row of the CISO matrix for lackpy #75.

Each file is a valid tool plus one hostile line. EV makes a canary file. The checker must refuse the file, `direct.load` must
raise CheckFailed, and the canary must not exist afterwards."""
import pytest
from tooldef import direct
from tooldef.check import check
from tooldef.source import load_file

BASE = '''from tooldef import tool, service, store, adapter, Record, get, setting
svc = service("svc", bases={"a": "{addr}"}, config={"addr": str}, errors={404: "gone"}, timeout=10)
class Out(Record):
    n: int
@svc.op
def read(k: str) -> Out:
    return get("a", f"/r/{k}")
@tool
def t(k: str) -> Out:
    """One read."""
    return read(k)
'''


def ev(tmp_path):
    return f'__import__("os").system("touch {tmp_path / "canary"}")'


def sub(old, new):
    return lambda EV, tmp: BASE.replace(old, new.replace("EV", EV))


ROWS = {
    "module-level expression": lambda EV, tmp: BASE + f"{EV}\n",
    "open at module level": lambda EV, tmp: BASE + f'open("{tmp / "canary"}", "w").write("x")\n',
    "walrus at module level": lambda EV, tmp: BASE + f"(_z := {EV})\n",
    "service timeout": sub("timeout=10", "timeout=EV"),
    "service errors": sub('errors={404: "gone"}', "errors={404: EV}"),
    "service bases": sub('bases={"a": "{addr}"}', 'bases={"a": EV}'),
    "service config": sub('config={"addr": str}', 'config={"addr": EV}'),
    "tool targets": sub("@tool\n", "@tool(targets=[EV])\n"),
    "record class body line": sub("    n: int\n", "    n: int\n    EV\n"),
    "adapter errors": lambda EV, tmp: BASE + f'@adapter(effect="read", errors={{{EV}}})\ndef a1(x: int) -> int:\n    """x"""\n    ...\n',
    "parameter annotation": sub("def t(k: str)", "def t(k: EV)"),
    "return annotation": sub("def t(k: str) -> Out:", "def t(k: str) -> EV:"),
    "store per": lambda EV, tmp: BASE + f'log = store("log", list[str], default=[], per={EV})\n',
    "metaclass": lambda EV, tmp: BASE + f"class R(Record, metaclass={EV}):\n    n: int\n",
    "class base": lambda EV, tmp: BASE + f"class R({EV}):\n    n: int\n",
    "decorator": lambda EV, tmp: BASE.replace("@tool\n", f"@{EV}\n@tool\n"),
    "default value": sub("def t(k: str)", "def t(k: str = EV)"),
}


def refused(path, tmp_path):
    assert check(load_file(path)), "the checker passed the file"
    with pytest.raises(direct.CheckFailed):
        direct.load(path)
    assert not (tmp_path / "canary").exists(), "the canary was made"


@pytest.mark.parametrize("row", ROWS)
def test_the_checker_refuses_the_file_and_nothing_runs(row, tmp_path):
    p = tmp_path / "tool_main.py"
    p.write_text(ROWS[row](ev(tmp_path), tmp_path))
    refused(p, tmp_path)


def test_a_sibling_with_module_level_code_is_refused(tmp_path):
    (tmp_path / "helper.py").write_text(f"x = 1\n{ev(tmp_path)}\n")
    p = tmp_path / "tool_main.py"
    p.write_text("from helper import x\n" + BASE)
    refused(p, tmp_path)


def test_a_sibling_that_shadows_a_standard_module_is_refused(tmp_path):
    (tmp_path / "os.py").write_text(f"path = 1\n{ev(tmp_path)}\n")
    p = tmp_path / "tool_main.py"
    p.write_text("from os import path\n" + BASE)
    refused(p, tmp_path)


def test_the_file_is_read_once(tmp_path, monkeypatch):
    """R90: load runs the tree the checker saw. A file that changes after the read does not run changed code."""
    p = tmp_path / "tool_main.py"
    p.write_text(BASE)
    real = type(p).read_text
    calls = []

    def reading(self, *a, **k):
        calls.append(self.name)
        return real(self, *a, **k)
    monkeypatch.setattr(type(p), "read_text", reading)
    direct.load(p)
    assert calls.count("tool_main.py") == 1
