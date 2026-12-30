"""The direct run holds the rules the generated run holds, and it refuses what the check refuses."""
import contextlib, types

import pytest
import tooldef
from tooldef import direct, rt
from fakesvc import FakeSvc

HEAD = '''from tooldef import service, tool, fn, scope, op, get, post, fail, flag, note, Record
svc = service("svc", bases={"a": "{addr}"}, config={"addr": str}, errors={404: "gone"})
class Out(Record):
    n: int
@svc.op
def read(k: str) -> Out:
    return get("a", f"/r/{k}")
@svc.op(effect="control")
def write(k: str) -> Out:
    return post("a", f"/w/{k}", json={})
'''.replace("scope, op, get", "scope, get")


def tool_file(tmp_path, body, name="t"):
    p = tmp_path / f"{name}.py"
    p.write_text(HEAD + body)
    return p


def test_every_built_in_is_the_function_the_generated_module_uses():
    for n in "coalesce unique sort_by ints pad iso_date entries part attempt Record Entry Tick Res".split():
        assert getattr(tooldef, n) is getattr(rt, n), n


def test_a_file_with_a_diagnostic_is_refused_and_not_run(tmp_path):
    marker = tmp_path / "ran"
    p = tmp_path / "bad.py"
    p.write_text(f"import os\nos.makedirs({str(marker)!r})\n")
    with pytest.raises(direct.CheckFailed) as e:
        direct.load(p)
    assert e.value.diagnostics and not marker.exists()


def test_the_effect_rule_holds(tmp_path):
    p = tool_file(tmp_path, '''
@tool(effect="read")
def t(k: str) -> Out:
    """Reads, but calls a control op."""
    return write(k)
''')
    with pytest.raises(direct.CheckFailed) as e:
        direct.load(p)
    assert any("effect" in str(d).lower() for d in e.value.diagnostics)


def scope_tool(tmp_path, before_fails=False):
    return direct.load(tool_file(tmp_path, '''
@scope
def held(k: str):
    """Reads one value, holds, then reads another (404 on the second makes the after part fail)."""
    read(k)
    yield
    read("after")
@tool
def t(k: str, boom: bool = False) -> Out:
    """Holds a scope."""
    with held(k):
        if boom:
            fail("boom", "inside")
        return Out(n=1)
'''))


def svc_for(after):
    return FakeSvc({("GET", "/r/x"): (200, {"n": 1}), ("GET", "/r/after"): after})


def test_the_part_after_hold_runs_on_a_return_and_its_failure_is_a_flag(tmp_path):
    m = scope_tool(tmp_path)
    svc = svc_for((404, {}))
    r = direct.run(m.t, svc, k="x")
    assert r["json"] == {"n": 1}
    assert [f["kind"] for f in r["flags"]] == ["gone"]                      # R9, 9.2.4: the result is kept
    assert [l["path"] for l in svc.log] == ["/r/x", "/r/after"]             # 9.2.5: the after part ran


def test_the_part_after_hold_runs_on_a_fail_and_the_first_failure_stays(tmp_path):
    m = scope_tool(tmp_path)
    svc = svc_for((404, {}))
    with pytest.raises(direct.ToolFail) as e:
        direct.run(m.t, svc, k="x", boom=True)
    assert e.value.kind == "boom"                                           # not "gone"
    assert [l["path"] for l in svc.log] == ["/r/x", "/r/after"]


def test_an_op_path_is_quoted_and_an_unknown_status_is_kind_http(tmp_path):
    m = direct.load(tool_file(tmp_path, '''
@tool
def t(k: str) -> Out:
    """One read."""
    return read(k)
'''))
    svc = FakeSvc({("GET", "/r/a%2Fb%20c"): (200, {"n": 2}), ("GET", "/r/zz"): (500, {})})
    assert direct.run(m.t, svc, k="a/b c")["json"] == {"n": 2}
    with pytest.raises(direct.ToolFail) as e:
        direct.run(m.t, svc, k="zz")
    assert (e.value.kind, e.value.status) == ("http", 500)


def test_reserved_kinds_come_from_the_runtime(tmp_path):
    m = direct.load(tool_file(tmp_path, '''
@tool
def t(k: str) -> Out:
    """One read."""
    return read(k)
'''))
    with pytest.raises(direct.ToolFail) as e:
        direct.run(m.t, FakeSvc({("GET", "/r/x"): (200, {"n": "text"})}), k="x")
    assert e.value.kind == "protocol"
    with pytest.raises(direct.ToolFail) as e:
        direct.run(m.t, FakeSvc({("GET", "/r/x"): TimeoutError("slow")}), k="x")
    assert e.value.kind == "timeout"


def test_missing_and_unknown_arguments_are_type_errors_as_in_the_generated_run(tmp_path):
    m = direct.load(tool_file(tmp_path, '''
@tool
def t(k: str) -> Out:
    """One read."""
    return read(k)
'''))
    with pytest.raises(TypeError, match="missing argument 'k'"):
        direct.run(m.t, FakeSvc({}))
    with pytest.raises(TypeError, match="unknown arguments"):
        direct.run(m.t, FakeSvc({}), k="x", extra=1)


def test_a_definition_called_outside_a_run_says_so(tmp_path):
    m = direct.load(tool_file(tmp_path, '''
@tool
def t(k: str) -> Out:
    """One read."""
    return read(k)
'''))
    with pytest.raises(RuntimeError, match="outside direct.run"):
        m.read("x")


def test_attempt_takes_the_function_and_its_arguments_and_catches_the_failure(tmp_path):
    m = direct.load(_with_attempt(tmp_path))
    svc = FakeSvc({("GET", "/r/a"): (404, {}), ("GET", "/r/b"): (200, {"n": 5})})
    assert direct.run(m.t, svc, k="a", other="b")["json"] == {"n": 105}
    assert [l["path"] for l in svc.log] == ["/r/a", "/r/b"]


def _with_attempt(tmp_path):
    p = tmp_path / "t.py"
    p.write_text(HEAD.replace("scope, get", "scope, attempt, get") + '''
@tool
def t(k: str, other: str) -> Out:
    """Tries two reads; the first may fail."""
    r = attempt(read, k)
    s = attempt(read, k=other)
    if s.failed:
        fail(s.kind, s.message)
    if r.failed:
        return Out(n=s.value.n + 100)
    return Out(n=r.value.n)
''')
    return p
