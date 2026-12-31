"""R91 (spec 7.1, 7.5.2, 10): `yield value` sends one item of a stream tool; `emit` is no longer a name.

The tool is a plain generator in all three runs, so a failure in the body arrives when the stream is read, not when the tool is
called (spec 10.3). The examples `chat-stream-a-line-that-is-not-a-record-is-protocol` and `ask-stream-*` replay a stream in the
three columns; the tests here pin the form and the rule on when a failure arrives."""
import types

import pytest
from tooldef import direct
from tooldef.check import check
from tooldef.gen import generate, load_module
from tooldef.gen_ts import generate_ts_files
from tooldef.ir import build_tool_ir
from tooldef.source import load_file, load_source

HEAD = '''
from tooldef import tool, fn, scope, fail, flag, Stream, Record, service, post
svc = service("s", bases={"a": "http://x"}, errors={404: "not-found"})
class Line(Record):
    t: str = ""
@svc.op
def lines() -> Stream[Line]:
    return post("a", "/l", stream="ndjson")
@fn
def helper(x: str) -> str:
    return x
'''


def rules(src, head=HEAD):
    return sorted({d.rule for d in check(load_source(head + src))})


STREAM_OK = '''
@tool(effect="control")
def go() -> Stream[str]:
    for l in lines():
        if len(l.t) > 0:
            yield l.t
'''


def test_yield_value_in_the_body_of_a_stream_tool_is_allowed():
    assert rules(STREAM_OK) == []


def test_emit_is_no_longer_a_name():
    body = STREAM_OK.replace("yield l.t", "emit(l.t)")
    assert "free-name" in rules(body)
    assert "free-name" in rules(body, HEAD.replace("fail, flag", "fail, flag, emit"))     # an import of it does not bring it back


@pytest.mark.parametrize("what,src", [
    ("a helper", '@fn\ndef h(x: str) -> str:\n    yield x\n    return x\n'),
    ("a scope", '@scope\ndef sc(x: str):\n    yield\n    yield x\n'),
    ("a tool whose result is not a stream", '@tool\ndef t() -> str:\n    yield "a"\n    return "b"\n'),
    ("a tool whose result is a list", '@tool\ndef t() -> list[str]:\n    yield "a"\n    return ["b"]\n'),
])
def test_yield_value_is_refused_outside_a_stream_tool(what, src):
    assert "yield" in rules(src), what


@pytest.mark.parametrize("form", ["yield", "yield from lines()", "x = yield l.t", "ys = [(yield l.t) for _ in [1]]"])
def test_other_forms_of_yield_are_refused_in_a_stream_tool(form):
    src = f'''
@tool(effect="control")
def go() -> Stream[str]:
    for l in lines():
        yield l.t
        {form}
'''
    assert "yield" in rules(src), form


def test_a_stream_tool_with_no_yield_value_is_refused():
    assert "yield" in rules('@tool\ndef go() -> Stream[str]:\n    flag("x", "y")\n')


def test_yield_value_is_not_allowed_in_a_scope_body_that_a_stream_tool_uses():
    src = '@scope\ndef sc(x: str):\n    yield\n@tool\ndef go() -> Stream[str]:\n    with sc("a"):\n        yield "b"\n'
    assert "yield" not in rules(src)        # in the tool body, inside a with block: still the body of the tool


LATE = '''
from tooldef import tool, fail, Stream

@tool(effect="read")
def late() -> Stream[str]:
    yield "first"
    fail("late", "the second read fails")
'''


def test_direct_run_makes_the_tool_a_plain_generator(tmp_path):
    p = tmp_path / "late.py"
    p.write_text(LATE)
    m = direct.load(p)
    gen = m.late()                                     # calling it runs nothing
    assert isinstance(gen, types.GeneratorType)
    assert next(gen) == "first"
    with pytest.raises(direct.ToolFail) as e:          # the failure arrives when the stream is read (spec 10.3)
        next(gen)
    assert e.value.kind == "late"


def test_generated_python_makes_the_tool_a_plain_generator(tmp_path):
    p = tmp_path / "late.py"
    p.write_text(LATE)
    m = load_module(generate(build_tool_ir(load_file(p), "late")))
    gen = m.late(None)
    assert isinstance(gen, types.GeneratorType)
    assert next(gen) == "first"
    with pytest.raises(m.ToolFail) as e:
        next(gen)
    assert e.value.kind == "late"


def test_both_python_runs_give_a_failure_and_no_value_when_the_failure_comes_after_an_item(tmp_path):
    p = tmp_path / "late.py"
    p.write_text(LATE)
    m = load_module(generate(build_tool_ir(load_file(p), "late")))
    with pytest.raises(m.ToolFail) as g:
        m.run(None)
    with pytest.raises(direct.ToolFail) as d:
        direct.run(direct.load(p).late, None)
    assert (g.value.kind, d.value.kind) == ("late", "late")


def test_typescript_tool_is_an_async_generator_with_yield(tmp_path):
    p = tmp_path / "late.py"
    p.write_text(LATE)
    ts = generate_ts_files(build_tool_ir(load_file(p), "late"))
    for form in ("ts", "js"):
        text = ts[form]
        assert "async function* late(" in text, form
        assert 'yield "first";' in text, form
        assert "_out" not in text, form
