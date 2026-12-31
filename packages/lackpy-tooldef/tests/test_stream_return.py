"""R97 case 2: `return value` in a tool whose result is Stream[T] is refused; a bare `return` ends the stream in all three runs."""
import pytest
from tooldef import direct
from tooldef.check import check
from tooldef.gen import generate, load_module
from tooldef.gen_ts import generate_ts_files
from tooldef.ir import build_tool_ir
from tooldef.source import load_file, load_source

HEAD = "from tooldef import tool, Stream\n"


def rules(src):
    return sorted({d.rule for d in check(load_source(HEAD + src))})


@pytest.mark.parametrize("ret", ['return "x"', "return 1", "return None", "return []"])
def test_return_value_in_a_stream_tool_is_refused(ret):
    src = f'@tool(effect="read")\ndef go() -> Stream[str]:\n    yield "a"\n    {ret}\n'
    assert "stream-return" in rules(src), ret


def test_return_value_in_a_branch_of_a_stream_tool_is_refused():
    src = '@tool(effect="read")\ndef go(n: int) -> Stream[str]:\n    yield "a"\n    if n > 1:\n        return "x"\n'
    assert "stream-return" in rules(src)


def test_return_value_is_still_allowed_in_a_tool_with_another_result():
    assert "stream-return" not in rules('@tool(effect="read")\ndef go() -> str:\n    return "x"\n')


BARE = '''
from tooldef import tool, Stream

@tool(effect="read")
def go(n: int) -> Stream[str]:
    yield "a"
    if n > 0:
        return
    yield "b"
'''


def test_a_bare_return_is_allowed():
    assert "stream-return" not in rules(BARE.split("\n", 2)[2])


def test_a_bare_return_ends_the_stream_in_python_and_typescript(tmp_path):
    p = tmp_path / "go.py"
    p.write_text(BARE)
    m = load_module(generate(build_tool_ir(load_file(p), "go")))
    d = direct.load(p)
    assert list(m.go(None, 0)) == list(d.go(0)) == ["a", "b"]
    assert list(m.go(None, 1)) == list(d.go(1)) == ["a"]
    ts = generate_ts_files(build_tool_ir(load_file(p), "go"))
    for form in ("ts", "js"):
        assert "return;" in ts[form], form
