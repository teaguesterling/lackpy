"""Text from a tool file is pasted into generated Python in five places. Each one has a closed grammar, and generate()
refuses a tool whose check did not pass. Each path is tested twice: the check refuses it, and the generator refuses it
even when the check result is forged (the check result travels in the IR, which is plain JSON)."""
import pytest
from tooldef.source import load_source
from tooldef.check import check
from tooldef.ir import build_tool_ir
from tooldef.gen import generate, load_module

BAD = "__import__('os').system('x')"
HEAD = "from tooldef import tool, fn, store, service, get, post, Record\ndev = service('x')\n"
TAIL = "@tool\ndef t() -> int:\n    return 1\n"

PATHS = {
    "record-default": ("default", f"class R(Record):\n    a: int = {BAD}\n@tool\ndef t() -> R:\n    return R(a=1)\n"),
    "param-default": ("default", f"@fn\ndef f(a: int = {BAD}) -> int:\n    return a\n@tool\ndef t() -> int:\n    return f(1)\n"),
    "store-default": ("store", f"x = store('x', int, default={BAD})\n@tool\ndef t() -> int:\n    return x.get()\n"),
    "op-path": ("op-expr", f"@dev.op\ndef o(m: str) -> int:\n    return get('mgmt', f'/a/{{{BAD}}}')\n@tool\ndef t() -> int:\n    return o('a')\n"),
    "op-option": ("op-expr", f"@dev.op\ndef o(m: str) -> int:\n    return get('mgmt', '/a', query={{'k': {BAD}}})\n@tool\ndef t() -> int:\n    return o('a')\n"),
    "op-dunder": ("op-expr", "@dev.op\ndef o(m: str) -> int:\n    return get('mgmt', '/a', query={'k': m.__class__})\n@tool\ndef t() -> int:\n    return o('a')\n"),
    "op-return-type": ("op-type", f"@dev.op\ndef o(m: str) -> {BAD}:\n    return get('mgmt', '/a')\n@tool\ndef t() -> int:\n    return o('a')\n"),
    "op-type-breakout": ("op-type", "@dev.op\ndef o(m: str) -> int | (__import__('os')):\n    return get('mgmt', '/a')\n@tool\ndef t() -> int:\n    return o('a')\n"),
    "plain-def-eval": ("name", "def eval(p: str) -> str:\n    return p\n@tool\ndef t() -> str:\n    return eval('1')\n"),
    "plain-def-print": ("name", "def print(p: str) -> str:\n    return p\n@tool\ndef t() -> str:\n    return print('1')\n"),
    "fn-named-run": ("name", "@fn\ndef run(p: str) -> str:\n    return p\n@tool\ndef t() -> str:\n    return run('1')\n"),
    "fn-named-ctx": ("name", "@fn\ndef ctx(p: str) -> str:\n    return p\n@tool\ndef t() -> str:\n    return ctx('1')\n"),
}


def defs_of(name):
    return load_source(HEAD + PATHS[name][1])


@pytest.mark.parametrize("name", PATHS)
def test_the_check_refuses_it(name):
    assert PATHS[name][0] in {d.rule for d in check(defs_of(name))}


@pytest.mark.parametrize("name", PATHS)
def test_the_generator_refuses_it_even_when_the_check_result_is_forged(name):
    ir = build_tool_ir(defs_of(name), "t")
    ir["check"] = []
    with pytest.raises(ValueError):
        generate(ir)


@pytest.mark.parametrize("name", PATHS)
def test_generate_refuses_a_tool_whose_check_failed(name):
    with pytest.raises(ValueError, match="check"):
        generate(build_tool_ir(defs_of(name), "t"))


def test_generate_refuses_an_ir_that_carries_no_check_result():
    ir = build_tool_ir(load_source(HEAD + TAIL), "t")
    assert ir["check"] == []
    del ir["check"]
    with pytest.raises(ValueError, match="check"):
        generate(ir)


# ---- what must still work -----------------------------------------------------------------------
def test_literal_defaults_are_emitted_as_literals():
    src = HEAD + '''
class R(Record):
    a: int = -1
    b: list[str] = ["x", "y"]
    c: str | None = None
@fn
def f(a: int = -3, b: str = "it's", c: float = 1.5) -> int:
    return a
@tool
def t() -> R:
    f()
    return R()
'''
    ir = build_tool_ir(load_source(src), "t")
    assert ir["check"] == []
    code = generate(ir)
    assert "a: int = -1" in code and "b: list[str] = ['x', 'y']" in code and 'b="it\'s"' in code
    load_module(code)


def test_a_name_that_is_not_a_builtin_or_generated_name_is_allowed():
    ir = build_tool_ir(load_source(HEAD + "@fn\ndef rank(p: str) -> str:\n    return p\n@tool\ndef t() -> str:\n    return rank('1')\n"), "t")
    assert ir["check"] == []
    load_module(generate(ir))
