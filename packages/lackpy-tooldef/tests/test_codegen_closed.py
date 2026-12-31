"""Text from a tool file is pasted into generated Python in six places. Each one has a closed grammar, and generate()
refuses a tool whose check did not pass. Each path is tested twice: the check refuses it, and the generator refuses it
even when the check result is forged (the check result travels in the IR, which is plain JSON)."""
import pytest
from tooldef.source import load_source
from tooldef.check import check
from tooldef.ir import build_tool_ir
from tooldef.gen import generate, load_module

BAD = "__import__('os').system('x')"
# a parameter name set through Annotated[T, P(name=...)]: it closes the def line and adds a statement at import time
BAD_NAME = 'b=1):\\n    pass\\nprint("RAN-AT-IMPORT")\\ndef _u(c'
HEAD = "from typing import Annotated\nfrom tooldef import tool, fn, store, service, get, post, Record, P\ndev = service('x')\n"
TAIL = "@tool\ndef t() -> int:\n    return 1\n"

PATHS = {
    "record-default": ("default", f"class R(Record):\n    a: int = {BAD}\n@tool\ndef t() -> R:\n    return R(a=1)\n"),
    "param-default": ("default", f"@fn\ndef f(a: int = {BAD}) -> int:\n    return a\n@tool\ndef t() -> int:\n    return f(1)\n"),
    "store-default": ("store", f"x = store('x', int, default={BAD})\n@tool\ndef t() -> int:\n    return x.get()\n"),
    "op-path": ("op-expr", f"@dev.op\ndef o(m: str) -> int:\n    return get('mgmt', f\"/a/{{{BAD}}}\")\n@tool\ndef t() -> int:\n    return o('a')\n"),
    "op-option": ("op-expr", f"@dev.op\ndef o(m: str) -> int:\n    return get('mgmt', '/a', query={{'k': {BAD}}})\n@tool\ndef t() -> int:\n    return o('a')\n"),
    "op-dunder": ("op-expr", "@dev.op\ndef o(m: str) -> int:\n    return get('mgmt', '/a', query={'k': m.__class__})\n@tool\ndef t() -> int:\n    return o('a')\n"),
    "op-return-type": ("op-type", f"@dev.op\ndef o(m: str) -> {BAD}:\n    return get('mgmt', '/a')\n@tool\ndef t() -> int:\n    return o('a')\n"),
    "op-type-breakout": ("op-type", "@dev.op\ndef o(m: str) -> int | (__import__('os')):\n    return get('mgmt', '/a')\n@tool\ndef t() -> int:\n    return o('a')\n"),
    "plain-def-eval": ("name", "def eval(p: str) -> str:\n    return p\n@tool\ndef t() -> str:\n    return eval('1')\n"),
    "plain-def-print": ("name", "def print(p: str) -> str:\n    return p\n@tool\ndef t() -> str:\n    return print('1')\n"),
    "fn-named-run": ("name", "@fn\ndef run(p: str) -> str:\n    return p\n@tool\ndef t() -> str:\n    return run('1')\n"),
    "param-name": ("param-meta", f"@tool\ndef t(a: Annotated[int, P(name={BAD_NAME!r})] = 1) -> int:\n    return 1\n"),
    "param-name-keyword": ("param-meta", "@tool\ndef t(a: Annotated[int, P(name='class')] = 1) -> int:\n    return 1\n"),
    "param-name-builtin": ("param-meta", "@tool\ndef t(a: Annotated[int, P(name='eval')] = 1) -> int:\n    return 1\n"),
    "op-param-name": ("param-meta", f"@dev.op\ndef o(m: Annotated[str, P(name={BAD_NAME!r})]) -> int:\n    return get('mgmt', '/a')\n@tool\ndef t() -> int:\n    return o('a')\n"),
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


# ---- a forged IR: the name is emitted at one place, and generate() checks it there ----------------------------
@pytest.mark.parametrize("where", ["tool", "param", "def"])
def test_a_forged_ir_name_is_refused_by_the_generator(where):
    src = HEAD + "@fn\ndef f(a: int) -> int:\n    return a\n@tool\ndef t(x: int = 1) -> int:\n    return f(x)\n"
    ir = build_tool_ir(load_source(src), "t")
    assert ir["check"] == []
    evil = "z):\n    pass\nprint('FORGED')\ndef _u(c"
    if where == "tool":
        ir["name"] = evil
    elif where == "param":
        ir["params"][0]["name"] = evil
    else:
        ir["defs"]["f"]["params"][0]["name"] = evil
    with pytest.raises(ValueError):
        generate(ir)


def test_a_known_hint_is_still_allowed_on_a_parameter():
    src = HEAD + "@tool\ndef t(a: Annotated[int | None, P(min=1, help='n')] = None) -> int:\n    return 1\n"
    ir = build_tool_ir(load_source(src), "t")
    assert ir["check"] == []
    load_module(generate(ir))


# ---- the record field type, with the check result forged (the generator is the only guard here) --------------------
def test_the_generator_refuses_a_record_field_type_even_when_the_check_result_is_forged():
    src = HEAD + "class R(Record):\n    a: int\n@tool\ndef t() -> R:\n    return R(a=1)\n"
    ir = build_tool_ir(load_source(src), "t")
    ir["defs"]["R"]["fields"][0]["type"] = "int | (__import__('os'))"
    ir["check"] = []
    with pytest.raises(ValueError, match="type"):
        generate(ir)


# ---- names that break the generated module or look like its own ------------------------------------------------
NAMES = {
    "store-dunder": "__x__ = store('x', int, default=1)\n@tool\ndef t() -> int:\n    return __x__.get()\n",
    "record-dunder": "class __x__(Record):\n    a: int\n@tool\ndef t() -> __x__:\n    return __x__(a=1)\n",
    "field-dunder": "class R(Record):\n    __init__: int\n@tool\ndef t() -> R:\n    return R(__init__=1)\n",
    "fn-underscore": "@fn\ndef _after(a: int) -> int:\n    return a\n@tool\ndef t() -> int:\n    return _after(1)\n",
}


@pytest.mark.parametrize("name", NAMES)
def test_the_check_refuses_the_name(name):
    assert "name" in {d.rule for d in check(load_source(HEAD + NAMES[name]))}


@pytest.mark.parametrize("name", NAMES)
def test_the_generator_refuses_the_name_even_when_the_check_result_is_forged(name):
    ir = build_tool_ir(load_source(HEAD + NAMES[name]), "t")
    ir["check"] = []
    with pytest.raises(ValueError):
        generate(ir)


# ---- P(...) keys that are not hints: the check refuses them, and the IR builder does not apply them -----------------
@pytest.mark.parametrize("key,val", [("setting", "'x'"), ("default", "5"), ("required", "False")])
def test_p_keys_that_are_not_hints_are_refused_and_not_applied(key, val):
    src = HEAD + f"@tool\ndef t(a: Annotated[int, P({key}={val})] = 1) -> int:\n    return 1\n"
    defs = load_source(src)
    assert "param-meta" in {d.rule for d in check(defs)}
    p = build_tool_ir(defs, "t")["params"][0]
    assert p.get("setting") is None and p["default"] == 1 and p["required"] is False
