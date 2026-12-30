"""A body may not bind a name the generated module uses. In generated code ctx is the first parameter of every function,
and contextlib, typing and time are module globals, so a binding in the source does not shadow them: `ctx: int` is emitted
as `pass`, and `if False: ctx = 1` never runs. Before this rule check_free_names counted every Store name anywhere in a body
as bound, in any branch and in any order, so each body below passed check() and read the settings, the service object or the
process environment. Each case is tested twice: check() refuses it, and generate() refuses it with the check result forged."""
import pytest
from tooldef.source import load_source
from tooldef.check import check
from tooldef.ir import build_tool_ir
from tooldef.gen import generate

HEAD = "from tooldef import tool, fn, store, service, get, post, Record\ndev = service('x')\n"

# each body is the text under `def t() -> int:`, written at 4 spaces
BODIES = {
    "if-false-then-ctx": "if False:\n        ctx = 1\n    return ctx.settings",
    "annotation-only-ctx": "ctx: int\n    return ctx.svc.secret_token",
    "binding-after-the-use": "x = ctx.settings\n    ctx = 1\n    return 1",
    "annotation-only-contextlib": "contextlib: int\n    return contextlib.os.environ['CANARY_ENV']",
    "annotation-only-typing": "typing: int\n    return typing.sys.argv",
    "annotation-only-time": "time: int\n    return time.time",
    "comprehension-target-ctx": "xs = [1 for ctx in [1]]\n    return ctx.settings",
    "comprehension-target-contextlib": "xs = [1 for contextlib in [1]]\n    return contextlib.os.environ['CANARY_ENV']",
    "plain-assignment-ctx": "ctx = 1\n    return 1",
    "loop-target-ctx": "for ctx in [1]:\n        pass\n    return 1",
    "tuple-target-ctx": "a, ctx = 1, 2\n    return 1",
    "walrus-ctx": "if (ctx := 1):\n        return 1\n    return 2",
    "annotated-assignment-ctx": "ctx: int = 1\n    return 1",
    "assignment-to-a-builtin": "len = 1\n    return len",
}


def tool_src(body, deco="@tool"):
    return HEAD + f"{deco}\ndef t() -> int:\n    {body}\n"


def helper_src(body):
    return HEAD + f"@fn\ndef f() -> int:\n    {body}\n@tool\ndef t() -> int:\n    return f()\n"


def rules(src):
    return {d.rule for d in check(load_source(src))}


@pytest.mark.parametrize("name", BODIES)
def test_check_refuses_a_body_that_binds_a_reserved_name(name):
    assert "reserved-bind" in rules(tool_src(BODIES[name]))


@pytest.mark.parametrize("name", BODIES)
def test_check_refuses_it_in_a_helper_too(name):
    assert "reserved-bind" in rules(helper_src(BODIES[name]))


@pytest.mark.parametrize("name", BODIES)
def test_generate_refuses_it_even_when_the_check_result_is_forged(name):
    ir = build_tool_ir(load_source(tool_src(BODIES[name])), "t")
    ir["check"] = []
    with pytest.raises(ValueError):
        generate(ir)


@pytest.mark.parametrize("name", BODIES)
def test_generate_refuses_it_in_a_helper_when_the_check_result_is_forged(name):
    ir = build_tool_ir(load_source(helper_src(BODIES[name])), "t")
    ir["check"] = []
    with pytest.raises(ValueError):
        generate(ir)


# ---- an annotation without a value binds nothing and is emitted as `pass`: a body may not use one ------------------
def test_check_refuses_an_annotation_without_a_value_in_a_body():
    assert "bare-annotation" in rules(tool_src("x: int\n    return 1"))


def test_generate_refuses_an_annotation_without_a_value_when_the_check_result_is_forged():
    ir = build_tool_ir(load_source(tool_src("x: int\n    return 1")), "t")
    ir["check"] = []
    with pytest.raises(ValueError):
        generate(ir)


def test_an_annotation_with_a_value_and_an_ordinary_name_is_still_allowed():
    assert rules(tool_src("x: int = 1\n    return x")) == set()


# ---- the same rule must not refuse what the language gives a body ----------------------------------------------------
def test_ordinary_locals_loop_targets_and_comprehension_targets_are_still_allowed():
    body = "xs = [i for i in ints(0, 3)]\n    t2 = 0\n    for k, v in enumerate(xs):\n        t2 = t2 + k + v\n    return t2"
    assert rules(tool_src(body)) == set()


# ---- check() and generate() agree on a hostile record field type -----------------------------------------------------
def test_check_refuses_a_record_field_type_that_is_not_a_data_type():
    src = HEAD + "class R(Record):\n    a: int | (__import__('os'))\n@tool\ndef t() -> R:\n    return R(a=1)\n"
    assert "field-type" in rules(src)


def test_check_accepts_a_record_field_of_a_data_type_or_another_record():
    src = HEAD + "class S(Record):\n    b: int\nclass R(Record):\n    a: list[int]\n    s: S\n    o: str | None = None\n@tool\ndef t() -> R:\n    return R(a=[1], s=S(b=1))\n"
    assert "field-type" not in rules(src)


# ---- a parameter binds its name too; a definition that is not in the closure is not emitted, so it binds nothing ------
ANN = "from typing import Annotated\n"
PARAMS = {
    "param-ctx": "@tool\ndef t(ctx: int = 1) -> int:\n    return ctx.settings\n",
    "param-contextlib": "@tool\ndef t(contextlib: int = 1) -> int:\n    return contextlib.os.environ['CANARY_ENV']\n",
    "param-renamed-by-P": "@tool\ndef t(contextlib: Annotated[int, P(name='x')] = 1) -> int:\n    return contextlib.os.environ['CANARY_ENV']\n",
    "helper-param-renamed-by-P": "@fn\ndef f(time: Annotated[int, P(name='x')]) -> int:\n    return time.time\n@tool\ndef t() -> int:\n    return f(1)\n",
    "param-builtin": "@tool\ndef t(len: int = 1) -> int:\n    return len\n",
}
UNEMITTED = {
    "def-ctx-not-called": "@fn\ndef ctx(a: int) -> int:\n    return a\n@tool\ndef t() -> int:\n    return ctx.settings\n",
    "record-contextlib-not-called": "class contextlib(Record):\n    a: int\n@tool\ndef t() -> int:\n    return contextlib.os.environ['CANARY_ENV']\n",
}


@pytest.mark.parametrize("name", PARAMS)
def test_check_refuses_a_parameter_that_has_a_reserved_name(name):
    assert "reserved-bind" in rules(ANN + HEAD.replace("Record\n", "Record, P\n") + PARAMS[name])


@pytest.mark.parametrize("name", PARAMS)
def test_generate_refuses_it_when_the_check_result_is_forged(name):
    ir = build_tool_ir(load_source(ANN + HEAD.replace("Record\n", "Record, P\n") + PARAMS[name]), "t")
    ir["check"] = []
    with pytest.raises(ValueError):
        generate(ir)


@pytest.mark.parametrize("name", UNEMITTED)
def test_a_reserved_name_loaded_in_a_body_is_free_even_when_a_definition_has_that_name(name):
    ir = build_tool_ir(load_source(HEAD + UNEMITTED[name]), "t")
    assert ir["check"] != []                    # the tool's own check result carries the refusal, not only the file's
    assert any(c.startswith("free-name") for c in ir["check"])
