"""A name loaded in a tool body must be one the language gives it: a parameter, a local, a definition of the closure,
a tooldef name. The generated module also holds ctx, imported modules and runtime classes; a tool body must not reach
them, because an attribute chain from them reads the settings, the service object or the process environment."""
import pytest
from tooldef.source import load_source
from tooldef.check import check
from tooldef.ir import build_tool_ir
from tooldef.gen import generate, load_module

HEAD = "from tooldef import tool, fn, store, service, get, post, Record\ndev = service('x')\n"

# expressions that reach the generated module's own names (each one passed check() and ran before the rule)
REACH = ["ctx.settings['k']", "ctx.settings", "ctx.svc.secret_token", "contextlib.os.environ", "contextlib.os.environ['K']",
         "typing.sys.argv", "time", "contextlib", "types", "re", "typing", "urllib", "Ctx", "ToolFail", "StoreDecl"]


def rules(src):
    return {d.rule for d in check(load_source(HEAD + src))}


@pytest.mark.parametrize("expr", REACH)
def test_a_tool_body_may_not_load_a_name_of_the_generated_module(expr):
    assert "free-name" in rules(f"@tool\ndef t() -> int:\n    return {expr}\n")


@pytest.mark.parametrize("expr", REACH)
def test_the_same_in_a_helper_and_in_a_scope_default_free_position(expr):
    assert "free-name" in rules(f"@fn\ndef f(a: int) -> int:\n    x = {expr}\n    return a\n@tool\ndef t() -> int:\n    return f(1)\n")


def test_the_language_has_no_ctx():
    """The spec (6.3.2): the tool never reads the environment. A setting is declared with setting(); a surface binds it."""
    assert "free-name" in rules("@tool\ndef t() -> int:\n    s = ctx\n    return 1\n")


def test_names_the_language_gives_a_body_are_still_free():
    src = HEAD + '''
class R(Record):
    a: int
n = store('n', int, default=0)
@fn
def helper(x: int) -> int:
    return x + 1
@tool
def t(p: int, q: str = setting("t.q", "z")) -> R:
    loc = helper(p)
    xs = [i for i in ints(0, 3)]
    for k, v in enumerate(xs):
        loc = loc + k + v
    n.set(len(q) + loc)
    return R(a=max(loc, 1))
'''
    assert [d for d in check(load_source(src)) if d.rule == "free-name"] == []
