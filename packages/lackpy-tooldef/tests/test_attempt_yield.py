"""R75: attempt(f, args...) takes the function and then its arguments. R76: a scope marks its body with one bare `yield`."""
import pytest
from tooldef.check import check
from tooldef.source import load_source

HEAD = '''
from tooldef import tool, fn, scope, Record, adapter, Path, fail, note, attempt
@adapter(effect="control")
def poke(n: int) -> int:
    """changes the device"""
    ...
@fn
def pure_helper(x: int) -> int:
    return x + 1
'''


def diags(src):
    return check(load_source(HEAD + src))


def rules(src):
    return sorted({d.rule for d in diags(src)})


# ---- R75 -----------------------------------------------------------------------------------------------------------
def test_attempt_takes_the_function_then_its_arguments():
    assert rules('''
@tool
def t(x: int) -> int:
    r = attempt(pure_helper, x)
    if r.failed:
        fail(r.kind, r.message)
    return r.value
''') == []


def test_attempt_passes_keyword_arguments_through():
    assert rules('''
@tool
def t(x: int) -> int:
    r = attempt(pure_helper, x=x)
    if r.failed:
        fail(r.kind, r.message)
    return r.value
''') == []


def test_the_old_attempt_form_is_refused_with_a_clear_diagnostic():
    ds = [d for d in diags('''
@tool
def t(x: int) -> int:
    r = attempt(pure_helper(x))
    if r.failed:
        fail(r.kind, r.message)
    return r.value
''') if d.rule == "attempt-form"]
    assert len(ds) == 1 and "attempt(pure_helper, x)" in ds[0].message


@pytest.mark.parametrize("call", ["attempt()", "attempt(len, [x])", "attempt(x)", "attempt(1)"])
def test_attempt_needs_a_definition_as_its_first_argument(call):
    assert "attempt-form" in rules(f'''
@tool
def t(x: int) -> int:
    r = {call}
    return x
''')


def test_the_effect_of_an_attempted_adapter_counts():
    assert "effect" in rules('''
@tool(effect="read")
def t(n: int) -> int:
    r = attempt(poke, n)
    return n
''')


# ---- R76 -----------------------------------------------------------------------------------------------------------
SCOPE = '''
@scope
def s(k: str):
    note(k)
    yield
    note("after")
@tool
def t(k: str) -> str:
    with s(k):
        return k
'''


def test_one_bare_yield_in_a_scope_is_allowed():
    assert rules(SCOPE) == []


def test_hold_is_no_longer_a_name():
    assert "free-name" in rules(SCOPE.replace("yield", "hold()"))


@pytest.mark.parametrize("body,what", [
    ("    yield k\n", "a yield with a value"),
    ("    yield\n    yield\n", "two yields"),
    ("    note(k)\n", "no yield"),
    ("    if k == 'a':\n        yield\n", "a yield inside an if"),
    ("    x = yield\n", "a yield used as a value"),
])
def test_a_scope_has_exactly_one_bare_yield_statement(body, what):
    src = f'''
@scope
def s(k: str):
{body}
@tool
def t(k: str) -> str:
    with s(k):
        return k
'''
    assert "yield" in rules(src), what


@pytest.mark.parametrize("kind", ["fn", "tool"])
def test_yield_is_refused_outside_a_scope(kind):
    assert "yield" in rules(f'''
@{kind}
def t(k: str) -> str:
    yield
    return k
''')
