"""Stage a: parse + check. eager coalesce and optional access first."""
import pytest
from conftest import FIT, TOOLS
from tooldef.source import load_source, load_file
from tooldef.check import check

HEAD = '''
from tooldef import tool, fn, Record, coalesce, adapter, op, Path, fail
@adapter(effect="read")
def state_file() -> Path:
    """host path"""
    ...
@fn
def via_adapter() -> Path:
    return state_file()
@fn
def pure_helper(x: int) -> int:
    return x + 1
class Cand(Record):
    name: str = "x"
class Box(Record):
    item: Cand | None = None
    tags: list[str] | None = None
'''

def rules(src):
    return sorted({d.rule for d in check(load_source(HEAD + src))})

# --- coalesce is eager; no effectful call in its second argument -----------------
def test_r21_adapter_call_in_coalesce_second_arg_is_refused():
    # Python evaluates both arguments, so state_file() would run even when file is set.
    assert "eager-coalesce" in rules('''
@tool
def t(file: Path | None = None) -> Path:
    return coalesce(file, state_file())
''')

def test_r21_helper_that_calls_an_adapter_is_refused():
    assert "eager-coalesce" in rules('''
@tool
def t(file: Path | None = None) -> Path:
    return coalesce(file, via_adapter())
''')

def test_r21_lazy_conditional_form_is_allowed():
    assert "eager-coalesce" not in rules('''
@tool
def t(file: Path | None = None) -> Path:
    return file if file is not None else state_file()
''')

def test_r21_allows_literal_record_and_pure_helper():
    assert rules('''
@tool
def t(b: Box, n: int | None = None) -> int:
    c = coalesce(b.item, Cand())
    return coalesce(n, pure_helper(1)) + len(c.name)
''') == []

# --- is None narrows T | None to T ------------------------------------------------
def test_r22_attribute_of_optional_without_test_is_refused():
    assert "optional-access" in rules('''
@tool
def t(b: Box) -> str:
    return b.item.name
''')

def test_r22_is_not_none_test_narrows_in_if_branch():
    assert "optional-access" not in rules('''
@tool
def t(b: Box) -> str:
    if b.item is not None:
        return b.item.name
    return ""
''')

def test_r22_narrows_in_conditional_expression():
    assert "optional-access" not in rules('''
@tool
def t(b: Box) -> str:
    return b.item.name if b.item is not None else ""
''')

def test_r22_narrowing_does_not_leak_to_the_other_branch():
    assert "optional-access" in rules('''
@tool
def t(b: Box) -> str:
    if b.item is not None:
        return ""
    else:
        return b.item.name
''')

def test_r22_early_exit_narrows_the_rest_of_the_body():
    assert "optional-access" not in rules('''
@tool
def t(b: Box) -> str:
    if b.item is None:
        fail("none", "no item")
    return b.item.name
''')

def test_r22_and_narrows_the_right_operand():
    assert "optional-access" not in rules('''
@tool
def t(b: Box) -> bool:
    return b.item is not None and len(b.item.name) > 0
''')

def test_r22_attempt_value_needs_ok():
    assert "optional-access" in rules('''
@tool
def t(x: int) -> int:
    r = attempt(pure_helper, x)
    return r.value
''')

def test_r22_attempt_value_after_failed_exit_is_allowed():
    assert "optional-access" not in rules('''
@tool
def t(x: int) -> int:
    r = attempt(pure_helper, x)
    if r.failed:
        fail(r.kind, r.message)
    return r.value
''')

# --- the subset's refused list ---------------------------------------------------------
@pytest.mark.parametrize("body,rule", [
    ("while True:\n        pass\n    return 1", "refused"),
    ("try:\n        pass\n    except Exception:\n        pass\n    return 1", "refused"),
    ("f = lambda: 1\n    return 1", "refused"),
    ("return x ** 2", "refused"),               # R85.7: / is allowed and gives a float; ** stays refused
    ("xs = [1, 2]\n    xs.append(3)\n    return 1", "refused"),
    ("xs = [1, 2]\n    return xs[0:1]", "refused"),
])
def test_refused_constructs(body, rule):
    src = f"@tool\ndef t(x: int) -> int:\n    {body}\n"
    assert rule in rules(src)

# --- lackpy tier -----------------------------------------------------------------------
def test_lackpy_safety_rule_is_reported_with_its_id():
    ds = check(load_source(HEAD + '''
@tool
def t(x: int) -> int:
    return eval("1")
'''))
    assert any(d.rule.startswith("lackpy.safety") for d in ds)

# --- all ten files ---------------------------------------------------------------------
def test_fits_passes_check():
    assert check(load_file(FIT / "fits.py")) == []


@pytest.mark.parametrize("call, ok", [('fail("k", "m")', True), ('fail("k", "m", status=404)', True), ('fail("k")', True),
                                      ('fail("k", "m", 404)', False), ('fail("k", "m", code=1)', False), ('fail("k", "m", status=1, x=2)', False)])
def test_fail_takes_a_kind_a_message_and_the_keyword_status(call, ok):
    src = f"from tooldef import tool, fail\n@tool\ndef t(x: int) -> int:\n    if x > 0:\n        {call}\n    return x\n"
    assert ("fail-form" not in {d.rule for d in check(load_source(src))}) is ok


def test_done_is_for_an_sse_stream_only():
    head = "from tooldef import service, Record, Stream, post\nsvc = service('s', bases={'a': '/x'})\nclass C(Record):\n    n: int = 0\n"
    op = head + "@svc.op\ndef s() -> Stream[C]:\n    return post('a', '/x', stream=%s, done='end')\n"
    assert "op-stream" not in {d.rule for d in check(load_source(op % "'sse'"))}
    assert "op-stream" in {d.rule for d in check(load_source(op % "'ndjson'"))}


@pytest.mark.parametrize("body", ['return f"{a / b}"', "return xs[a / b]", "return str(a / b)"])
def test_a_float_is_refused_in_an_f_string_and_as_an_index_but_not_as_str(body):
    """R85.7 keeps R23: a float does not enter a string or an index."""
    src = f"from tooldef import tool\n@tool\ndef t(a: int, b: int, xs: list[str]) -> str:\n    {body}\n"
    assert bool(check(load_source(src))) is not body.startswith("return str")
