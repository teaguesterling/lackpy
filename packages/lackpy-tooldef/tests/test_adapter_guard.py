"""R95 (spec 8.3.7, 8.4, 8.5.2): the runtime guards each adapter call; an undeclared kind and any other exception become a failure
of the reserved kind `adapter`, which attempt catches; a scope adapter that fails after the body follows rule 9.2.4; the reserved
kinds are the full table of 8.5.2; attempt on a stream is refused. The three runs agree on these cases through the examples
`adapter-*`; the tests here pin the rule in the two Python runs and the checker."""
from types import SimpleNamespace

import contextlib
import pytest
from tooldef import direct
from tooldef.check import RESERVED_ERROR_KINDS, check
from tooldef.gen import generate, load_module
from tooldef.ir import build_tool_ir
from tooldef.source import load_file, load_source

FILE = '''
from tooldef import tool, adapter, attempt, fail

@adapter(effect="read", errors={"missing"})
def probe(x: str) -> str:
    """Looks x up."""
    ...

@adapter(scope=True, effect="read")
def lock() -> None:
    """Holds a lock."""
    ...

@tool(effect="read")
def look(x: str) -> str:
    r = attempt(probe, x)
    if r.failed:
        return r.kind + "|" + r.message
    return r.value

@tool(effect="read")
def locked(x: str) -> str:
    with lock():
        return x
'''


@contextlib.contextmanager
def fine():
    yield


def raising(exc):
    def f(*_a):
        raise exc
    return f


def bad_enter():
    raise RuntimeError("no lock")


@contextlib.contextmanager
def bad_exit():
    yield
    raise RuntimeError("unlock failed")


def kit(tmp_path):
    p = tmp_path / "guard.py"
    p.write_text(FILE)
    d = direct.load(p)
    g = load_module(generate(build_tool_ir(load_file(p), "look")))
    g2 = load_module(generate(build_tool_ir(load_file(p), "locked")))
    from tooldef import rt
    return {"direct": (lambda t, ad, **kw: direct.run(getattr(d, t), None, ad, **kw), rt.ToolFail),
            "generated": (lambda t, ad, **kw: (g if t == "look" else g2).run(None, ad, **kw), g.ToolFail)}   # a generated module has its own ToolFail


@pytest.fixture(params=["direct", "generated"])
def both(request, tmp_path):
    return kit(tmp_path)[request.param]


@pytest.fixture
def run(both):
    return both[0]


@pytest.fixture
def fail_cls(both):
    return both[1]


def test_a_declared_kind_passes_through_and_attempt_catches_it(run, fail_cls):
    ad = SimpleNamespace(probe=raising(fail_cls("missing", "gone")), lock=fine)
    assert run("look", ad, x="a")["value"] == "missing|gone"


def test_an_undeclared_kind_becomes_the_reserved_kind_adapter(run, fail_cls):
    ad = SimpleNamespace(probe=raising(fail_cls("zzz", "x\nmore")), lock=fine)
    assert run("look", ad, x="a")["value"] == "adapter|adapter probe failed with the undeclared kind 'zzz': x"


def test_any_other_exception_becomes_the_reserved_kind_adapter(run):
    ad = SimpleNamespace(probe=raising(ValueError("boom\nsecond line")), lock=fine)
    assert run("look", ad, x="a")["value"] == "adapter|adapter probe failed: boom"


def test_a_scope_adapter_that_fails_before_the_body_ends_the_call_and_the_body_does_not_run(run):
    ad = SimpleNamespace(probe=lambda x: x, lock=bad_enter)
    with pytest.raises(Exception) as e:
        run("locked", ad, x="a")
    assert e.value.kind == "adapter" and "adapter lock failed: no lock" in e.value.message


def test_a_scope_adapter_that_fails_after_the_body_keeps_the_result_as_a_flag(run):
    ad = SimpleNamespace(probe=lambda x: x, lock=bad_exit)
    r = run("locked", ad, x="a")
    assert r["value"] == "a"
    assert [(f["kind"], f["message"]) for f in r["flags"]] == [("adapter", "adapter lock failed: unlock failed")]


# ---- the checker -----------------------------------------------------------------------------------------------
def test_the_reserved_kinds_are_the_whole_table_of_spec_8_5_2():
    assert RESERVED_ERROR_KINDS == {"http", "unreachable", "timeout", "protocol", "adapter", "store", "sealed", "conflict",
                                    "offline", "index", "value"}


@pytest.mark.parametrize("kind", ["adapter", "http", "timeout"])
def test_a_service_map_or_an_adapter_may_not_reuse_a_reserved_kind(kind):
    svc = f'from tooldef import service\ns = service("s", bases={{"a": "http://x"}}, errors={{404: "{kind}"}})\n'
    assert any(d.rule == "reserved-kind" for d in check(load_source(svc)))
    ad = f'from tooldef import adapter\n@adapter(effect="read", errors={{"{kind}"}})\ndef f(x: str) -> str:\n    ...\n'
    assert any(d.rule == "reserved-kind" for d in check(load_source(ad)))


STREAMS = '''
from tooldef import tool, fn, attempt, Stream, service, post
svc = service("s", bases={"a": "http://x"})
@svc.op
def lines() -> Stream[str]:
    return post("a", "/l", stream="ndjson")
@tool(effect="control")
def inner() -> Stream[str]:
    yield "a"
@tool(effect="control")
def t() -> str:
    r = attempt(%s)
    if r.failed:
        return "x"
    return "y"
'''


@pytest.mark.parametrize("f", ["lines", "inner"])
def test_attempt_on_a_function_whose_result_is_a_stream_is_refused(f):
    ds = [d for d in check(load_source(STREAMS % f)) if d.rule == "attempt-stream"]
    assert len(ds) == 1 and "Stream" in ds[0].message
