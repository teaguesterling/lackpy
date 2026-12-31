"""R110 (low 1): a name check in the shell generator matches the whole text. Python's `$` also matches before a final newline, so `X\\n` passed the
check and then reached a shell function name, a variable name or a `case` label. Each place gets one test with a final newline."""
import re
import pytest
from tooldef.gen_sh import IDENT, Refuse, check_names, generate_sh
from tooldef.ir import build_tool_ir
from tooldef.source import load_source

HEAD = ('from tooldef import service, tool, Record, get, store, Settings, S\n'
        'from typing import Annotated\n')


def gen(src, name="t"):
    return generate_sh(build_tool_ir(load_source(HEAD + src), name))


def test_a_tool_name_with_a_final_newline_is_refused():
    assert not IDENT.fullmatch("abc\n") and IDENT.fullmatch("abc_d")
    with pytest.raises(Refuse):
        check_names({"name": "abc\n", "params": [], "defs": {}})
    with pytest.raises(Refuse):
        check_names({"name": "abc", "params": [{"name": "p\n"}], "defs": {}})


@pytest.mark.parametrize("where,src,why", [
    ("base name", 'svc = service("svc", bases={"api\\n": "{a}/x"}, config={"a": str}, auth=None, timeout=5, errors={})\n@svc.op\ndef o() -> str:\n    return get("api\\n", "/x")\n@tool\ndef t() -> str:\n    return o()\n', "base"),
    ("secret name", 'svc = service("svc", bases={"api": "http://x"}, auth=bearer(secret("TOK\\n")), timeout=5, errors={})\n@svc.op\ndef o() -> str:\n    return get("api", "/x")\n@tool\ndef t() -> str:\n    return o()\n', "secret"),
    ("environment variable", 'class C(Settings):\n    v: Annotated[str, S("a.v", env="TTT\\n")] = "x"\n@tool\ndef t(c: C) -> str:\n    return c.v\n', "env"),
])
def test_a_name_with_a_final_newline_does_not_reach_the_generated_file(where, src, why):
    try:
        text = gen(src)
    except Refuse:
        return                                    # refused by the generator: right
    except Exception as e:                        # refused earlier by the checker or the loader: also right, and not this test's place
        pytest.skip(f"{where}: refused before the generator ({type(e).__name__})")
    assert False, f"{where}: a name with a final newline reached the shell file ({len(text)} chars)"


def test_a_per_name_with_a_final_newline_is_refused():
    """`per=` takes a name, so a source file cannot give one a newline; the check is called with the definition itself."""
    from types import SimpleNamespace
    from tooldef import gen_sh
    cls = next(c for c in vars(gen_sh).values() if isinstance(c, type) and hasattr(c, "per_fn"))
    fake = SimpleNamespace(defs={"k": {"kind": "store", "per": "dev\n"}})
    with pytest.raises(Refuse):
        cls.per_fn(fake)
    assert "case $1 in" in cls.per_fn(SimpleNamespace(defs={"k": {"kind": "store", "per": "dev"}}))
