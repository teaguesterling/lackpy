"""Review fixes for lackpy #76 (R98). One section for each finding. The run-time cases run the committed no-build rt.js under node."""
import json, shutil, subprocess

import pytest
from tooldef import rt
from tooldef.check import check
from tooldef.gen_ts import RT_JS
from tooldef.source import load_source

NODE = shutil.which("node")
HEAD = "from tooldef import tool, fn, Record, Json, fail, service, get\n"


def rules(src):
    return sorted({d.rule for d in check(load_source(HEAD + src))})


def node(js):
    """Run a module body that has `rt` imported; its `out` object is printed as JSON."""
    if not NODE:
        pytest.skip("needs node")
    import tempfile, pathlib
    with tempfile.TemporaryDirectory() as t:
        d = pathlib.Path(t)
        shutil.copy(RT_JS, d / "rt.js")
        (d / "package.json").write_text('{"type": "module"}')
        (d / "t.mjs").write_text(
            'import * as rt from "./rt.js";\nconst out = {};\n'
            'const T = (n, f) => { try { out[n] = f(); } catch (e) { out[n] = "throws: " + e.constructor.name; } };\n'
            + js + "\nconsole.log(JSON.stringify(out));\n")
        done = subprocess.run([NODE, "t.mjs"], cwd=d, capture_output=True, text=True)
        assert done.returncode == 0, done.stderr[-2000:]
        return json.loads(done.stdout)


# ---- F3: // and % take int operands only; a float result that is not finite fails with kind value ---------------------
@pytest.mark.parametrize("expr", ["a // b", "a % b", "a // 2", "2 % a", "a // 2.0", "7 % 2.5"])
def test_f3_floor_division_and_remainder_refuse_a_float_operand(expr):
    assert rules(f'@tool\ndef t(a: float, b: float) -> float:\n    """x"""\n    return {expr}\n') != []


def test_f3_floor_division_and_remainder_still_take_ints():
    assert rules('@tool\ndef t(a: int, b: int) -> int:\n    """x"""\n    return a // b + a % b\n') == []


@pytest.mark.parametrize("f,a,b", [(rt._floordiv, 1e300, 1e-300), (rt._mod, float("inf"), 3.0), (rt._mul, 1e308, 1e308),
                                   (rt._add, 1e308, 1e308), (rt._sub, 1e308, -1e308)])
def test_f3_python_runtime_fails_on_a_float_result_that_is_not_finite(f, a, b):
    with pytest.raises(rt.RangeFail):
        f(a, b)


def test_f3_typescript_runtime_fails_value_on_a_float_result_that_is_not_finite():
    got = node("""
T("floordiv", () => rt.floordiv(1e300, 1e-300));
T("mod", () => rt.mod(1e300, 1e-300));
T("floordiv-ok", () => rt.floordiv(7.5, 2));
""")
    assert got["floordiv"] == "throws: PyValueError"
    assert got["mod"] == "throws: PyValueError"
    assert got["floordiv-ok"] == 3


# ---- F5: the int form or the float form of an operation comes from the declared types ------------------------------------
@pytest.mark.parametrize("tool,want", [("plus", "rt.iadd("), ("minus", "rt.iminus("), ("times", "rt.imul("), ("total", "rt.isum("),
                                       ("fplus", "rt.fadd("), ("fmul", "rt.fmul("), ("squared", "rt.fmul(")])
def test_f5_typescript_names_the_form_after_the_declared_types(tool, want):
    from conftest import FIT
    from tooldef.gen_ts import generate_ts_files
    from tooldef.ir import build_tool_ir
    from tooldef.source import load_file
    assert want in generate_ts_files(build_tool_ir(load_file(FIT / "arith.py"), tool))["ts"]
