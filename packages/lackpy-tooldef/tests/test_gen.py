"""Stage d: IR -> a runnable Python module per tool. The runs against a fake service are the recorded examples:
tests/examples/*.json, replayed by test_examples.py (generated Python) and test_examples_ts.py (TypeScript)."""
from conftest import FIT, TOOLS
from tooldef.source import load_file
from tooldef.ir import build_tool_ir, tools_of_file
from tooldef.gen import generate


def test_every_tool_generates_and_compiles():
    for f in TOOLS:
        defs = load_file(FIT / f"{f}.py")
        for t in tools_of_file(defs, f):
            src = generate(build_tool_ir(defs, t))
            compile(src, f"{t}.py", "exec")


def test_generated_module_uses_the_standard_library_only():
    src = generate(build_tool_ir(load_file(FIT / "fits.py"), "fits"))
    import ast
    mods = set()
    for n in ast.walk(ast.parse(src)):
        if isinstance(n, ast.Import):
            mods |= {a.name.split(".")[0] for a in n.names}
        if isinstance(n, ast.ImportFrom):
            mods.add(n.module.split(".")[0])
    assert mods <= {"__future__", "ast", "contextlib", "datetime", "re", "time", "types", "typing", "urllib", "copy", "sys", "math"}
