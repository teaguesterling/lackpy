"""Review follow-ups for the TypeScript target: an own-property check on the parameters, and both marker characters."""
import json, os, pathlib, shutil, subprocess

import pytest
from tooldef.gen_ts import RT_DTS, RT_JS, RT_TS, generate_ts_files
from tooldef.ir import build_tool_ir
from tooldef.source import load_source
from test_gen_ts import _errors_literal, _fits_with_errors

NODE = shutil.which("node")
TSC = os.environ.get("TOOLDEF_TSC") or shutil.which("tsc")
FLAGS = ["--target", "ES2022", "--module", "ES2022", "--moduleResolution", "Bundler", "--lib", "ES2022,DOM", "--strict", "--skipLibCheck"]
SRC = 'from tooldef import tool\n@tool\ndef t(toString: str = "dflt", valueOf: int = 5) -> str:\n    return f"{toString}/{valueOf}"\n'
MAIN = ('import { run } from "./t.js";\n'
        'const a = await run(null, null, { params: {} });\n'
        'const b = await run(null, null, { params: { toString: "given" } });\n'
        'console.log(JSON.stringify([a.json, b.json]));\n')


def _run_node(folder):
    (folder / "package.json").write_text('{"type": "module"}')
    (folder / "main.mjs").write_text(MAIN)
    done = subprocess.run([NODE, str(folder / "main.mjs")], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-1500:]
    return json.loads(done.stdout)


def test_a_parameter_named_like_an_object_method_takes_its_default_in_the_js_form(tmp_path):
    if not NODE:
        pytest.skip("needs node")
    files = generate_ts_files(build_tool_ir(load_source(SRC), "t"))
    (tmp_path / "t.js").write_text(files["js"])
    shutil.copy(RT_JS, tmp_path / "rt.js")
    assert _run_node(tmp_path) == ["dflt/5", "given/5"]


def test_a_parameter_named_like_an_object_method_takes_its_default_in_the_ts_form(tmp_path):
    if not NODE or not TSC:
        pytest.skip("needs node and tsc")
    files = generate_ts_files(build_tool_ir(load_source(SRC), "t"))
    (tmp_path / "t.ts").write_text(files["ts"])
    shutil.copy(RT_TS, tmp_path / "rt.ts")
    out = tmp_path / "out"
    done = subprocess.run([TSC, str(tmp_path / "t.ts"), *FLAGS, "--outDir", str(out)], capture_output=True, text=True)
    assert done.returncode == 0, done.stdout
    assert _run_node(out) == ["dflt/5", "given/5"]


@pytest.mark.parametrize("marker, escape", [("\u27e6", "\\u27e6"), ("\u27e7", "\\u27e7")])
def test_each_marker_character_alone_is_escaped_in_every_form(tmp_path, marker, escape):
    """The generator cuts text between U+27E6 and U+27E7. A tool string with either one, alone, must reach the output as an escape."""
    files = generate_ts_files(_fits_with_errors(tmp_path, {401: f"lone {marker} here", 404: "ok"}))
    for form in ("js", "ts", "d.ts"):
        assert "\u27e6" not in files[form] and "\u27e7" not in files[form], form      # no raw marker is left in any form
    for form in ("js", "ts"):
        assert escape in files[form], form
        assert _errors_literal(files[form]) == [f"lone {marker} here", "ok"], form
