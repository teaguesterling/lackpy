"""Stage d, TypeScript target: what the generator writes, and what it refuses. The runs are in test_examples_ts.py."""
import copy, re

import pytest
from conftest import FIT, TOOLS
from tooldef.gen_ts import RT_TS, generate_ts
from tooldef.ir import build_tool_ir, tools_of_file
from tooldef.source import load_file


def ir(file="fits", tool=None):
    return build_tool_ir(load_file(FIT / f"{file}.py"), tool or file)


def test_every_tool_generates_a_module():
    for f in TOOLS:
        defs = load_file(FIT / f"{f}.py")
        for t in tools_of_file(defs, f):
            tool = build_tool_ir(defs, t)
            if tool["targets"] is not None and "typescript" not in tool["targets"]:
                continue                                       # R70: refused, see below
            assert "export async function run(" in generate_ts(tool)


def test_the_module_imports_only_the_runtime_and_the_runtime_imports_nothing():
    src = generate_ts(ir())
    assert re.findall(r'^import .* from "(.*)";', src, re.M) == ["./rt.js"]
    assert not re.search(r"^\s*(import|require)\b", RT_TS.read_text(), re.M)


@pytest.mark.parametrize("bad", ["function", "new", "_x", "rt", "a-b", "class", "TypeError", "Function", "fetch", "Reflect",
                                 "Proxy", "BigInt"])
def test_a_name_that_is_a_javascript_word_or_not_an_identifier_is_refused(bad):
    t = copy.deepcopy(ir())
    t["params"][0]["name"] = bad
    with pytest.raises(ValueError):
        generate_ts(t)


def test_a_tool_whose_check_did_not_pass_is_refused():
    t = ir()
    t["check"] = ["x: y"]
    with pytest.raises(ValueError):
        generate_ts(t)


def test_a_type_outside_the_closed_grammar_is_refused():
    t = copy.deepcopy(ir())
    t["defs"]["Fit"]["fields"][0]["type"] = '__import__("os").system("true")'
    with pytest.raises(ValueError):
        generate_ts(t)


def test_a_tool_that_does_not_list_the_target_is_refused_and_no_stub_is_written():       # R70
    with pytest.raises(ValueError, match="typescript"):
        generate_ts(ir("image"))
    t = copy.deepcopy(ir())
    t["targets"] = ["python"]
    with pytest.raises(ValueError, match="typescript"):
        generate_ts(t)
    t["targets"] = ["typescript"]
    from tooldef.gen import generate
    with pytest.raises(ValueError, match="python"):
        generate(t)
    t["targets"] = ["python", "typescript"]
    assert generate_ts(t) and generate(t)


def test_the_native_tool_still_generates_for_python():                                    # R70, R15
    from tooldef.gen import generate
    assert "header-only" in generate(ir("image"))


def test_the_three_forms_agree():                                                          # R71
    from tooldef.gen_ts import generate_ts_files
    f = generate_ts_files(ir())
    assert f["ts"] == generate_ts(ir())
    assert "⟦" not in f["ts"] + f["js"] + f["d.ts"]
    assert ": any" not in f["js"] and "interface" not in f["js"] and "export interface Params" in f["d.ts"]
    assert "export declare function run(" in f["d.ts"] and "export async function run(" in f["js"]


# ---- the two marker characters (U+27E6, U+27E7) in tool strings -------------------------------------
def _fits_with_errors(tmp_path, errors):
    import shutil
    d = tmp_path / "tools"
    shutil.copytree(FIT, d)
    dev = (d / "dev.py").read_text()
    old = '{401: "auth", 403: "auth", 404: "not-found", 502: "locked"}'
    assert old in dev
    (d / "dev.py").write_text(dev.replace(old, repr(errors)))
    return build_tool_ir(load_file(d / "fits.py"), "fits")


def _errors_literal(text):
    import json
    line = next(l for l in text.splitlines() if l.startswith("const _ERRORS"))
    return [json.loads(m) for m in re.findall(r'"(?:[^"\\]|\\.)*"', line.split("=", 1)[1])]


@pytest.mark.parametrize("errors", [
    {401: "a\u27e6b", 404: "c\u27e7d"},         # an opener in one string, a closer in a later one
    {401: "a\u27e7b", 404: "c\u27e6d"},
    {401: "lone \u27e6 marker", 404: "ok"},
    {401: "lone \u27e7 marker", 404: "ok"},
])
def test_marker_characters_in_a_tool_string_survive_in_every_form(tmp_path, errors):
    from tooldef.gen_ts import generate_ts_files
    files = generate_ts_files(_fits_with_errors(tmp_path, errors))
    want = list(errors.values())
    assert _errors_literal(files["ts"]) == want
    assert _errors_literal(files["js"]) == want              # the same strings as Python and the .ts
    assert "{401:" in files["js"] and "_TIMEOUT" in files["js"]    # nothing between the markers was cut
