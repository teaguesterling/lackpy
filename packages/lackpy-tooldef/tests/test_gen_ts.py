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
            assert "export async function run(" in generate_ts(build_tool_ir(defs, t))


def test_the_module_imports_only_the_runtime_and_the_runtime_imports_nothing():
    src = generate_ts(ir())
    assert re.findall(r'^import .* from "(.*)";', src, re.M) == ["./rt.js"]
    assert not re.search(r"^\s*(import|require)\b", RT_TS.read_text(), re.M)


@pytest.mark.parametrize("bad", ["function", "new", "_x", "rt", "a-b", "class"])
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
