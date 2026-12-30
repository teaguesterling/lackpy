"""Defects found while fitting a second service (a local model server with an Ollama-style API, tests/tools/llm.py).

Each test states what the spec says and is marked `xfail(strict=True)`: it fails today, and it turns into an error the day
the defect is fixed, so the marker is then removed. None of these is fixed here (the language is out of scope)."""
import shutil, subprocess

import pytest
from tooldef.check import check
from tooldef.gen import generate, load_module
from tooldef.gen_ts import RT_JS
from tooldef.ir import build_tool_ir
from tooldef.source import load_source

HEAD = ("from tooldef import tool, Record, Json, service, get, post, store\n"
        "svc = service('svc', bases={'a': '{addr}/api'}, config={'addr': str})\n"
        "class Reply(Record):\n    info: Json\n    n: int = 0\n"
        "@svc.op(effect='infer')\ndef ask(text: str) -> Reply:\n    return post('a', '/x', json={'text': text})\n")


def rules(src):
    return {d.rule for d in check(load_source(HEAD + src))}


def test_the_probe_head_is_clean():
    assert rules("@tool\ndef t(text: str) -> int:\n    return ask(text).n\n") == set()


@pytest.mark.xfail(strict=True, reason="6.2.8 and R46: store access is not a device effect; set and append compute as control")
def test_a_store_write_does_not_raise_the_computed_effect():
    src = ("log = store('log', list[str], default=[])\n"
           "@tool(effect='infer')\ndef t(text: str) -> int:\n    log.append(text)\n    return ask(text).n\n")
    assert "effect" not in rules(src)


@pytest.mark.xfail(strict=True, reason="7.2.5 and 8.4.3: a failure of the tool is a ToolFail with a kind; zero division escapes raw")
def test_floor_division_by_zero_is_a_tool_failure_not_a_raw_exception():
    mod = load_module(generate(build_tool_ir(load_source("from tooldef import tool\n@tool\ndef t(a: int, b: int) -> int:\n    return a // b\n"), "t")))
    with pytest.raises(mod.ToolFail):
        mod.run(None, None, a=1, b=0)


@pytest.mark.xfail(strict=True, reason="4.3: logic cannot read inside Json; the checker accepts .attr and [key] on it")
def test_reading_inside_json_is_refused():
    assert rules("@tool\ndef t(text: str) -> int:\n    return ask(text).info.size\n") != set()
    assert rules("@tool\ndef t(text: str) -> int:\n    return ask(text).info['size']\n") != set()


@pytest.mark.xfail(strict=True, reason="4.6: no union other than T | None; a str | int field is accepted, and decoding then fails on the int")
def test_a_union_field_other_than_optional_is_refused():
    assert "field-type" in rules("class Opts(Record):\n    keep_alive: str | int | None = None\n")


@pytest.mark.xfail(strict=True, reason="7.2.17: a comprehension in the element position is refused (no list of lists yet); it is accepted")
def test_a_comprehension_in_element_position_is_refused():
    assert rules("@tool\ndef t(a: list[str]) -> list[list[str]]:\n    return [[x] for x in a]\n") != set()


@pytest.mark.xfail(strict=True, reason="R72 bounds an int from a service to 2**53, but an int product is exact in Python and a double in TypeScript")
def test_an_int_product_beyond_2_pow_53_agrees_between_python_and_javascript(tmp_path):
    node = shutil.which("node")
    if not node:
        pytest.skip("needs node")
    (tmp_path / "rt.js").write_text(RT_JS.read_text())
    (tmp_path / "package.json").write_text('{"type": "module"}')
    (tmp_path / "m.mjs").write_text('import {mul} from "./rt.js"; console.log(String(mul(4000000007, 3000000011)));')
    out = subprocess.run([node, str(tmp_path / "m.mjs")], capture_output=True, text=True).stdout.strip()
    assert out == str(4000000007 * 3000000011)
