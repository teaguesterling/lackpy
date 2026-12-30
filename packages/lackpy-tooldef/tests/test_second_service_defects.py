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

HEAD = ("from tooldef import tool, Record, Json, service, get, post, store, Stream\n"
        "svc = service('svc', bases={'a': '{addr}/api'}, config={'addr': str})\n"
        "class Reply(Record):\n    info: Json\n    n: int = 0\n"
        "@svc.op(effect='infer')\ndef ask(text: str) -> Reply:\n    return post('a', '/x', json={'text': text})\n")


def rules(src):
    return {d.rule for d in check(load_source(HEAD + src))}


def test_the_probe_head_is_clean():
    assert rules("@tool\ndef t(text: str) -> int:\n    return ask(text).n\n") == set()


def test_a_store_write_does_not_raise_the_computed_effect():
    src = ("log = store('log', list[str], default=[])\n"
           "@tool(effect='infer')\ndef t(text: str) -> int:\n    log.append(text)\n    return ask(text).n\n")
    assert "effect" not in rules(src)


def test_floor_division_by_zero_is_a_tool_failure_not_a_raw_exception():
    mod = load_module(generate(build_tool_ir(load_source("from tooldef import tool\n@tool\ndef t(a: int, b: int) -> int:\n    return a // b\n"), "t")))
    with pytest.raises(mod.ToolFail) as e:
        mod.run(None, None, a=1, b=0)
    assert e.value.kind == "value"          # R79


@pytest.mark.xfail(strict=True, reason="4.3: logic cannot read inside Json; the checker accepts .attr and [key] on it")
def test_reading_inside_json_is_refused():
    assert rules("@tool\ndef t(text: str) -> int:\n    return ask(text).info.size\n") != set()
    assert rules("@tool\ndef t(text: str) -> int:\n    return ask(text).info['size']\n") != set()


def test_a_union_field_other_than_optional_is_refused():
    assert "field-type" in rules("class Opts(Record):\n    keep_alive: str | int | None = None\n")


def test_a_comprehension_in_element_position_is_refused():
    assert rules("@tool\ndef t(a: list[str]) -> list[list[str]]:\n    return [[x] for x in a]\n") != set()


def test_an_int_product_beyond_2_pow_53_fails_with_kind_value_in_javascript_as_in_python(tmp_path):
    """R80 (D3): the targets agree because the product fails; the example files replay the same in all three runs."""
    node = shutil.which("node")
    if not node:
        pytest.skip("needs node")
    (tmp_path / "rt.js").write_text(RT_JS.read_text())
    (tmp_path / "package.json").write_text('{"type": "module"}')
    (tmp_path / "m.mjs").write_text('import {mul, PyValueError} from "./rt.js"; try { mul(4000000007, 3000000011); console.log("no failure"); }'
                                    ' catch (e) { console.log(e instanceof PyValueError ? "value" : String(e)); }')
    out = subprocess.run([node, str(tmp_path / "m.mjs")], capture_output=True, text=True).stdout.strip()
    assert out == "value"


def test_a_union_of_two_types_is_refused_in_every_place_a_type_is_written():
    assert "field-type" in rules("class A(Record):\n    k: str | int\n")
    assert rules("@svc.op\ndef two(text: str) -> str | int:\n    return post('a', '/x', json={'text': text})\n") != set()
    assert "field-type" not in rules("class B(Record):\n    k: str | None = None\n    j: None | int = None\n")


def test_a_comprehension_as_the_element_of_a_comprehension_is_refused():
    assert rules("@tool\ndef t(a: list[str]) -> int:\n    return len([[y for y in a] for x in a])\n") != set()


def test_a_stream_value_that_the_spec_does_not_name_is_refused():
    head = "class C(Record):\n    n: int = 0\n"
    ok = head + "@svc.op\ndef s(text: str) -> Stream[C]:\n    return post('a', '/x', json={'text': text}, stream=%s)\n"
    assert "op-stream" not in rules(ok % "'sse'")
    for bad in ("'xml'", "'SSE'", "True", "text"):
        assert "op-stream" in rules(ok % bad), bad


def test_stream_on_an_op_whose_return_is_not_a_stream_is_refused():
    """R89."""
    op = "@svc.op\ndef s(text: str) -> %s:\n    return post('a', '/x', json={'text': text}, stream='sse')\n"
    assert "op-stream" in rules(op % "Reply")
    assert "op-stream" not in rules(("class C(Record):\n    n: int = 0\n" + op) % "Stream[C]")
