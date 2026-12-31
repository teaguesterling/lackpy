"""Display hints (label, unit on a field; columns on a tool), the env hint on a setting, and no regular expressions."""
import json
import pytest
from conftest import FIT, TOOLS
from tooldef.source import load_source, load_file
from tooldef.check import check
from tooldef.ir import build_tool_ir, tools_of_file
from tooldef.describe import describe
from tooldef.gen import generate

HEAD = '''
from typing import Annotated
from tooldef import tool, Record, H, Settings, S, fail
class Row(Record):
    name: Annotated[str, H(label="Name")]
    size: Annotated[int, H(label="Size", unit="bytes")]
    note: str = ""
'''


def src_check(src):
    return sorted({d.rule for d in check(load_source(HEAD + src))})


def rec(name, tool=None):
    return describe(build_tool_ir(load_file(FIT / f"{name}.py"), tool or name))


# ----
def test_columns_must_name_fields_of_the_returned_record():
    assert "hint" not in src_check('@tool(columns=["size", "name"])\ndef t() -> list[Row]:\n    return []\n')
    assert "hint" in src_check('@tool(columns=["size", "nope"])\ndef t() -> list[Row]:\n    return []\n')
    assert "hint" in src_check('@tool(columns="name")\ndef t() -> list[Row]:\n    return []\n')


def test_a_hint_value_is_a_string():
    assert "hint" in src_check('class Bad(Record):\n    x: Annotated[int, H(unit=3)]\n@tool\ndef t() -> Bad:\n    return Bad(x=1)\n')
    assert "hint" in src_check('class Bad(Record):\n    x: Annotated[int, H(color="red")]\n@tool\ndef t() -> Bad:\n    return Bad(x=1)\n')


def test_describe_emits_label_unit_and_columns_for_the_returned_record():
    d = describe(build_tool_ir(load_source(HEAD + '@tool(columns=["size", "name"])\ndef t() -> list[Row]:\n    return []\n'), "t"))
    assert d["display"] == {"columns": ["size", "name"],
                            "fields": {"name": {"label": "Name"}, "size": {"label": "Size", "unit": "bytes"}}}


def test_a_tool_with_no_hints_has_an_empty_display():
    assert rec("fits")["display"] == {"columns": None, "fields": {}}


def test_usage_and_disk_carry_the_fitted_set():
    u = rec("usage")["display"]
    assert u["columns"] == ["model", "requests", "prompt", "completion", "total"]
    assert u["fields"]["total"] == {"label": "Total tokens", "unit": "tokens"}
    assert u["fields"]["model"] == {"label": "Model"}
    d = rec("disk")["display"]
    assert d["columns"] == ["total_bytes", "model_count"]
    assert d["fields"]["total_bytes"] == {"label": "Models total", "unit": "bytes"}


def test_hints_do_not_change_the_generated_python():
    src = generate(build_tool_ir(load_source(HEAD + '@tool(columns=["size"])\ndef t() -> list[Row]:\n    return []\n'), "t"))
    assert "label" not in src and "columns" not in src and "unit" not in src


# ----
def test_env_hint_reaches_ir_and_describe():
    f = next(f for f in rec("load")["settings"]["LoadSettings"] if f["field"] == "wait")
    assert f["name"] == "load.timeout" and f["env"] == "LOAD_TIMEOUT" and f["default"] == 180
    assert next(f for f in rec("say")["settings"]["TtsSettings"] if f["field"] == "voice")["env"] is None


def test_env_hint_must_be_a_plain_name_and_goes_with_a_setting():
    ok = 'class C(Settings):\n    n: Annotated[int, S("a.b", env="A_B")] = 1\n@tool\ndef t(c: C) -> int:\n    return c.n\n'
    assert "setting" not in src_check(ok)
    assert "setting" in src_check(ok.replace('"A_B"', '"a b"'))
    assert "setting" in src_check(ok.replace('"A_B"', "3"))


def test_the_language_has_no_environment_access():
    src = generate(build_tool_ir(load_file(FIT / "load.py"), "load"))
    assert "environ" not in src and "getenv" not in src and "import os" not in src
    for body in ('return getenv("HOME")', 'return os.environ["HOME"]', 'return os.getenv("HOME")'):
        assert src_check(f"@tool\ndef t() -> str:\n    {body}\n"), body       # refused: not a tooldef name, no import


# ----
@pytest.mark.parametrize("body", ['return re.match("a", x) is not None', 'return x.match("a") is not None',
                                  'return len(x.findall("a"))', 'return x.sub("a", "b")'])
def test_no_regular_expression_forms_in_a_tool(body):
    assert src_check(f"@tool\ndef t(x: str) -> int:\n    {body}\n")


def test_no_fitted_tool_uses_a_regular_expression():
    import ast
    for f in TOOLS:
        tree = ast.parse((FIT / f"{f}.py").read_text())
        for n in ast.walk(tree):
            if isinstance(n, (ast.Import, ast.ImportFrom)):
                assert "re" not in [a.name for a in n.names] and getattr(n, "module", "") != "re", f
            if isinstance(n, ast.Attribute):
                assert n.attr not in {"match", "search", "findall", "sub", "fullmatch", "compile"}, (f, n.attr)
