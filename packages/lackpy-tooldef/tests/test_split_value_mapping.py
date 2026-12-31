"""R112: `text.split("")` in a tool's own code fails with kind `value`, and nothing else that is a ValueError changes."""
import json
from types import SimpleNamespace

import pytest
from tooldef import direct, rt


def test_only_the_plain_split_error_is_taken():
    with pytest.raises(ValueError) as e:
        "abc".split("")
    assert rt.empty_separator(e.value)
    assert not rt.empty_separator(ValueError("something else"))
    assert not rt.empty_separator(ValueError("empty separator", 1))
    assert not rt.empty_separator(direct.CheckFailed("p", []))                              # a subclass of ValueError reaches the caller
    assert not rt.empty_separator(json.JSONDecodeError("empty separator", "", 0))           # a JSON decode error keeps its kind


def test_a_value_error_with_the_same_text_from_an_adapter_stays_kind_adapter():
    def bad(*_a):
        raise ValueError("empty separator")
    ctx = rt.Ctx(None, SimpleNamespace(bad=bad), {}, {}, 10)
    with pytest.raises(rt.ToolFail) as e:
        ctx.adapter("bad", ((), False))()
    assert e.value.kind == "adapter"


def test_another_value_error_in_the_tool_body_is_not_hidden(tmp_path):
    p = tmp_path / "t.py"
    p.write_text('from tooldef import tool\n@tool\ndef f(x: str) -> int:\n    return int(x)\n')
    mod = direct.load(p)
    with pytest.raises(ValueError):
        direct.run(mod.f, None, x="abc")
