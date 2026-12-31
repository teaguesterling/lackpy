"""R94 (spec 6.3, 2.12): settings are a record that a tool requires. `class X(Settings)` has fields `Annotated[T, S(name, env=)]` with a
literal default; a tool, helper or scope takes one as a parameter of that class; the surface (the caller of `run`) fills it; a test
may pass a value. `setting(...)` is withdrawn. `describe` lists each settings class and the classes that each tool requires."""
import types

import pytest
from tooldef import direct
from tooldef.check import check
from tooldef.describe import describe
from tooldef.gen import generate, load_module
from tooldef.gen_ts import generate_ts_files
from tooldef.ir import build_tool_ir
from tooldef.source import load_file, load_source

HEAD = '''
from tooldef import tool, fn, scope, adapter, Record, Settings, S, store, service, get
from typing import Annotated
class Tts(Settings):
    voice: Annotated[str, S("tts.voice", env="TTT_VOICE")] = "F1"
    language: Annotated[str, S("tts.language")] = "en"
class Out(Record):
    text: str = ""
'''
USE = '''
@fn
def pick(cfg: Tts) -> str:
    return cfg.voice
@scope
def around(cfg: Tts):
    yield
@tool(effect="read")
def say(text: str, cfg: Tts) -> Out:
    """Speak."""
    with around(cfg):
        return Out(text=pick(cfg) + cfg.language + text)
'''


def rules(src, head=HEAD):
    return sorted({d.rule for d in check(load_source(head + src))})


def test_a_settings_class_and_its_use_are_accepted():
    assert rules(USE) == []


def test_setting_call_is_withdrawn():
    src = 'from tooldef import tool, setting\n@tool\ndef t(v: str = setting("tts.voice", "F1")) -> str:\n    return v\n'
    assert any(d.rule == "setting" and "withdrawn" in d.message for d in check(load_source(src)))


@pytest.mark.parametrize("field", [
    'a: str = "x"',                                                  # no S(...)
    'a: Annotated[str, S("x.a")]',                                   # no default
    'a: Annotated[str, S("x.a")] = len("x")',                        # a default that is not a literal
    'a: Annotated[str, S("")] = "x"',                                # an empty name
    'a: Annotated[str, S(5)] = "x"',                                 # a name that is not a string
    'a: Annotated[str, S("x.a", env="lower")] = "x"',                # env is a plain UPPER_NAME
    'a: Annotated[str, S("x.a", other=1)] = "x"',                    # S takes name and env only
    'a: Annotated[Out, S("x.a")] = None',                            # a data type, not a record
])
def test_a_settings_field_is_refused_when_it_breaks_the_form(field):
    src = HEAD + f"class Bad(Settings):\n    {field}\n"
    assert "setting" in sorted({d.rule for d in check(load_source(src))}), field


def test_two_classes_may_name_a_setting_only_with_the_same_type_and_default():
    same = 'class Two(Settings):\n    v: Annotated[str, S("tts.voice")] = "F1"\n'
    other = 'class Two(Settings):\n    v: Annotated[str, S("tts.voice")] = "M2"\n'
    assert "setting" not in rules(same)
    assert "setting" in rules(other)


@pytest.mark.parametrize("what,src", [
    ("a default", '@tool\ndef t(cfg: Tts = None) -> str:\n    return cfg.voice\n'),
    ("an op", '@s.op\ndef o(cfg: Tts) -> Out:\n    return get("a", "/x")\n'),
    ("a return type", '@fn\ndef f() -> Tts:\n    return Tts()\n'),
    ("a list of it", '@fn\ndef f(c: list[Tts]) -> str:\n    return "x"\n'),
])
def test_a_settings_class_is_only_a_parameter_without_a_default_of_a_tool_helper_or_scope(what, src):
    assert "setting" in rules(src, HEAD + 's = service("s", bases={"a": "http://x"})\n'), what


def test_a_settings_class_is_not_a_record_field_or_a_store_type():
    assert "field-type" in rules('class R(Record):\n    c: Tts\n')
    assert "store" in rules('st = store("k", Tts)\n')


def test_a_tool_does_not_build_a_settings_class():
    assert "setting" in rules('@tool\ndef t() -> str:\n    c = Tts(voice="x")\n    return c.voice\n')


def test_the_closed_top_level_list_holds_settings_and_not_setting():
    from tooldef.toplevel import check_toplevel
    import ast
    ok = ast.parse(HEAD)
    assert check_toplevel(ok) == []
    bad = ast.parse('from tooldef import setting\nv = setting("a", 1)\n')
    assert check_toplevel(bad)
    meth = ast.parse('from tooldef import Settings\nclass X(Settings):\n    def f(self):\n        pass\n')
    assert check_toplevel(meth)


# ---- the runs --------------------------------------------------------------------------------------------------
FILE = HEAD + '''
@tool(effect="read")
def say(text: str, cfg: Tts) -> str:
    """Speak."""
    return cfg.voice + "/" + cfg.language + "/" + text
'''


@pytest.fixture
def path(tmp_path):
    p = tmp_path / "speak.py"
    p.write_text(FILE)
    return p


def test_direct_run_fills_the_class_from_the_surface_and_from_a_passed_value(path):
    m = direct.load(path)
    assert direct.run(m.say, None, text="a")["value"] == "F1/en/a"                          # defaults
    assert direct.run(m.say, None, settings={"tts.voice": "M2"}, text="a")["value"] == "M2/en/a"   # the surface
    assert direct.run(m.say, None, text="a", cfg=m.Tts(voice="Z"))["value"] == "Z/en/a"           # a value
    assert direct.run(m.say, None, text="a", cfg={"voice": "Y"})["value"] == "Y/en/a"             # a plain object


def test_generated_python_fills_the_class_the_same_way(path):
    m = load_module(generate(build_tool_ir(load_file(path), "say")))
    assert m.run(None, text="a")["value"] == "F1/en/a"
    assert m.run(None, settings={"tts.voice": "M2"}, text="a")["value"] == "M2/en/a"
    assert m.run(None, text="a", cfg=m.Tts(voice="Z"))["value"] == "Z/en/a"
    assert m.run(None, text="a", cfg={"voice": "Y"})["value"] == "Y/en/a"


def test_typescript_builds_the_class_from_the_setting_names(path):
    ts = generate_ts_files(build_tool_ir(load_file(path), "say"))
    for form in ("ts", "js"):
        assert '["voice","tts.voice","F1"]' in ts[form].replace(" ", ""), form
        assert "ctx.setting(n, d)" in ts[form], form


def test_describe_lists_each_settings_class_and_what_each_tool_requires(path):
    d = describe(build_tool_ir(load_file(path), "say"))
    assert [p["name"] for p in d["params"]] == ["text"]                  # a settings parameter is not a parameter for the person
    assert d["requires"] == ["Tts"]
    assert d["settings"] == {"Tts": [
        {"field": "voice", "name": "tts.voice", "type": "str", "default": "F1", "env": "TTT_VOICE"},
        {"field": "language", "name": "tts.language", "type": "str", "default": "en", "env": None}]}


def test_annotated_without_s_in_a_settings_field_is_a_checker_problem_not_a_crash():
    """F1: `Annotated[str]` has no S(...). The checker reports it; the loader does not raise AttributeError."""
    src = HEAD + "class Bad(Settings):\n    voice: Annotated[str] = \"F1\"\n" + USE
    diags = check(load_source(src))
    assert [d.message for d in diags if d.rule == "setting"] == ["Bad.voice: a settings field is `name: Annotated[T, S(\"setting.name\", env=\"UPPER_NAME\")] = literal`"], [(d.rule, d.message) for d in diags]
