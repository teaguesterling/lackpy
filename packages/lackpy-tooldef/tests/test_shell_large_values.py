"""R109, R110 (rules 14.3.9, 14.3.22): a tool's value reaches `jq` on standard input, never as an argument, and a helper never hides the status
of a program that it ran. The kernel refuses one argument over 128 KB, so a 200 000-character value is the case that matters.

1. Each helper, called with a large value, gives what the direct Python run gives (not a failure, not an empty value).
2. Each helper, with a `jq` that fails in three ways (a non-zero exit, exit 0 with no output, killed by a signal), fails with kind `value`.
3. The same two checks through generated tool files, also inside a comprehension and inside `attempt`.
4. A string with the field separator U+001F fails with `protocol`, also from a setting.
"""
import json, os, shutil, stat, subprocess, textwrap
from urllib.parse import quote

import pytest
from replay import replay
from test_shell_security import ex_of, py_module, run_one
from tooldef import rt

RT_SH = os.environ.get("TOOLDEF_TEST_RT_SH") or rt.__file__.replace("rt.py", "rt.sh")      # the override lets a test run against an older rt.sh, to show it red
needs_jq = pytest.mark.skipif(not shutil.which("jq"), reason="needs jq")
US = "\x1f"
BIG = 200_000
VALUES = {
    "200k": "a" * BIG,
    "1M": "b" * 1_000_000,
    "non-ascii": "\u00fcn\u00ef\U0001F600\u4e2d" * 50_000,
    "trailing-newline": "x" * BIG + "\n",
    "short": "plain text",
    "empty": "",
}
MODES = ["fail", "empty", "kill"]


def bash(body, tmp_path, env=None, **vals):
    """run `body` after sourcing rt.sh; each value is a file read into $a, $b (a trailing newline kept). Returns (rc, out text, the variables printed)."""
    load = ""
    for k, v in vals.items():
        (tmp_path / k).write_text(v)
        load += f'{k}=$(cat "{tmp_path / k}"; printf x); {k}=${{{k}%x}}\n'
    script = f'OUT="{tmp_path}/out"\n. "{RT_SH}"\n{load}{body}\nprintf "%s" "$?" > "{tmp_path}/rc"\n'
    done = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=600, env={**os.environ, **(env or {})})
    out = (tmp_path / "out").read_text() if (tmp_path / "out").exists() else None
    return done, out


def sub(d, name):
    (d / name).mkdir(exist_ok=True)
    return d / name


def stub(tmp_path, mode):
    """a `jq` that fails in one of three ways, put first in PATH"""
    d = tmp_path / "stubbin"
    d.mkdir(exist_ok=True)
    body = {"fail": "echo 'jq: error' >&2; exit 1", "empty": "exit 0", "kill": "kill -9 $$"}[mode]
    p = d / "jq"
    p.write_text("#!/bin/sh\n" + body + "\n")
    p.chmod(p.stat().st_mode | stat.S_IEXEC)
    return {"PATH": f"{d}:{os.environ['PATH']}"}


# ---- 1. a large value gives the Python result --------------------------------------------------------------------
@needs_jq
@pytest.mark.parametrize("name", VALUES)
def test_len_of_a_large_text_is_its_length(tmp_path, name):
    v = VALUES[name]
    done, out = bash(f'td_len "$a"; printf "%s" "$TD_R" > "$OUT"', tmp_path, a=v)
    assert out == str(len(v)), (done.stderr[:200], out)


@needs_jq
@pytest.mark.parametrize("name", VALUES)
def test_jstr_and_q_of_a_large_text(tmp_path, name):
    v = VALUES[name]
    done, out = bash(f'td_jstr "$a"; printf "%s" "$TD_J" > "$OUT"', tmp_path, a=v)
    assert out is not None and json.loads(out) == v, done.stderr[:200]
    done, out = bash(f'td_q "$a"; printf "%s" "$TD_Q" > "$OUT"', sub(tmp_path, "q"), a=v)
    assert out == quote(v, safe=""), done.stderr[:200]


@needs_jq
@pytest.mark.parametrize("text,sep", [("a" * BIG + "," + "b" * BIG, ","), ("x" + "s" * BIG + "y" + "s" * BIG + "z", "s" * BIG), ("p,q,,r", ","),
                                       ("\u00fc,\u00ef" * 3, ","), ("a" * 1_000_000, ","), ("end\n,\n", ","), ("", ","), ("abc", "abc")],
                         ids=["200k-text", "200k-sep", "small", "non-ascii", "1M-text", "newlines", "empty", "whole"])
def test_split_of_a_large_text_or_separator_is_as_python(tmp_path, text, sep):
    done, out = bash(f'td_split "$a" "$b"; for i in "${{TD_L[@]}}"; do printf "%s" "$i" | wc -c; done > "$OUT"', tmp_path, a=text, b=sep)
    want = [len(x.encode()) for x in text.split(sep)]
    assert out is not None and [int(x) for x in out.split()] == want, done.stderr[:200]


@needs_jq
@pytest.mark.parametrize("name", ["200k", "1M", "non-ascii", "short", "empty"])
def test_pad_and_fail_json_and_flags_json_of_a_large_text(tmp_path, name):
    v = VALUES[name]
    done, out = bash(f'td_pad "$a" 5; printf "%s" "$TD_R" > "$OUT"', tmp_path, a=v)
    assert out == v.zfill(5) or (v.startswith("-") and out is not None), (done.stderr[:200], (out or "")[:50])
    sub_ = sub(tmp_path, "f")
    done, out = bash(f'TOOLDEF_FAIL_KIND=bad; TOOLDEF_FAIL_MESSAGE=$a; td_fail_json; printf "%s" "$TD_J" > "$OUT"', sub_, a=v)
    assert out is not None and json.loads(out) == {"fail": {"kind": "bad", "message": v}}, done.stderr[:200]
    sub_ = sub(tmp_path, "g")
    done, out = bash(f'TD_FK=(k); TD_FM=("$a"); TD_NOTES=("$a"); td_flags_json; printf "%s" "$TD_J" > "$OUT"', sub_, a=v)
    assert out is not None and json.loads(out) == {"flags": [{"kind": "k", "message": v}], "notes": [v]}, done.stderr[:200]


@needs_jq
def test_many_notes_together_pass_the_argument_limit(tmp_path):
    note = "n" * 500
    done, out = bash(f'TD_FK=(); TD_FM=(); TD_NOTES=(); for i in $(seq 1 600); do TD_NOTES[$((i-1))]="$a$i"; done; td_flags_json; printf "%s" "$TD_J" > "$OUT"', tmp_path, a=note)
    assert out is not None and json.loads(out)["notes"] == [note + str(i) for i in range(1, 601)], done.stderr[:200]
    done, out = bash(f'TD_FK=(); TD_FM=(); TD_NOTES=(); for i in $(seq 1 600); do TD_FK[$((i-1))]=k$i; TD_FM[$((i-1))]="$a"; done; td_flags_json; printf "%s" "$TD_J" > "$OUT"', sub(tmp_path, "m"), a=note)
    assert out is not None and len(json.loads(out)["flags"]) == 600, done.stderr[:200]


# ---- 2. a jq that fails: kind value, never an empty or zero value --------------------------------------------------
CALLS = {
    "td_len": 'td_len "$a"', "td_jstr": 'td_jstr "$a"', "td_q": 'td_q "$a"', "td_split": 'td_split "$a" ","', "td_pad": 'td_pad "$a" 5',
    "td_strip": 'td_strip "$a"', "td_first": 'td_first "$a"', "td_clean": 'td_clean "$a"', "td_jsonint": "td_jsonint 5",
    "td_setting_json": "td_setting s str '\"d\"' '' ''", "td_isodate": "td_isodate 3", "td_bodyrange": "td_bodyrange '{\"a\":1}'",
    "td_errtext_key": "TD_BODY='{\"k\":\"v\"}'; td_errtext_key k",
}


@needs_jq
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("helper", CALLS)
def test_a_helper_whose_jq_fails_fails_with_kind_value(tmp_path, helper, mode):
    body = f'{CALLS[helper]}; rc=$?; printf "%s|%s|%s" "$rc" "$TOOLDEF_FAIL_KIND" "$TD_HARD" > "$OUT"'
    if helper == "td_isodate":
        body = "tooldef_today() { echo 2026-01-05; }; " + body
    text = 'te"xt' if helper == "td_jstr" else "text"       # plain ASCII text has its JSON string with no jq; a double quote sends it to jq
    done, out = bash(body, tmp_path, env=stub(tmp_path, mode), a=text)
    assert out is not None and out.split("|")[0] != "0" and out.split("|")[1] == "value", (helper, mode, out, done.stderr[:200])


@needs_jq
@pytest.mark.parametrize("mode", MODES)
def test_fail_json_and_flags_json_with_a_failing_jq(tmp_path, mode):
    env = stub(tmp_path, mode)
    done, out = bash(f'TOOLDEF_FAIL_KIND=bad; TOOLDEF_FAIL_MESSAGE=m; td_fail_json; printf "%s" "$TD_J" > "$OUT"', tmp_path, env=env)
    assert out is not None and json.loads(out)["fail"]["kind"] == "value", (out, done.stderr[:200])       # a fail JSON, still
    sub_ = sub(tmp_path, "g")
    done, out = bash(f'TD_NOTES=(x); td_flags_json; printf "%s|%s|%s" "$?" "$TOOLDEF_FAIL_KIND" "$TD_J" > "$OUT"', sub_, env=env)
    assert out is not None and out.startswith("1|value|"), (mode, out, done.stderr[:200])


# ---- 4. U+001F in a setting --------------------------------------------------------------------------------------
@needs_jq
def test_a_setting_with_the_field_separator_fails_protocol(tmp_path):
    done, out = bash(f'td_setting v str \'"d"\' 1 "$a"; printf "%s|%s" "$?" "$TOOLDEF_FAIL_KIND" > "$OUT"', tmp_path, a="x" + US + "y")      # env=
    assert out == "1|protocol", (out, done.stderr[:200])
    sub_ = sub(tmp_path, "j")
    s = json.dumps({"v": "x" + US + "y"})
    done, out = bash(f'td_setting v str \'"d"\' "" ""; printf "%s|%s" "$?" "$TOOLDEF_FAIL_KIND" > "$OUT"', sub_, env={"TOOLDEF_SETTINGS": s})       # TOOLDEF_SETTINGS
    assert out == "1|protocol", (out, done.stderr[:200])
    sub_ = sub(tmp_path, "k")
    done, out = bash(f'td_setting v str \'"d"\' "" ""; printf "%s|%s|%s" "$?" "$TOOLDEF_FAIL_KIND" "$TD_R" > "$OUT"', sub_, env={"TOOLDEF_SETTINGS": json.dumps({"v": "ok"})})
    assert out == "0||ok", out
    sub_ = sub(tmp_path, "m")
    done, out = bash(f'td_setting v str \'"d"\' "" ""; printf "%s|%s" "$?" "$TOOLDEF_FAIL_KIND" > "$OUT"', sub_, env={"TOOLDEF_SETTINGS": "{not json"})
    assert out == "1|protocol", out


@needs_jq
def test_split_of_a_text_or_separator_with_the_field_separator_fails_protocol(tmp_path):
    for a, b in (("a" + US + "b,c", ","), ("a,b", "," + US)):
        d_ = sub(tmp_path, str(abs(hash((a, b)))))
        done, out = bash(f'td_split "$a" "$b"; printf "%s|%s" "$?" "$TOOLDEF_FAIL_KIND" > "$OUT"', d_, a=a, b=b)
        assert out == "1|protocol", (a, out, done.stderr[:200])


# ---- 3. through generated tool files ------------------------------------------------------------------------------
SRC = '''
from tooldef import tool, fn, adapter, attempt, fail, flag, note, pad, store
@adapter(effect="read", errors=set())
def shout(text: str) -> str:
    ...
@adapter(effect="read", errors=set())
def shouts(text: str) -> list[str]:
    ...
saved = store("saved", list[str], default=[])
@tool
def viaad(text: str) -> str:
    return shout(text)
@tool
def viaads(text: str) -> list[str]:
    return shouts(text)
@tool
def stored() -> list[str]:
    return saved.get()
@fn
def inner(text: str) -> int:
    return len(text)
@tool
def n(text: str) -> int:
    return len(text)
@tool
def echo(text: str) -> str:
    return text
@tool
def cut(text: str, sep: str) -> list[str]:
    return text.split(sep)
@tool
def zero(text: str) -> str:
    return pad(text, 4)
@tool
def stripped(text: str) -> str:
    return text.strip()
@tool
def guard(text: str) -> str:
    if len(text) > 100000:
        fail("too-long", "the text is too long")
    return "ok"
@tool
def failing(text: str) -> str:
    fail("bad", text)
    return "x"
@tool
def noted(text: str) -> str:
    note(text)
    flag("w", text)
    return "x"
@tool
def each(items: list[str]) -> list[int]:
    return [len(x) for x in items]
@tool
def tried(text: str) -> int:
    r = attempt(inner, text)
    if r.failed:
        return -1
    return r.value
'''


@pytest.fixture(scope="module")
def lv(tmp_path_factory):
    d = tmp_path_factory.mktemp("lvsrc")
    (d / "secfix.py").write_text(SRC)
    return d


def same_as_python(lv, tmp_path, tool, params):
    ex = ex_of(lv, tool, tool, params, [])
    py = replay(ex, py_module(lv, tool))
    got = run_one(lv, tmp_path, ex)
    for k in ("json", "flags", "notes"):
        assert got.get(k) == py.get(k), (tool, k, str(got.get(k))[:100], str(py.get(k))[:100])
    if "fail" in py:
        assert got["fail"]["kind"] == py["fail"]["kind"] and got["fail"]["message"] == py["fail"]["message"], (str(got)[:200], str(py)[:200])
    else:
        assert "fail" not in got, str(got)[:300]


@needs_jq
@pytest.mark.parametrize("name", ["200k", "1M", "non-ascii", "trailing-newline", "empty"])
@pytest.mark.parametrize("tool", ["n", "echo", "stripped", "guard", "failing", "noted", "zero"])
def test_a_tool_with_a_large_text_gives_the_python_result(lv, tmp_path, tool, name):
    same_as_python(lv, tmp_path, tool, {"text": VALUES[name]})


@needs_jq
@pytest.mark.parametrize("params", [{"text": "a" * BIG + "," + "b" * BIG, "sep": ","}, {"text": "x" + "s" * BIG + "y", "sep": "s" * BIG}, {"text": "", "sep": ","}])
def test_split_through_a_tool_gives_the_python_result(lv, tmp_path, params):
    same_as_python(lv, tmp_path, "cut", params)


@needs_jq
def test_a_comprehension_and_attempt_over_large_texts_give_the_python_result(lv, tmp_path):
    same_as_python(lv, tmp_path, "each", {"items": ["a" * BIG, "b" * 1_000_000, ""]})
    same_as_python(lv, tmp_path / "t", "tried", {"text": "a" * BIG})


@needs_jq
def test_a_length_guard_refuses_a_200000_character_value(lv, tmp_path):
    got = run_one(lv, tmp_path, ex_of(lv, "g", "guard", {"text": "a" * BIG}, []))
    assert got["fail"]["kind"] == "too-long", str(got)[:200]
    got = run_one(lv, tmp_path / "s", ex_of(lv, "g2", "guard", {"text": "a" * 100_000}, []))
    assert got.get("json") == "ok", str(got)[:200]


# a stub that fails every jq call whose program holds TD_JQ_FAIL_MATCH, except the decoder of the parameters
STUB_SH = r'''#!/bin/sh
case "$*" in *"the reply is not one JSON value"*) exec __REAL__ "$@" ;; esac
case "$*" in *"$TD_JQ_FAIL_MATCH"*)
  case "$TD_JQ_FAIL_MODE" in fail) echo "jq: error" >&2; exit 1 ;; empty) exit 0 ;; kill) kill -9 $$ ;; esac ;;
esac
exec __REAL__ "$@"
'''


def run_failing(lv, tmp_path, tool, params, match, mode):
    d = tmp_path / "stubbin"
    d.mkdir(parents=True, exist_ok=True)
    p = d / "jq"
    p.write_text(STUB_SH.replace("__REAL__", shutil.which("jq")))
    p.chmod(0o755)
    ex = ex_of(lv, tool, tool, params, [], env={"PATH": f"{d}:{os.environ['PATH']}", "TD_JQ_FAIL_MATCH": match, "TD_JQ_FAIL_MODE": mode})
    return run_one(lv, tmp_path, ex)


# the marker of the program of each helper: a word that only that helper's program holds
FAILING = [("n", {"text": "abc"}, "length"), ("echo", {"text": "abc"}, "tojson"), ("cut", {"text": "a,b", "sep": ","}, "split"),
           ("zero", {"text": "5"}, "startswith"), ("stripped", {"text": " a "}, "explode"), ("failing", {"text": "abc"}, "tojson"),
           ("each", {"items": ["a", "bb"]}, "length"), ("tried", {"text": "abc"}, "length")]


@needs_jq
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("tool,params,match", FAILING, ids=[f[0] for f in FAILING])
def test_a_generated_tool_whose_jq_fails_ends_with_a_fail_value_and_no_result(lv, tmp_path, tool, params, match, mode):
    got = run_failing(lv, tmp_path, tool, params, match, mode)
    assert got.get("fail", {}).get("kind") == "value" and "json" not in got, (tool, mode, str(got)[:300])
    assert (tmp_path / "root" / tool / "rc").read_text().strip() != "0"


# ---- 4 (continued). an adapter result and a stored value with U+001F ----------------------------------------------------
@needs_jq
def test_an_adapter_result_or_a_stored_value_with_the_field_separator_fails_protocol(lv, tmp_path):
    ex = ex_of(lv, "ad", "viaad", {"text": "x"}, [], adapters={"shout": {"returns": "a" + US + "b"}})
    assert run_one(lv, tmp_path / "a", ex)["fail"]["kind"] == "protocol"
    ex = ex_of(lv, "ads", "viaads", {"text": "x"}, [], adapters={"shouts": {"returns": ["ok", "a" + US + "b"]}})
    assert run_one(lv, tmp_path / "b", ex)["fail"]["kind"] == "protocol"
    ex = ex_of(lv, "st", "stored", {}, [], store_before={"saved": ["a" + US + "b"]})
    assert run_one(lv, tmp_path / "c", ex)["fail"]["kind"] == "protocol"
    ex = ex_of(lv, "ok", "viaad", {"text": "x"}, [], adapters={"shout": {"returns": "fine"}})
    assert run_one(lv, tmp_path / "d", ex)["json"] == "fine"                                 # the same tool, without U+001F, runs


# ---- 6. curl: an address over 128 KB is unreachable ---------------------------------------------------------------------
@needs_jq
@pytest.mark.skipif(not shutil.which("curl"), reason="needs curl")
def test_a_request_path_over_128_kb_is_unreachable(tmp_path):
    for n in (200_000, 20):
        done, out = bash(f'td_base() {{ TD_BASE=$1; }}; td_auth() {{ TD_SECRET=; }}; tooldef_http GET http://127.0.0.1:9 "/$a" "" "" 5 | head -1 > "$OUT"', sub(tmp_path, str(n)), a="p" * n)
        assert out == "E unreachable\n", (n, out, done.stderr[:200])      # a closed local port: the short path is unreachable too; the long one is not a crash or a success
