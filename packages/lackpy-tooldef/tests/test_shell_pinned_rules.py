"""R110 (low 2): four rules of the shell target that no test pinned (the security screen planted a fault in each and no test failed).
S1 `td_safe` refuses a store name or a `per` that starts with `.` or `_`, or holds `/`. S2 a secret with `"`, `\\` or a newline is `unreachable`, and curl is
not called. S3 `td_isint` refuses an internal minus (`5-3`). S4 a single quote in a literal of a tool file stays text (`sq`). (S5 is a dead branch: see the report.)
Each test below was run against a copy of the code with that one fault planted, and failed."""
import json, os, shutil, stat, subprocess

import pytest
from replay_sh import prepare, result, run_cases
from test_shell_large_values import RT_SH, bash, needs_jq, sub
from test_shell_security import ex_of


@pytest.mark.parametrize("name", ["..", ".x", "_x", "a/b", "", "a b", "x\n"])
def test_s1_a_store_name_or_per_that_is_not_safe_is_refused(tmp_path, name):
    done, out = bash('td_safe "$a"; printf "%s" "$?" > "$OUT"', tmp_path, a=name)
    assert out == "1", (name, out)
    d2 = sub(tmp_path, "s")
    done, out = bash('td_store_path "$a" "" 0; printf "%s|%s" "$?" "$TOOLDEF_FAIL_KIND" > "$OUT"', d2, a=name)
    assert out == "1|store", (name, out)
    d3 = sub(tmp_path, "p")
    done, out = bash('td_per() { TD_PER=$a; }; td_store_path ok x 0; printf "%s|%s" "$?" "$TOOLDEF_FAIL_KIND" > "$OUT"', d3, a=name)
    assert out == "1|store", (name, out)
    d4 = sub(tmp_path, "g")
    done, out = bash('td_safe "$a"; printf "%s" "$?" > "$OUT"', d4, a="a.b-c_d")
    assert out == "0", out


@needs_jq
@pytest.mark.parametrize("secret", ['a"b', "a\\b", "a\nb"])
def test_s2_a_secret_with_a_quote_a_backslash_or_a_newline_is_unreachable_and_curl_is_not_called(tmp_path, secret):
    d = tmp_path / "bin"
    d.mkdir()
    c = d / "curl"
    c.write_text(f'#!/bin/sh\necho called >> "{tmp_path}/curl-called"\nexit 7\n')
    c.chmod(c.stat().st_mode | stat.S_IEXEC)
    done, out = bash('td_base() { TD_BASE=$1; }; td_auth() { TD_SECRET=$a; }; tooldef_http GET http://127.0.0.1:9 /x "" "" 5 | head -1 > "$OUT"', tmp_path,
                     env={"PATH": f"{d}:{os.environ['PATH']}"}, a=secret)
    assert out == "E unreachable\n", out
    assert not (tmp_path / "curl-called").exists()
    d2 = sub(tmp_path, "ok")
    done, out = bash('td_base() { TD_BASE=$1; }; td_auth() { TD_SECRET=plain; }; tooldef_http GET http://127.0.0.1:9 /x "" "" 5 | head -1 > "$OUT"', d2,
                     env={"PATH": f"{d}:{os.environ['PATH']}"})
    assert out == "E unreachable\n" and (tmp_path / "curl-called").exists()          # with a plain secret curl is called (so the test above can tell)


@pytest.mark.parametrize("text", ["5-3", "-5-3", "--5", "5-", "-", "", "1.5", "0x1", "a"])
def test_s3_an_int_text_with_an_internal_minus_is_not_an_int(tmp_path, text):
    done, out = bash('td_isint "$a"; printf "%s" "$?" > "$OUT"', tmp_path, a=text)
    assert out == "1", (text, out)
    d2 = sub(tmp_path, "e")
    if text:
        done, out = bash('td_setting n int 0 1 "$a"; printf "%s|%s" "$?" "$TOOLDEF_FAIL_KIND" > "$OUT"', d2, a=text)
        assert out == "1|protocol", (text, out)
    d3 = sub(tmp_path, "ok")
    done, out = bash('td_isint "$a"; printf "%s" "$?" > "$OUT"', d3, a="-5")
    assert out == "0"


LITERALS = ["it's", "'", "''", "a'b'c", "'; touch CANARY; '", "x'$(touch CANARY)'y", "`touch CANARY`", "$(touch CANARY)", "a\\'b", "\\", "\"'\"", "a b\nc'd", "$HOME ${IFS} * ?",
            "-n", "--", "%s %n", "\u00fc'\U0001F600"]


@needs_jq
def test_s4_a_single_quote_in_a_literal_of_a_tool_file_is_text(tmp_path):
    canary = tmp_path / "CANARY"
    d = tmp_path / "src"
    d.mkdir()
    root = tmp_path / "root"
    root.mkdir()
    exs = []
    for i, lit in enumerate(LITERALS):
        lit = lit.replace("CANARY", str(canary))
        (d / f"lit{i}.py").write_text(f"from tooldef import tool\n@tool\ndef t{i}() -> str:\n    return {lit!r}\n")
        ex = ex_of(d, f"l{i}", f"t{i}", {}, [])
        ex["file"] = f"lit{i}"
        assert hasattr(prepare(ex, root), "name")
        exs.append((lit, ex))
    run_cases(root, ["bash"])
    for lit, ex in exs:
        assert result(root, ex)["json"] == lit, lit
    assert not canary.exists()
