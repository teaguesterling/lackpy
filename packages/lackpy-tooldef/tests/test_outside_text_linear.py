"""R108 (rules 3.3.2.3, 14.3.22): work on outside text is linear, and outside text reaches `jq` on standard input. `strip` of the JavaScript
runtime and of the shell, on 1 000 000 characters, within 10 s (a linear trim takes milliseconds). The cleaning and the cause text of the shell, on
300 KB: the message is cut to 500 code points and cleaned, as Python gives it, and not empty (the kernel refuses one 128 KB argument)."""
import json
import shutil
import subprocess
import time
from pathlib import Path

import pytest
from tooldef import rt

N = 1_000_000
LIMIT = 10
RT_JS = Path(rt.__file__).with_name("rt.js")
RT_SH = Path(rt.__file__).with_name("rt.sh")
CASES = [("a" + " " * N + "b", "a" + " " * N + "b"), (" " * N + "a", "a"), ("a" + " " * N, "a"), (" " * N, "")]
BIG = "a\x1b" * 150_000                                        # 300 000 characters


def bash(script, *args):
    return subprocess.run(["bash", "-c", script, "_", str(RT_SH), *args], capture_output=True, text=True, timeout=600)


def test_javascript_strip_is_linear(tmp_path):
    node = shutil.which("node")
    if node is None:
        pytest.skip("no node")
    copy = tmp_path / "rt.mjs"
    shutil.copy(RT_JS, copy)
    exprs = ",".join(['"a"+" ".repeat(%d)+"b"' % N, '" ".repeat(%d)+"a"' % N, '"a"+" ".repeat(%d)' % N, '" ".repeat(%d)' % N])
    js = ('import {strip} from %s; const out=[]; for (const t of [%s]) { const s=performance.now(); const r=strip(t); out.push([performance.now()-s, r.length]); } '
          'console.log(JSON.stringify(out));' % (json.dumps(copy.as_uri()), exprs))
    done = subprocess.run([node, "--input-type=module", "-e", js], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    got = json.loads(done.stdout)
    assert [g[1] for g in got] == [len(c[1]) for c in CASES]
    assert all(g[0] < LIMIT * 1000 for g in got), [g[0] for g in got]


def test_shell_strip_is_linear():
    if not shutil.which("jq"):
        pytest.skip("needs jq")
    script = ('. "$1"; sp=$(printf "%*s" ' + str(N) + ' ""); '
              'for t in "a${sp}b" "${sp}a" "a${sp}" "${sp}"; do td_strip "$t"; printf "%s\\n" "${#TD_R}"; done')
    t = time.perf_counter()
    done = bash(script)
    took = time.perf_counter() - t
    assert done.returncode == 0, done.stderr
    assert done.stdout.split("\n")[:4] == [str(len(c[1])) for c in CASES], (done.stdout[:200], done.stderr[:200])
    assert took < LIMIT, took


def test_shell_clean_and_cause_keep_a_300_kb_text_as_python_does():
    if not shutil.which("jq"):
        pytest.skip("needs jq")
    want = rt.untrusted_text(BIG)
    assert len(want) == 500 and want == "a\ufffd" * 250
    done = bash('. "$1"; b=$(printf "a\\033%.0s" $(seq 1 150000)); td_clean "$b"; printf "%s" "$TD_R"; printf "\\n--\\n"; td_cause "$b" dflt; printf "%s" "$TD_R"')
    assert done.returncode == 0, done.stderr
    first, second = done.stdout.split("\n--\n")
    assert first == want and second == want
