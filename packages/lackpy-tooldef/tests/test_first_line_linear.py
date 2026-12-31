"""R107 round 3: the trim of the first-line cut (rule 3.3.2.2) takes time linear in the text. An end-anchored regex such as /[ws]+$/ is
quadratic on a long run of white space that is followed by another character. Each target runs the cut on two 1 000 000 character
texts: "a" + spaces + "b", and spaces + "a". A linear trim takes milliseconds; the limit of 10 s is far above that, so it does not flake.
The generated and the direct Python runs share `rt.adapter_fail`; JavaScript is the build of TypeScript (test_examples_ts)."""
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
WANT_MID = "adapter n failed: a" + " " * 199          # the interior spaces stay; 200 code points
WANT_LEAD = "adapter n failed: a"


def test_python_first_line_trim_is_linear():
    for text, want in ((f"a{' ' * N}b", WANT_MID), (f"{' ' * N}a", WANT_LEAD)):
        t = time.perf_counter()
        got = rt.adapter_fail("n", [], RuntimeError(text)).message
        assert time.perf_counter() - t < LIMIT
        assert got == want


def test_javascript_first_line_trim_is_linear(tmp_path):
    node = shutil.which("node")
    if node is None:
        pytest.skip("no node")
    copy = tmp_path / "rt.mjs"
    shutil.copy(RT_JS, copy)
    js = ('import {adapterFail} from %s; const out=[]; for (const text of ["a"+" ".repeat(%d)+"b", " ".repeat(%d)+"a"]) '
          '{ const t=performance.now(); const m=adapterFail("n", [], new Error(text)).message; out.push([performance.now()-t, m]); } '
          'console.log(JSON.stringify(out));' % (json.dumps(copy.as_uri()), N, N))
    done = subprocess.run([node, "--input-type=module", "-e", js], capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stderr
    (t1, m1), (t2, m2) = json.loads(done.stdout)
    assert (m1, m2) == (WANT_MID, WANT_LEAD)
    assert t1 < LIMIT * 1000 and t2 < LIMIT * 1000, (t1, t2)


def test_shell_first_line_trim_is_linear():
    if not shutil.which("jq"):
        pytest.skip("needs jq")
    script = ('. "$1"; TOOLDEF_FAIL_MESSAGE=; '
              'run() { adapter__n() { tooldef_fail "" "$S"; }; S=$1; local_s=$SECONDS; td_adapter n "" adapter__n; '
              'printf "%s\\n%s\\n" "$(( SECONDS - local_s ))" "$TOOLDEF_FAIL_MESSAGE"; }; '
              'sp=$(printf "%*s" ' + str(N) + ' ""); run "a${sp}b"; run "${sp}a"')
    t = time.perf_counter()
    done = subprocess.run(["bash", "-c", script, "_", str(RT_SH)], capture_output=True, text=True, timeout=600)
    took = time.perf_counter() - t
    assert done.returncode == 0, done.stderr
    s1, m1, s2, m2 = done.stdout.split("\n")[:4]
    assert (m1, m2) == (WANT_MID, WANT_LEAD), (done.stderr[:300], took)
    assert took < LIMIT, took
