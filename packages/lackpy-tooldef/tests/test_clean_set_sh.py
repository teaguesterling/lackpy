"""R105 (rules 3.3.2.1, 14.3.21): the clean set of the shell runtime is the fixed list of the spec, and the same in every `jq` build.
The expected list is the one of test_clean_set.py. One `jq` call runs the real `clean` of rt.sh over every code point that a `jq` string can
hold (a lone surrogate cannot be held, so U+D800 to U+DFFF are not in the loop). The call took 24 s on an idle host, 61 s under load; the test sets no wall-clock limit. `jq` is the one the test finds; CI runs the test with the
`jq` of each runner."""
import shutil
import subprocess
from pathlib import Path

import pytest
from test_clean_set import WANT
from tooldef import rt

RT_SH = Path(rt.__file__).with_name("rt.sh")
PROGRAM = ('[range(0; 1114112) | select(. < 55296 or . > 57343)] as $all | [range(0; $all | length; 500) as $i | $all[$i:$i + 500] as $c '
           '| ($c | implode | clean | explode) as $o | range(0; $c | length) | select($o[.] == 65533 and $c[.] != 65533) | $c[.]]')


@pytest.fixture(scope="module")
def td_clean():
    done = subprocess.run(["bash", "-c", '. "$1"; printf %s "$TD_CLEAN"', "_", str(RT_SH)], capture_output=True, text=True)
    assert done.returncode == 0 and done.stdout.startswith("def "), done.stderr
    return done.stdout


def test_the_shell_clean_set_is_the_list_of_the_spec(td_clean):
    if not shutil.which("jq"):
        pytest.skip("needs jq")
    done = subprocess.run(["jq", "-nc", td_clean + PROGRAM], capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr
    import json
    got = json.loads(done.stdout)
    assert got == [c for c in WANT if not 0xD800 <= c <= 0xDFFF]


def test_the_shell_filter_uses_no_unicode_class(td_clean):
    assert "\\p{" not in td_clean and "test(" not in td_clean and "match(" not in td_clean
