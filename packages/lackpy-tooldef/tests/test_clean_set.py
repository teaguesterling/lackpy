"""R105: the clean set of untrusted_text is a fixed list of ranges (spec 3.3.2.1), the same in Python and JavaScript.
The list below is written from the spec, apart from the runtime, so a range that drifts in one runtime fails here."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest
from tooldef import rt

RT_JS = Path(rt.__file__).with_name("rt.js")

LIST = [
    (0x0, 0x1F), (0x7F, 0x9F),                                  # controls
    (0x2028, 0x2029),                                           # line and paragraph separators
    (0xD800, 0xDFFF),                                           # surrogates
    (0xE000, 0xF8FF), (0xF0000, 0xFFFFD), (0x100000, 0x10FFFD),  # private use
    (0xFDD0, 0xFDEF), *[(p << 16 | 0xFFFE, p << 16 | 0xFFFF) for p in range(17)],   # the 66 noncharacters
    (0xAD, 0xAD), (0x600, 0x605), (0x61C, 0x61C), (0x6DD, 0x6DD), (0x70F, 0x70F), (0x890, 0x891), (0x8E2, 0x8E2), (0x180E, 0x180E),
    (0x200B, 0x200F), (0x202A, 0x202E), (0x2060, 0x206F), (0xFEFF, 0xFEFF), (0xFFF9, 0xFFFB), (0x110BD, 0x110BD), (0x110CD, 0x110CD),
    (0x13430, 0x1343F), (0x1BCA0, 0x1BCA3), (0x1D173, 0x1D17A), (0xE0001, 0xE0001), (0xE0020, 0xE007F),     # format characters
    (0x34F, 0x34F), (0x115F, 0x1160), (0x3164, 0x3164), (0xFE0F, 0xFE0F),                                   # fillers
]
WANT = sorted(c for a, b in LIST for c in range(a, b + 1))


def runs(cps):
    out, start = [], cps[0]
    for prev, c in zip(cps, cps[1:] + [None]):
        if c != prev + 1:
            out.append([start, prev])
            start = c
    return out


def test_the_python_set_is_the_list_of_the_spec():
    got = [c for c in range(0x110000) if rt._UNSAFE_CHARS.match(chr(c))]
    assert got == WANT


def test_the_javascript_set_is_the_list_of_the_spec(tmp_path):
    node = shutil.which("node")
    if node is None:
        pytest.skip("no node")
    copy = tmp_path / "rt.mjs"          # rt.js is an ES module; a copy named .mjs loads as one wherever the nearest package.json is
    shutil.copy(RT_JS, copy)
    js = ('import {untrustedText} from %s; const out=[]; for (let c=0;c<0x110000;c++){ if (c!==0xfffd && untrustedText(String.fromCodePoint(c))==="\\ufffd") out.push(c); } '
          'console.log(JSON.stringify(out));' % json.dumps(copy.as_uri()))
    # a lone surrogate cannot go through String.fromCodePoint on every engine the same way; it does on node, so it is in the loop above
    done = subprocess.run([node, "--input-type=module", "-e", js], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == WANT


def test_the_list_is_66_noncharacters_and_no_unassigned_code_point():
    assert sum(1 for c in WANT if (c & 0xFFFE) == 0xFFFE or 0xFDD0 <= c <= 0xFDEF) == 66
    assert 0x378 not in WANT and 0xE0080 not in WANT
