"""R112 and the list reader of the shell runtime: reading the items that `jq` prints takes time in step with their number.

1. A decoded reply with a list of records, 20 000 items in all, and a `split` into 20 000 parts, each give what the direct Python run gives.
2. The time for 20 000 items is compared with the time for 5 000 items. The test asserts a ratio, not seconds: linear work gives 4, quadratic work 16.
"""
import shlex
import subprocess
import time

import pytest
from replay import replay
from test_examples_sh import SHELLS
from test_shell_large_values import RT_SH, needs_jq
from test_shell_security import SRC as SEC_SRC, ex_of, py_module, run_one

SRC = SEC_SRC + '''
@tool
def cut(text: str, sep: str) -> list[str]:
    return text.split(sep)
'''
SMALL, BIG = 5_000, 20_000
RATIO = 8                                      # linear gives 4, quadratic gives 16


@pytest.fixture(scope="module")
def lin(tmp_path_factory):
    d = tmp_path_factory.mktemp("linsrc")
    (d / "secfix.py").write_text(SRC)
    return d


def rows_case(lin, n):
    body = {"rows": [{"name": f"item {i}", "n": i} for i in range(n)]}
    return ex_of(lin, "rows", "find", {"key": "k", "term": "t"}, [{"method": "GET", "path": "/lookup/k", "replies": [{"status": 200, "body": body}]}])


def cut_case(n):
    return {"text": ",".join(f"p{i}" for i in range(n)), "sep": ","}


def timed(lin, tmp_path, ex):
    t = time.perf_counter()
    got = run_one(lin, tmp_path, ex)
    return got, time.perf_counter() - t


@needs_jq
def test_a_list_of_20000_records_gives_the_python_result(lin, tmp_path):
    ex = rows_case(lin, BIG)
    py = replay(ex, py_module(lin, "find"))
    got = run_one(lin, tmp_path, ex)
    assert "fail" not in got, str(got)[:300]
    assert got["json"] == py["json"] and len(got["json"]["rows"]) == BIG


@needs_jq
def test_split_into_20000_parts_gives_the_python_result(lin, tmp_path):
    ex = ex_of(lin, "cut", "cut", cut_case(BIG), [])
    py = replay(ex, py_module(lin, "cut"))
    got = run_one(lin, tmp_path, ex)
    assert "fail" not in got, str(got)[:300]
    assert got["json"] == py["json"] and len(got["json"]) == BIG


SPLIT_SMALL, SPLIT_BIG = 5_000, 60_000         # with the start-up of the shell taken off, linear work gives 12 and quadratic work 144
SPLIT_RATIO = 36                               # when the function kept its arguments, bash 4.3 gave 44.7 and bash 3.2 gave 50.7; with them dropped, 19.5 and 18.8


def split_seconds(cmd, n):
    """td_split alone, with no encoding of the result, in the shell `cmd`: the reading of n items. Bash 3.2 and 4.3 copy the positional
    parameters of a function at each call that it makes, and `$1` of td_split is the whole text, so a loop that calls td_get took time in step with n squared."""
    prelude = 'emulate -R ksh; ' if cmd.rsplit(None, 1)[-1].endswith("zsh") else ""
    script = f'{prelude}. "{RT_SH}"; t=$(printf "p,%.0s" $(seq 1 {n})); td_split "$t" "," || exit 3; [ "${{#TD_L[@]}}" = {n + 1} ] || exit 4'
    t = time.perf_counter()
    done = subprocess.run([*shlex.split(cmd), "-c", script], capture_output=True, text=True, timeout=3000)
    assert done.returncode == 0, (done.returncode, done.stderr[:200])
    return time.perf_counter() - t


@needs_jq
@pytest.mark.parametrize("label,cmd", SHELLS, ids=[s[0] for s in SHELLS])
def test_split_time_grows_in_step_with_the_item_count(label, cmd, capsys):
    t = {n: split_seconds(cmd, n) for n in (1, SPLIT_SMALL, SPLIT_BIG)}            # the run with one item is the start-up of the shell
    small, big = t[SPLIT_SMALL] - t[1], t[SPLIT_BIG] - t[1]
    with capsys.disabled():
        print(f"\n# split in {label}: start-up {t[1]:.2f} s, {SPLIT_SMALL}: {small:.2f} s, {SPLIT_BIG}: {big:.2f} s, ratio {big / max(small, 0.01):.1f}")
    assert big < SPLIT_RATIO * max(small, 0.3), t


WRITE_RATIO = 24                               # linear work gives 12 and quadratic work 144; zsh 5.9 gave about 30 to 38 before `td_join` used one `printf`


def write_seconds(cmd, n):
    """Writing a list as the generated code does: n calls of td_jstr, each item put in an array, then one td_join."""
    prelude = 'emulate -R ksh; ' if cmd.rsplit(None, 1)[-1].endswith("zsh") else ""
    script = (f'{prelude}. "{RT_SH}"; a=(); i=0; while [ $i -lt {n} ]; do td_jstr "p$i" || exit 3; a[${{#a[@]}}]=$TD_J; i=$((i+1)); done; '
              f'td_join , "${{a[@]}}"; [ "${{#a[@]}}" = {n} ] && [ "${{#TD_R}}" -gt {n} ] || exit 4')
    t = time.perf_counter()
    done = subprocess.run([*shlex.split(cmd), "-c", script], capture_output=True, text=True, timeout=3000)
    assert done.returncode == 0, (done.returncode, done.stderr[:200])
    return time.perf_counter() - t


@needs_jq
@pytest.mark.parametrize("label,cmd", SHELLS, ids=[s[0] for s in SHELLS])
def test_write_time_grows_in_step_with_the_item_count(label, cmd, capsys):
    t = {n: write_seconds(cmd, n) for n in (1, SPLIT_SMALL, SPLIT_BIG)}            # the run with one item is the start-up of the shell
    small, big = t[SPLIT_SMALL] - t[1], t[SPLIT_BIG] - t[1]
    with capsys.disabled():
        print(f"\n# write in {label}: start-up {t[1]:.2f} s, {SPLIT_SMALL}: {small:.2f} s, {SPLIT_BIG}: {big:.2f} s, ratio {big / max(small, 0.01):.1f}")
    assert big < WRITE_RATIO * max(small, 0.3), t


@needs_jq
def test_decoder_time_grows_in_step_with_the_item_count(lin, tmp_path, capsys):
    t = {}
    for n in (SMALL, BIG):
        sub = tmp_path / f"n{n}"
        sub.mkdir()
        got, t[n] = timed(lin, sub, rows_case(lin, n))
        assert "fail" not in got, str(got)[:300]
    with capsys.disabled():
        print(f"\n# records: {SMALL}: {t[SMALL]:.2f} s, {BIG}: {t[BIG]:.2f} s, ratio {t[BIG] / t[SMALL]:.1f}")
    assert t[BIG] < RATIO * max(t[SMALL], 0.5), t
