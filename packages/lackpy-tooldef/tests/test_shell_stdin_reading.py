"""R110 (14.3.22): raw text on standard input. jq 1.7.0 and 1.7.1 break a multibyte character at a read-block edge when they read RAW standard input
(`-R`): 250 000 characters of mixed width came back as 250 111. Measured on the release binaries of jq 1.7.0 and 1.7.1, and on a distribution jq
1.7.1: `-Rs` gave the wrong length in 10 of 12 cases (70 003 characters came back as 70 105), and `--rawfile s /dev/stdin` in none. The runtime reads raw text with `--rawfile s /dev/stdin`; this test proves that on every
jq and shell of TOOLDEF_SHELLS (a character of 2, 3 and 4 bytes, each shifted by 0 to 3 ASCII bytes, over many block edges; the text is compared, not
its length), for the helpers and for the decoder of a JSON reply, which reads standard input too. The second half shows that `td_get` (read -d) reads
items with backslashes, white space, newlines, an empty item and a missing final separator, and that the time grows in step with the length."""
import json, shlex, shutil, subprocess, time

import pytest
from test_examples_sh import SHELLS
from test_shell_large_values import RT_SH, SRC, US, needs_jq
from test_shell_security import ex_of
from replay_sh import prepare, result, run_cases

CHARS = {"2-byte": "\u00fc", "3-byte": "\u4e2d", "4-byte": "\U0001F600"}
CASES = [(f"{name}+{shift}", "a" * shift + ch * (90_000 if len(ch.encode()) < 4 else 70_000)) for name, ch in CHARS.items() for shift in range(4)]


def run_shell(cmd, script, tmp_path, *args):
    (tmp_path / "rt.sh").write_text(open(RT_SH).read())
    (tmp_path / "s.sh").write_text('[ -z "${ZSH_VERSION:-}" ] || emulate -R ksh\n. "$1"\n' + script)
    done = subprocess.run([*shlex.split(cmd), str(tmp_path / "s.sh"), str(tmp_path / "rt.sh"), *args], capture_output=True, text=True, timeout=900)
    assert done.returncode == 0, done.stderr[:300]
    return done


@needs_jq
@pytest.mark.parametrize("label,cmd", SHELLS, ids=[s[0] for s in SHELLS])
def test_raw_text_keeps_every_multibyte_character_over_block_edges(tmp_path, label, cmd):
    for i, (_, text) in enumerate(CASES):
        (tmp_path / f"t{i}").write_text(text)
    script = ('i=0; while [ $i -lt %d ]; do t=$(cat "%s/t$i"; printf x); t=${t%%x}; td_jstr "$t" || exit 3; printf "%%s" "$TD_J" > "%s/j$i"; td_len "$t" || exit 4; '
              'printf "%%s" "$TD_R" > "%s/l$i"; td_split "$t" "a" || exit 5; printf "%%s" "${#TD_L[@]}" > "%s/n$i"; i=$((i+1)); done' % ((len(CASES), str(tmp_path)) + (str(tmp_path),) * 3))
    run_shell(cmd, script, tmp_path)
    for i, (name, text) in enumerate(CASES):
        assert json.loads((tmp_path / f"j{i}").read_text()) == text, (label, name)
        assert (tmp_path / f"l{i}").read_text() == str(len(text)), (label, name)
        assert (tmp_path / f"n{i}").read_text() == str(len(text.split("a"))), (label, name)


@needs_jq
@pytest.mark.parametrize("label,cmd", SHELLS, ids=[s[0] for s in SHELLS])
def test_the_json_decoder_keeps_every_multibyte_character_over_block_edges(tmp_path_factory, label, cmd):
    d = tmp_path_factory.mktemp("rawsrc")
    (d / "secfix.py").write_text(SRC)
    root = tmp_path_factory.mktemp("rawroot")
    exs = []
    for i, (name, text) in enumerate(CASES):
        ex = ex_of(d, f"c{i}", "echo", {"text": text}, [])
        prepare(ex, root)
        exs.append((name, ex))
    run_cases(root, shlex.split(cmd))
    for name, ex in exs:
        assert result(root, ex)["json"] == ex["params"]["text"], (label, name)


# ---- read -d in td_get ---------------------------------------------------------------------------------------------
ITEMS = ["back\\slash\\n\\t\\\\", "  lead and trail  ", "end\n\n", "", "\tx\ty\t", "last"]


@needs_jq
@pytest.mark.parametrize("label,cmd", SHELLS, ids=[s[0] for s in SHELLS])
def test_td_get_reads_awkward_items(tmp_path, label, cmd):
    body = "".join(x + US for x in ITEMS)
    (tmp_path / "in").write_text(body)
    script = ('TD_O=$(cat "%s/in"; printf x); TD_O=${TD_O%%x}; td_open; n=0; while td_get; do printf "%%s" "$TD_ITEM" > "%s/i$n"; n=$((n+1)); done; td_close; printf "%%s" $n > "%s/count"' % ((str(tmp_path),) * 3))
    run_shell(cmd, script, tmp_path)
    assert (tmp_path / "count").read_text() == str(len(ITEMS)), label
    for i, x in enumerate(ITEMS):
        assert (tmp_path / f"i{i}").read_text() == x, (label, i)
    (tmp_path / "in").write_text("p" + US + "q")                       # a missing final separator: the rest is the last item, exact
    script2 = 'TD_O=$(cat "%s/in"; printf x); TD_O=${TD_O%%x}; td_open; td_get; printf "%%s|" "$TD_ITEM" > "%s/o"; td_get; printf "%%s|" "$TD_ITEM" >> "%s/o"; td_close' % ((str(tmp_path),) * 3)
    run_shell(cmd, script2, tmp_path)
    assert (tmp_path / "o").read_text() == "p|q|", label


@needs_jq
@pytest.mark.parametrize("label,cmd", SHELLS, ids=[s[0] for s in SHELLS])
def test_td_get_time_grows_with_the_length(tmp_path, label, cmd, capsys):
    times = {}
    for n in (250_000, 500_000, 1_000_000):
        (tmp_path / "in").write_text("b" * n + US + "zz" + US)
        script = 'TD_O=$(cat "%s/in"; printf x); TD_O=${TD_O%%x}; td_open; td_get; td_get; td_close; [ "$TD_ITEM" = zz ]' % tmp_path
        t = time.perf_counter()
        run_shell(cmd, script, tmp_path)
        times[n] = time.perf_counter() - t
    with capsys.disabled():
        print(f"\n# td_get {label}: " + ", ".join(f"{n}: {t:.2f} s" for n, t in times.items()))
    assert times[1_000_000] < 8 * max(times[250_000], 0.2), times        # linear gives 4, quadratic 16
