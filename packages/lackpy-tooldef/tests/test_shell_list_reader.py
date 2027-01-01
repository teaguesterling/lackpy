"""The list reader of the shell runtime (td_open, td_get, td_close) keeps every behaviour of the old td_next, and four hazards of a reader that
holds a file descriptor open:

1. A decoder or `td_split` that runs while another list is open: the outer list goes on from where it stopped.
2. A loop body that reads standard input or runs a program that reads it (`curl` does): the items do not change.
3. A descriptor that the caller already uses is not taken and not closed; with every descriptor of the reader busy, the call fails with kind `value`.
4. An early `return 1` of a decoder leaves no descriptor open.
"""
import shlex, subprocess

import pytest
from test_examples_sh import SHELLS
from test_shell_large_values import RT_SH, US, needs_jq
from test_shell_security import SRC, ex_of
from replay_sh import tool_text

ITEMS = ["back\\slash\\n\\t\\\\", "  lead and trail  ", "end\n\n", "", "\tx\ty\t", "last"]


def run(cmd, script, tmp_path, stdin=None):
    (tmp_path / "s.sh").write_text('[ -z "${ZSH_VERSION:-}" ] || emulate -R ksh\n. "$1"\n' + script)
    done = subprocess.run([*shlex.split(cmd), str(tmp_path / "s.sh"), RT_SH], capture_output=True, text=True, timeout=300, input=stdin)
    return done


def put(tmp_path, name, items, last_separator=True):
    text = US.join(items) + (US if last_separator else "")
    (tmp_path / name).write_text(text)
    return f'TD_O=$(cat "{tmp_path / name}"; printf x); TD_O=${{TD_O%x}}; td_open || exit 9\n'


@pytest.fixture
def decoders(tmp_path):
    (tmp_path / "secfix.py").write_text(SRC)
    text = tool_text(ex_of(tmp_path, "d", "put", {"item": {"name": "n", "n": 1}}, []))
    (tmp_path / "tool.sh").write_text(text)
    return tmp_path / "tool.sh"


@needs_jq
@pytest.mark.parametrize("label,cmd", SHELLS, ids=[s[0] for s in SHELLS])
def test_td_get_reads_awkward_items_and_a_missing_final_separator(tmp_path, label, cmd):
    script = put(tmp_path, "a", ITEMS) + 'n=0; while td_get; do printf "%s" "$TD_ITEM" > "' + str(tmp_path) + '/i$n"; n=$((n+1)); done; td_close; printf "%s" $n > "' + str(tmp_path) + '/count"'
    done = run(cmd, script, tmp_path)
    assert done.returncode == 0, done.stderr[:300]
    # the empty item is read, and the end is the first read that finds nothing: the count is the items before the end
    assert (tmp_path / "count").read_text() == str(len(ITEMS)), label
    for i, x in enumerate(ITEMS):
        assert (tmp_path / f"i{i}").read_text() == x, (label, i)
    script = put(tmp_path, "b", ["p", "q"], last_separator=False) + 'td_get; printf "%s|" "$TD_ITEM" > "' + str(tmp_path) + '/o"; td_get; printf "%s|" "$TD_ITEM" >> "' + str(tmp_path) + '/o"; td_get; printf "rc=%s" $? >> "' + str(tmp_path) + '/o"; td_close'
    done = run(cmd, script, tmp_path)
    assert done.returncode == 0, done.stderr[:300]
    assert (tmp_path / "o").read_text() == "p|q|rc=1", label


@needs_jq
@pytest.mark.parametrize("label,cmd", SHELLS, ids=[s[0] for s in SHELLS])
def test_a_list_that_runs_while_another_is_open(tmp_path, label, cmd):
    script = put(tmp_path, "a", ["one", "two", "three"]) + (
        'td_get; printf "%s," "$TD_ITEM" > "{o}"\n'
        'td_split "x,y,z" "," || exit 5; printf "%s," "${{TD_L[@]}}" >> "{o}"\n'
        'td_get; printf "%s," "$TD_ITEM" >> "{o}"; td_get; printf "%s," "$TD_ITEM" >> "{o}"; td_close; printf "[%s]" "$TD_FDS" >> "{o}"').format(o=tmp_path / "o")
    done = run(cmd, script, tmp_path)
    assert done.returncode == 0, done.stderr[:300]
    assert (tmp_path / "o").read_text() == "one,x,y,z,two,three,[]", label


@needs_jq
@pytest.mark.parametrize("label,cmd", SHELLS, ids=[s[0] for s in SHELLS])
def test_a_loop_body_that_reads_standard_input_or_runs_a_program_that_does(tmp_path, label, cmd):
    stub = tmp_path / "bin"
    stub.mkdir()
    (stub / "curl").write_text('#!/bin/sh\ncat > /dev/null\n')
    (stub / "curl").chmod(0o755)
    script = put(tmp_path, "a", ["a", "b", "c"]) + (
        'PATH="{b}:$PATH"; got=; while td_get; do read -r line; echo x | curl -s -d @- http://none > /dev/null; got="$got$TD_ITEM:$line;"; done; td_close; printf "%s" "$got" > "{o}"').format(b=stub, o=tmp_path / "o")
    done = run(cmd, script, tmp_path, stdin="1\n2\n3\n")
    assert done.returncode == 0, done.stderr[:300]
    assert (tmp_path / "o").read_text() == "a:1;b:2;c:3;", label


@needs_jq
@pytest.mark.parametrize("label,cmd", SHELLS, ids=[s[0] for s in SHELLS])
def test_a_descriptor_the_caller_uses_is_kept(tmp_path, label, cmd):
    script = 'exec 3<<<"mine"\n' + put(tmp_path, "a", ["p", "q"]) + (
              'td_get; a=$TD_ITEM; td_get; b=$TD_ITEM; td_close; read -r mine <&3; printf "%s %s %s fd=%s" "$a" "$b" "$mine" "$TD_FD" > "{o}"').format(o=tmp_path / "o")
    done = run(cmd, script, tmp_path)
    assert done.returncode == 0, done.stderr[:300]
    assert (tmp_path / "o").read_text() == "p q mine fd=", label


@needs_jq
@pytest.mark.parametrize("label,cmd", SHELLS, ids=[s[0] for s in SHELLS])
def test_with_every_descriptor_busy_the_call_fails_with_kind_value(tmp_path, label, cmd):
    script = ('for n in 3 4 5 6 8 9; do case $n in 3) exec 3<<<a;; 4) exec 4<<<b;; 5) exec 5<<<c;; 6) exec 6<<<d;; 8) exec 8<<<e;; 9) exec 9<<<f;; esac; done\n'
              'TD_O=x\ntd_open; printf "rc=%s kind=%s" $? "$TOOLDEF_FAIL_KIND" > "{o}"').format(o=tmp_path / "o")
    done = run(cmd, script, tmp_path)
    assert done.returncode == 0, done.stderr[:300]
    assert (tmp_path / "o").read_text() == "rc=1 kind=value", label


@needs_jq
@pytest.mark.parametrize("label,cmd", SHELLS, ids=[s[0] for s in SHELLS])
def test_one_level_more_than_the_reader_supports_fails_and_the_open_lists_stay_whole(tmp_path, label, cmd):
    """six lists open at once is the most; the seventh call fails with kind value, and each of the six still reads its own items"""
    script = ('n=0; while [ $n -lt 6 ]; do TD_O="a$n$TD_US""b$n$TD_US"; td_open || exit 7; n=$((n+1)); done\n'
              'TD_O=x; td_open; printf "rc=%s kind=%s fds=[%s]\\n" $? "$TOOLDEF_FAIL_KIND" "$TD_FDS" > "{o}"\n'
              'td_split "p,q" ","; printf "split rc=%s\\n" $? >> "{o}"\n'
              'n=5; while [ $n -ge 0 ]; do td_get; a=$TD_ITEM; td_get; printf "%s %s\\n" "$a" "$TD_ITEM" >> "{o}"; td_close; n=$((n-1)); done; printf "[%s]" "$TD_FDS" >> "{o}"').format(o=tmp_path / "o")
    done = run(cmd, script, tmp_path)
    assert done.returncode == 0, done.stderr[:300]
    want = "rc=1 kind=value fds=[ 3 4 5 6 8 9]\nsplit rc=1\n" + "".join(f"a{n} b{n}\n" for n in range(5, -1, -1)) + "[]"
    assert (tmp_path / "o").read_text() == want, label


@needs_jq
@pytest.mark.parametrize("label,cmd", SHELLS, ids=[s[0] for s in SHELLS])
@pytest.mark.parametrize("body", ['{"name":"n","count":"nope"}', '{"name":"n"}', 'not json', '{"name":"n","count":1}'], ids=["bad-int", "missing-field", "not-json", "good"])
def test_a_decoder_leaves_no_descriptor_open_on_any_return(tmp_path, decoders, label, cmd, body):
    (tmp_path / "body").write_text(body)
    script = ('export TOOLDEF_NO_MAIN=1\n. "{t}"\nTD_BODY=$(cat "{b}"); TD_WHERE=reply; td_dec_1; rc=$?\n'
              'if {{ true <&3; }} 2>/dev/null; then open=yes; else open=no; fi\nprintf "rc=%s open=%s fds=[%s]" $rc $open "$TD_FDS" > "{o}"').format(t=decoders, b=tmp_path / "body", o=tmp_path / "o")
    done = run(cmd, script, tmp_path)
    assert done.returncode == 0, done.stderr[:300]
    out = (tmp_path / "o").read_text()
    assert out.endswith("open=no fds=[]"), (label, out)
    assert out.startswith("rc=0" if body.endswith('"count":1}') else "rc=1"), (label, out)


@needs_jq
@pytest.mark.parametrize("label,cmd", SHELLS, ids=[s[0] for s in SHELLS])
def test_a_reader_that_cannot_be_made_fails_and_records_no_descriptor(tmp_path, label, cmd):
    """with no descriptor to spare (ulimit -n 3) the open fails with kind value and records nothing; a shell that stops instead writes nothing"""
    script = '(ulimit -n 3; TD_O=abc; td_open; printf "open=%s kind=%s fds=[%s]" $? "$TOOLDEF_FAIL_KIND" "$TD_FDS" > "{o}") 2>/dev/null'.format(o=tmp_path / "o")
    run(cmd, script, tmp_path)
    out = (tmp_path / "o").read_text() if (tmp_path / "o").exists() else ""
    assert out in ("", "open=1 kind=value fds=[]"), (label, out)


@needs_jq
@pytest.mark.parametrize("label,cmd", SHELLS, ids=[s[0] for s in SHELLS])
def test_a_read_from_a_descriptor_that_is_not_open_gives_an_empty_item_not_the_last_one(tmp_path, label, cmd):
    script = 'TD_FD=7; TD_ITEM=stale; td_get 2>/dev/null; printf "get=%s item=[%s]" $? "$TD_ITEM" > "{o}"'.format(o=tmp_path / "o")
    run(cmd, script, tmp_path)
    assert (tmp_path / "o").read_text() == "get=1 item=[]", label


PAIR_SRC = SRC + '''
class Pair(Record):
    a: str
    b: str
@svc.op
def pair_op() -> Pair:
    return get("api", "/pair")
@tool
def pair() -> Pair:
    return pair_op()
'''


@needs_jq
@pytest.mark.parametrize("label,cmd", SHELLS, ids=[s[0] for s in SHELLS])
@pytest.mark.parametrize("sent", ["ok", "ok,a"], ids=["no-field", "one-field-short"])
def test_a_decoded_reply_that_ends_early_fails_with_kind_value(tmp_path, label, cmd, sent):
    """a `jq` that exits 0 and prints too few items must not leave the missing fields as empty text (14.3.22)"""
    (tmp_path / "secfix.py").write_text(PAIR_SRC)
    (tmp_path / "tool.sh").write_text(tool_text(ex_of(tmp_path, "d", "pair", {}, [])))
    stub = tmp_path / "bin"
    stub.mkdir()
    printed = "".join(f"{x}\\037" for x in sent.split(","))
    (stub / "jq").write_text(f"#!/bin/sh\ncat > /dev/null\nprintf '{printed}'\n")
    (stub / "jq").chmod(0o755)
    script = ('export TOOLDEF_NO_MAIN=1\nPATH="{b}:$PATH"\n. "{t}"\nTD_BODY=\'{{"a":"x","b":"y"}}\'; TD_WHERE=reply; td_dec_1; rc=$?\n'
              'printf "rc=%s kind=%s" $rc "$TOOLDEF_FAIL_KIND" > "{o}"').format(b=stub, t=tmp_path / "tool.sh", o=tmp_path / "o")
    done = run(cmd, script, tmp_path)
    assert done.returncode == 0, done.stderr[:300]
    assert (tmp_path / "o").read_text() == "rc=1 kind=value", (label, sent)
