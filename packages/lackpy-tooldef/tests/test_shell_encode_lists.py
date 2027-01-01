"""Writing a list in the shell target (item 9 of the release finish): `td_jstr` needs no `jq` for plain ASCII text, and `td_join` joins the items of a list
once. Each gives what `jq` and Python give, in every shell of TOOLDEF_SHELLS.

1. `td_jstr` of each character from U+0001 to U+007F, of non-ASCII text and of the empty text, equals `jq`'s `tojson`.
2. `td_join` equals Python's `join` for an empty list, one item, empty items, a separator of one and of several characters, and a separator with `&`, `*`, `\\`.
3. `IFS` is the same after `td_join` and after the encoder: set to a word, set to empty, and unset.
"""
import subprocess

import pytest
from test_examples_sh import SHELLS
from test_shell_large_values import needs_jq
from test_shell_list_reader import run


def jq_tojson(text):
    return subprocess.run(["jq", "-Rrs", "tojson"], input=text.encode(), capture_output=True, check=True).stdout.decode().rstrip("\n")


CHARS = {f"u{n:04x}": chr(n) for n in range(1, 128)}
CHARS.update({"non-ascii": "\u00fcn\u00ef\U0001F600\u4e2d", "mixed": "plain \u00fc text", "empty": "", "plain": "hello (a)[b]-c ~`^!#$%&'*+,./:;<=>?@{|}", "newline-end": "a\n"})


@needs_jq
@pytest.mark.parametrize("label,cmd", SHELLS, ids=[s[0] for s in SHELLS])
def test_jstr_equals_tojson(tmp_path, label, cmd):
    for k, v in CHARS.items():
        (tmp_path / k).write_text(v)
    names = " ".join(CHARS)
    script = (f'for k in {names}; do t=$(cat "{tmp_path}/$k"; printf x); t=${{t%x}}; td_jstr "$t" || exit 3; printf "%s" "$TD_J" > "{tmp_path}/out_$k"; done')
    done = run(cmd, script, tmp_path)
    assert done.returncode == 0, done.stderr[:300]
    for k, v in CHARS.items():
        assert (tmp_path / f"out_{k}").read_text() == jq_tojson(v), (label, k)


CASES = [(",", []), (",", ["a"]), (",", ["", ""]), (", ", ["a", "b", "c"]), ("&&", ["x", "", "y"]), ("*", ["a b", "c\nd"]), ("\\", ["p", "q"]), ("--", ["only"])]
SEPS = [",", "\x1f", "%", "\\", "%s", "\\n", "\u00e9", "*", "", "a\\%b", "\n", "'", "%n", "%%", "%*d", "\\x41", "\\0", "\\c", "%(%s)T"]               # the separator goes into a printf format in td_join
LISTS = [[], ["a"], ["", ""], ["a", "b"], ["", "a%b", "\\", "x\ny", "'", "%s", "\u00e9", "*", "%"]]
CASES += [(sep, items) for sep in SEPS for items in LISTS]


@needs_jq
@pytest.mark.parametrize("label,cmd", SHELLS, ids=[s[0] for s in SHELLS])
@pytest.mark.parametrize("ifs", ["word", "empty", "unset"])
def test_join_equals_python_and_keeps_ifs(tmp_path, label, cmd, ifs):
    setup = {"word": "IFS=xyz", "empty": "IFS=", "unset": "unset IFS"}[ifs]
    lines = [setup, 'before=${IFS-UNSET}']
    for i, (sep, items) in enumerate(CASES):
        (tmp_path / f"sep{i}").write_text(sep)
        for j, it in enumerate(items):
            (tmp_path / f"it{i}_{j}").write_text(it)
        args = " ".join(f'"$(cat "{tmp_path}/it{i}_{j}"; printf x)"' for j in range(len(items)))
        lines.append(f'sep=$(cat "{tmp_path}/sep{i}"; printf x); sep=${{sep%x}}; set -- {args}; a=(); for x in "$@"; do a[${{#a[@]}}]=${{x%x}}; done; '
                     f'td_join "$sep" "${{a[@]}}"; printf "%s" "$TD_R" > "{tmp_path}/o{i}"')
    lines.append(f'after=${{IFS-UNSET}}; [ "$before" = "$after" ] && printf same > "{tmp_path}/ifs" || printf "%s|%s" "$before" "$after" > "{tmp_path}/ifs"')
    done = run(cmd, "\n".join(lines), tmp_path)
    assert done.returncode == 0, done.stderr[:300]
    for i, (sep, items) in enumerate(CASES):
        assert (tmp_path / f"o{i}").read_text() == sep.join(items), (label, ifs, i)
    got = (tmp_path / "ifs").read_text()
    assert got == "same" or (ifs == "unset" and got.startswith("UNSET|")), (label, ifs, got)        # unset becomes the default value: the same splitting
