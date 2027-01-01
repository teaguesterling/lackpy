"""Every call, in generated shell code, of a helper that can fail is checked: the call is a condition (`if`, `while`, `!`), or `||` or `&&` follows it.

A helper can fail when its body says `return 1` (or 2), `td_hard`, `tooldef_fail`, or calls a helper that can. Without the check a failed helper
(a failed `jq`, a bad index, an address over the limit) leaves the old value in its variable and the tool goes on with it. The test reads the generated
text of every tool file in tests/tools, and of the fixture sources of the shell tests, so that removing the `|| return 1` that gen_sh.py writes after
any one call fails here. (The same call in code that no tool file reaches is not seen: the test lists the helpers each tool used, so that a reader
can see which sites it covered.)
"""
import pathlib, re

import pytest
from test_shell_large_values import RT_SH
from tooldef.gen_sh import Refuse, generate_sh
from tooldef.ir import build_tool_ir, tools_of_file
from tooldef.source import load_file

TOOLS = pathlib.Path(__file__).resolve().parent / "tools"
# called on purpose without a check: they set a failure (the caller returns on the next token), or they end a loop, or they only release
OWN_STATUS = {"tooldef_fail", "td_hard", "td_flag", "td_note", "td_get", "td_close", "td_fail_json", "td_flags_json"}
DEF = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\(\) *\{", re.M)
FAILS = re.compile(r"\breturn [12]\b|\btd_hard\b|\btooldef_fail\b")


def functions(text):
    """name -> body. A function on one line ends there; else the body ends at the next line that is only `}`"""
    out = {}
    for m in DEF.finditer(text):
        end_of_line = text.find("\n", m.end())
        end_of_line = len(text) if end_of_line < 0 else end_of_line
        line = text[m.end(): end_of_line]
        if re.search(r"\}\s*(#.*)?$", line) and line.count("{") <= line.count("}") - 0:
            out[m.group(1)] = line
        else:
            close = re.compile(r"^\}", re.M).search(text, end_of_line)
            out[m.group(1)] = text[m.end(): close.start() if close else len(text)]
    return out


def failing(text):
    fn = functions(text)
    bad = {n for n, b in fn.items() if FAILS.search(b)} - OWN_STATUS
    grew = True
    while grew:
        grew = False
        for n, b in fn.items():
            if n not in bad and n not in OWN_STATUS and any(re.search(rf"(?<![\w$]){re.escape(x)}(?!\w)", b) for x in bad):
                bad.add(n)
                grew = True
    return bad


def statements(code):
    """(statement, text before it on its line) for each statement; `;`, newline, `{`, `}` and `then`/`do`/`else` end one; quotes and $(...) hide them"""
    out, buf, i, depth, q = [], "", 0, 0, None
    while i < len(code):
        c = code[i]
        if q:
            buf += c
            if c == "\\" and q == '"' and i + 1 < len(code):
                buf += code[i + 1]; i += 1
            elif c == q:
                q = None
        elif c in "'\"":
            q = c; buf += c
        elif c == "\\" and i + 1 < len(code):
            buf += code[i:i + 2]; i += 1
        elif c == "$" and code[i:i + 2] == "$(":
            depth += 1; buf += "$("; i += 1
        elif c == ")" and depth:
            depth -= 1; buf += c
        elif depth:
            buf += c
        elif c in ";\n":
            out.append(buf); buf = ""
        elif c == "#" and (not buf or buf[-1] in " \t"):
            while i < len(code) and code[i] != "\n":
                i += 1
            continue
        else:
            buf += c
        i += 1
    out.append(buf)
    return out


def unchecked(code, names):
    """the calls of `names` in code that have no check"""
    bad = []
    sts = statements(code)
    for k, st in enumerate(sts):
        s = st.strip()
        while True:                                             # drop the openers that start a statement but are not the command
            m = re.match(r"(then|do|else|elif|\{|\})\s+", s)
            if not m:
                break
            s = s[m.end():]
        if s.startswith(("if ", "while ", "until ", "! ", "elif ")) or re.match(r"[A-Za-z_]\w*=", s) and "$(cat " not in s:
            continue
        m = re.match(r"([A-Za-z_][A-Za-z0-9_]*)(?!\w)(?!\(\))", s)
        nxt = next((x.strip() for x in sts[k + 1:] if x.strip()), "")
        if re.match(r"[A-Za-z_]\w*=.*\$\(cat ", s) and "||" not in s:                 # a file read that can fail
            bad.append(s[:120])
            continue
        if m and (re.match(r"[A-Za-z_]\w*=\$\?", nxt) or re.match(r"return [12]\b", nxt)):                # the status is kept (`x=$?`) and used after the cleanup
            continue
        last = nxt == "}"        # the last statement of a function: its status is the function's
        if m and m.group(1) in names and "||" not in s and "&&" not in s and not last:
            bad.append(s[:120])
    return bad


EXTRA = """from tooldef import adapter, tool
@adapter(effect="read")
def role_name(name: str) -> str:
    ...
@tool
def who(name: str) -> str:
    return role_name(name)
"""


def all_tools(extra_dir):
    (extra_dir / "extra.py").write_text(EXTRA)
    paths = sorted(TOOLS.glob("*.py")) + [extra_dir / "extra.py"]
    out = []
    for p in paths:
        defs = load_file(p)
        out += [(f"{p.stem}.{t}", build_tool_ir(defs, t)) for t in tools_of_file(defs, p.stem)]
    return out


def generated(extra_dir):
    rt = open(RT_SH).read()
    for name, ir in all_tools(extra_dir):
        try:
            text = generate_sh(ir)
        except Refuse:
            continue
        yield name, rt, text


def test_the_helpers_that_can_fail_are_found():
    rt = open(RT_SH).read()
    names = failing(rt)
    for n in ("td_len", "td_jstr", "td_index", "td_q", "td_strip", "td_split", "td_pad", "td_isodate", "td_jsonint", "td_sumstep", "td_range",
              "td_request", "td_clean", "td_nous", "td_open", "td_isint"):
        assert n in names, n


def test_every_call_of_a_helper_that_can_fail_is_checked(tmp_path):
    seen = set()
    for name, rt, text in generated(tmp_path):
        body = text[text.find(rt) + len(rt):] if rt in text else text
        names = failing(rt + "\n" + body)
        bad = unchecked(body, names)
        assert not bad, (name, bad[:5])
        seen |= {n for n in names if re.search(rf"(?<![\w$]){re.escape(n)}(?!\w)", body)}
    assert len(seen) >= 12, sorted(seen)          # the scan reached the helpers; a scan that sees none proves nothing


def test_the_scan_sees_a_missing_check():
    names = {"td_len"}
    assert unchecked("  td_len \"$a\"; x=$TD_R\n", names)
    assert not unchecked("  td_len \"$a\" || return 1; x=$TD_R\n", names)
    assert not unchecked("  if td_len \"$a\"; then x=1; fi\n", names)
    assert unchecked("  while [ 1 ]; do td_len \"$a\"; done\n", names)
