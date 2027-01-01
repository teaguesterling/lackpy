"""The shell target: hostile data, the failure and refusal rules, the stores, the secret, the requirements check, and the file shape.

A canary file is made by a command that sits inside every hostile value. If the generated shell ever ran a value as code, the canary
would exist. Each test also asserts the result is what the Python run gives, or kind `protocol`.
"""
import json, os, pathlib, re, shutil, stat, subprocess, textwrap

import pytest
from conftest import FIT
from replay import check, load_example, replay
from replay_sh import prepare, result, run_cases, tool_ir
from tooldef.gen import generate, load_module
from tooldef.gen_sh import Refuse, coverage, generate_sh, render_coverage
from tooldef.ir import build_tool_ir
from tooldef.source import load_file
from test_examples_sh import SHELLS

SRC = '''
from tooldef import service, tool, Record, get, post, store, entries
svc = service("svc", bases={"api": "{addr}/api"}, config={"addr": str}, auth=None, timeout=5, errors={404: "not-found"})
class Row(Record):
    name: str
    n: int
class Rows(Record):
    rows: list[Row]
class Info(Record):
    name: str
    count: int
@svc.op
def lookup(key: str, term: str) -> Rows:
    return get("api", f"/lookup/{key}", query={"q": term})
@svc.op
def put_item(item: Row) -> Info:
    return post("api", "/put", json=item)
@svc.op
def counts() -> dict[str, Info]:
    return get("api", "/counts")
saved = store("saved", list[str], default=[])
@tool
def find(key: str, term: str) -> Rows:
    return lookup(key, term)
@tool
def put(item: Row) -> Info:
    return put_item(item)
@tool
def names() -> list[str]:
    return [e.key for e in entries(counts())]
@tool
def keep(text: str) -> list[str]:
    saved.append(text)
    return saved.get()
'''
HOST = "bash"
needs_jq = pytest.mark.skipif(not shutil.which("jq"), reason="needs jq")


@pytest.fixture(scope="module")
def sec(tmp_path_factory):
    d = tmp_path_factory.mktemp("secsrc")
    (d / "secfix.py").write_text(SRC)
    return d


def hostile(canary):
    c = str(canary)
    return ["a b'c\"d", f"$(touch {c})", f"`touch {c}`", f"x;touch {c};y", "line1\nline2", f"a[$(touch {c})]", "%s %n %x", "$HOME ${IFS} * ?",
            f"\\$(touch {c})", "-n", "--", "ünï\U0001F600"]


def ex_of(sec, name, tool, params, replies, **kw):
    return {"name": name, "file": "secfix", "dir": str(sec), "tool": tool, "params": params, "replies": replies, "adapters": {},
            "expect": {}, **kw}


def py_module(sec, tool):
    return load_module(generate(build_tool_ir(load_file(sec / "secfix.py"), tool)))


def run_one(sec, tmp_path, ex, shell=HOST):
    root = tmp_path / "root"
    root.mkdir(parents=True, exist_ok=True)
    assert not isinstance(prepare(ex, root), Refuse)
    run_cases(root, shell.split())
    return result(root, ex)


@needs_jq
@pytest.mark.parametrize("label,cmd", SHELLS, ids=[s[0] for s in SHELLS])
@pytest.mark.parametrize("position", ["path", "query", "record-field", "dict-key", "store-value"])
def test_hostile_value_is_data_in_every_position(sec, tmp_path, label, cmd, position):
    """Shell metacharacters, $(...), backticks and a newline in a path value, a query value, a record field, a dict key and a store value."""
    canary = tmp_path / "canary"
    for v in hostile(canary):
        if position == "path":
            ex = ex_of(sec, f"p", "find", {"key": v, "term": "t"}, [])
            ex["replies"] = []
        elif position == "query":
            ex = ex_of(sec, "q", "find", {"key": "k", "term": v}, [])
        elif position == "record-field":
            ex = ex_of(sec, "r", "put", {"item": {"name": v, "n": 1}}, [{"method": "POST", "path": "/put", "replies": [
                {"status": 200, "body": {"name": v, "count": 2}}]}])
        elif position == "dict-key":
            ex = ex_of(sec, "d", "names", {}, [{"method": "GET", "path": "/counts", "replies": [
                {"status": 200, "body": {v: {"name": "x", "count": 1}}}]}])
        else:
            ex = ex_of(sec, "s", "keep", {"text": v}, [])
        (tmp_path / "root").mkdir(exist_ok=True)
        got = run_one(sec, tmp_path / f"c{abs(hash((position, v)))}", ex, cmd)
        assert not canary.exists(), f"{position}: a value ran as a command: {v!r}"
        if position == "path":
            from urllib.parse import quote
            assert got["log"][0]["path"] == f"/lookup/{quote(v, safe='')}"          # the path value is percent-encoded, as in Python
        elif position == "query":
            assert got["log"][0]["query"] == {"q": v}
        elif position == "record-field":
            assert got["log"][0]["json"] == {"name": v, "n": 1} and got["json"] == {"name": v, "count": 2}
        elif position == "dict-key":
            assert got["json"] == [v]
        else:
            assert got["json"] == [v]


@needs_jq
@pytest.mark.parametrize("label,cmd", SHELLS, ids=[s[0] for s in SHELLS])
def test_an_int_field_that_holds_a_subscript_is_a_protocol_failure(sec, tmp_path, label, cmd):
    canary = tmp_path / "canary"
    for bad in (f"a[$(touch {canary})]", f"$(touch {canary})", "1; touch x", "--1", "1.5", "", "9007199254740992", True, None, [1]):
        ex = ex_of(sec, "i", "put", {"item": {"name": "n", "n": 1}}, [{"method": "POST", "path": "/put", "replies": [
            {"status": 200, "body": {"name": "x", "count": bad}}]}])
        got = run_one(sec, tmp_path / f"i{abs(hash(str(bad)))}", ex, cmd)
        assert not canary.exists()
        assert got["fail"]["kind"] == "protocol", (bad, got)
    # an int parameter from the caller is checked the same way
    ex = ex_of(sec, "j", "put", {"item": {"name": "n", "n": f"a[$(touch {canary})]"}}, [])
    got = run_one(sec, tmp_path / "j", ex, cmd)
    assert not canary.exists() and got["fail"]["kind"] == "protocol"


@needs_jq
@pytest.mark.parametrize("label,cmd", SHELLS, ids=[s[0] for s in SHELLS])
def test_a_string_with_the_field_separator_is_a_protocol_failure(sec, tmp_path, label, cmd):
    for where in ("value", "key"):
        body = {"name": "a\x1fb", "count": 1} if where == "value" else {"name": "a", "count": 1, "x\x1fy": 1}
        ex = ex_of(sec, "u", "put", {"item": {"name": "n", "n": 1}}, [{"method": "POST", "path": "/put", "replies": [{"status": 200, "body": body}]}])
        got = run_one(sec, tmp_path / where, ex, cmd)
        assert got["fail"]["kind"] == "protocol", got


def test_hostile_results_equal_the_python_run(sec, tmp_path):
    """A hostile record field gives the same answer in Python and in the shell."""
    v = f"$(touch {tmp_path}/c) `x` \n;"
    ex = ex_of(sec, "e", "put", {"item": {"name": v, "n": 1}}, [{"method": "POST", "path": "/put", "replies": [{"status": 200, "body": {"name": v, "count": 3}}]}])
    py = replay(ex, py_module(sec, "put"))
    sh = run_one(sec, tmp_path, ex)
    assert py["json"] == sh["json"] and py["log"] == sh["log"]


# ---- the refusals and the coverage table ------------------------------------------------------------------
def irs(names):
    out = []
    for f in sorted(FIT.glob("*.py")):
        if f.stem in ("dev", "llm"):
            continue
        defs = load_file(f)
        out += [(t, build_tool_ir(defs, t)) for t in __import__("tooldef.ir", fromlist=["x"]).tools_of_file(defs, f.stem)]
    return out


def test_a_float_a_missing_shell_target_and_an_adapter_without_a_body_are_refused():
    by = dict(irs(None))
    with pytest.raises(Refuse, match="float"):
        generate_sh(by["ratio"])
    with pytest.raises(Refuse, match="float"):
        generate_sh(by["similarity"])                          # a float in the closure, not in the body
    with pytest.raises(Refuse, match="target 'shell'"):
        generate_sh(by["image"])
    with pytest.raises(Refuse, match="no shell body"):
        generate_sh(by["fits"], adapters=set())
    assert generate_sh(by["fits"], adapters={"is_role", "model_roles"})


def test_the_coverage_table(capsys):
    rows = coverage(irs(None), adapters={"is_role", "model_roles", "device_lock"})
    table = render_coverage(rows)
    print(table)
    names = {r[0]: r[1] for r in rows}
    assert names["fits"] == "generated" and names["ratio"] == "refused" and names["say"] == "refused"
    assert all(r[2] for r in rows if r[1] == "refused")                         # every refusal has a reason


def strip(text):
    return "\n".join(re.sub(r"\s#.*$", "", l) for l in text.splitlines() if not l.lstrip().startswith("#"))


TD_JOIN_PRINTF = '-v TD_R "%s$td_jf" "$@"'


def printf_v_violations(code):
    """`printf -v NAME` assigns to a variable by name, and a name with an array subscript can run a command, so no name may come from data. The only
    `printf` with a `-v` option (in any spelling: `-v NAME`, `-vNAME`, `-v "$1"`, several spaces) is the one line of td_join with the literal name TD_R, once."""
    found = [seg.strip() for seg in re.findall(r"\bprintf\b([^;\n|&]*)", code) if re.search(r"\s-[A-Za-z]*v", " " + seg)]
    bad = [f for f in found if f != TD_JOIN_PRINTF]
    return bad + (["td_join line more than once"] if found.count(TD_JOIN_PRINTF) > 1 else [])


def test_no_generated_file_uses_eval_namerefs_or_associative_arrays():
    rows = [r for r in coverage(irs(None)) if r[3]]
    assert len(rows) >= 15
    for name, _s, _r, text in rows:
        code = strip(text)
        assert not re.search(r"\beval\b", code), name
        assert not re.search(r"\b(local|declare|typeset)\s+-[a-zA-Z]*[nA]", code), name
        assert "${!" not in code, name                                           # no indirect expansion
        assert not printf_v_violations(code), (name, printf_v_violations(code))


@pytest.mark.skipif(not shutil.which("shellcheck"), reason="shellcheck is not installed")
def test_shellcheck_finds_no_error_in_a_generated_file(tmp_path):
    rows = {r[0]: r[3] for r in coverage(irs(None)) if r[3]}
    (tmp_path / "f.sh").write_text(rows["fits"])
    done = subprocess.run(["shellcheck", "-s", "bash", "-S", "error", str(tmp_path / "f.sh")], capture_output=True, text=True)
    assert done.returncode == 0, done.stdout[-3000:]


# ---- the runtime: requirements, secret, stores ----------------------------------------------------------------
@pytest.fixture(scope="module")
def tools_sh(tmp_path_factory):
    d = tmp_path_factory.mktemp("sh")
    for name, ir in irs(None):
        try:
            (d / f"{name}.sh").write_text(generate_sh(ir))
        except Refuse:
            pass
    return d


def sh(tools, name, params="{}", env=None, shell=HOST):
    e = {**os.environ, "TOOLDEF_NO_MAIN": "", **(env or {})}
    return subprocess.run([shell, str(tools / f"{name}.sh"), params], capture_output=True, text=True, env=e, timeout=60)


@needs_jq
def test_the_requirements_check_names_what_is_missing_and_installs_nothing(tools_sh, tmp_path):
    ok = sh(tools_sh, "plus", '{"a":1,"b":2}')
    assert ok.returncode == 0
    mark = tmp_path / "installed"
    r = subprocess.run([shutil.which("bash"), str(tools_sh / "plus.sh"), "--check"], capture_output=True, text=True, env={"PATH": str(tmp_path), "HOME": str(tmp_path)})
    assert r.returncode == 1 and "MISSING  jq" in r.stdout and "install" in r.stdout and "bash" in r.stdout, r
    r2 = subprocess.run([shutil.which("bash"), str(tools_sh / "plus.sh"), '{"a":1,"b":2}'], capture_output=True, text=True, env={"PATH": str(tmp_path), "HOME": str(tmp_path)})
    assert r2.returncode == 127 and "jq is required" in r2.stderr and not mark.exists()


@needs_jq
def test_a_secret_reaches_curl_on_a_descriptor_and_never_in_argv(tools_sh, tmp_path):
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    (bin_ / "curl").write_text(textwrap.dedent(f'''\
        #!/bin/bash
        printf '%s\\n' "$@" >> {tmp_path}/argv
        while [ $# -gt 0 ]; do if [ "$1" = -K ]; then cat "$2" >> {tmp_path}/config; fi; shift; done
        printf '{{}}\\n200'
        '''))
    (bin_ / "curl").chmod(0o755)
    secret = "SEKRET-value-123"
    env = {"PATH": f"{bin_}:{os.environ['PATH']}", "TOOLDEF_CONFIG_addr": "http://svc.invalid", "TOOLDEF_SECRET_key": secret}
    sh(tools_sh, "disk", "{}", env)
    assert (tmp_path / "argv").exists() and secret not in (tmp_path / "argv").read_text()
    assert secret in (tmp_path / "config").read_text()
    # the secret from a file
    (tmp_path / "argv").unlink()
    (tmp_path / "keyfile").write_text("FILE-secret-9")
    sh(tools_sh, "disk", "{}", {**env, "TOOLDEF_SECRET_key": "", "TOOLDEF_SECRET_key_FILE": str(tmp_path / "keyfile")})
    assert "FILE-secret-9" not in (tmp_path / "argv").read_text()


@needs_jq
def test_the_file_binding_modes_atomic_set_and_one_write_append(tools_sh, tmp_path):
    env = {"TOOLDEF_STATE": str(tmp_path / "state")}
    for t in ("one", "two"):
        r = sh(tools_sh, "log_it", json.dumps({"text": t}), env)
        assert r.returncode == 0, r.stderr
    f = tmp_path / "state" / "journal.jsonl"
    assert f.read_text() == '"one"\n"two"\n'                                     # a list store: one JSON value on each line
    assert stat.S_IMODE(f.stat().st_mode) == 0o600 and stat.S_IMODE(f.parent.stat().st_mode) == 0o700
    r = sh(tools_sh, "save_journal", '{"items": ["x", "y z"]}', env)
    assert json.loads(r.stdout)["json"] == 2 and f.read_text() == '"x"\n"y z"\n'
    assert stat.S_IMODE(f.stat().st_mode) == 0o600
    assert [p.name for p in f.parent.iterdir()] == ["journal.jsonl"]            # no temp file is left behind
    assert json.loads(sh(tools_sh, "read_journal", "{}", env).stdout)["json"] == ["x", "y z"]
    assert json.loads(sh(tools_sh, "read_journal", "{}", {"TOOLDEF_STATE": str(tmp_path / "empty")}).stdout)["json"] == []   # no file: the default


@needs_jq
def test_a_store_name_is_checked_and_a_value_survives_the_file_round_trip(sec, tmp_path):
    (tmp_path / "t").mkdir()
    ir = build_tool_ir(load_file(sec / "secfix.py"), "keep")
    (tmp_path / "keep.sh").write_text(generate_sh(ir))
    canary = tmp_path / "canary"
    for v in hostile(canary):
        env = {"TOOLDEF_STATE": str(tmp_path / f"s{abs(hash(v))}")}
        out = json.loads(sh(tmp_path, "keep", json.dumps({"text": v}), env).stdout)
        assert out["json"] == [v]
    assert not canary.exists()


@needs_jq
def test_iso_date_reads_the_clock_with_jq_and_counts_days_in_the_calendar(tmp_path):
    """Rule 14.3.16: iso_date never calls `date`. With no pinned date it is today's local date (as Python's date.today), and days_ago goes back in the calendar."""
    import datetime
    ir = build_tool_ir(load_file(pathlib.Path(FIT) / "dates.py"), "stamp")
    text = generate_sh(ir)
    fn = text.split("td_isodate() {")[1].split("\n}")[0]
    assert not re.search(r"\bdate\b", fn.replace("iso_date", ""))                 # the function names no `date` command
    (tmp_path / "stamp.sh").write_text(text)
    for _ in range(3):                                                             # a retry covers a midnight between the two reads
        before = datetime.date.today()
        out = json.loads(sh(tmp_path, "stamp", '{"days": 40}', {}).stdout)["json"]
        if before == datetime.date.today():
            break
    assert out == (before - datetime.timedelta(days=40)).isoformat()
