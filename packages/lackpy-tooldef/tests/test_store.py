"""one store kind, store(name, T, default=, per=), with get, set and (on a list type) append.
Check, IR, describe, generated Python and the file binding. every stage defines every name."""
import ast, builtins, json, os
import pytest
from conftest import FIT, TOOLS
from fakesvc import FakeSvc, Clock, adapters, recording_lock
from tooldef.source import load_source, load_file
from tooldef.check import check
from tooldef.ir import build_tool_ir, tools_of_file
from tooldef.describe import describe
from tooldef.gen import generate, load_module
from tooldef.files import FileStore
from tooldef.stages import stage_rows

HEAD = '''
from tooldef import tool, Record, store, fail
saved = store("saved", list[str], default=[])
count = store("count", int, default=0)
class Row(Record):
    n: int
rows = store("rows", list[Row], default=[])
'''


def diags(src):
    return check(load_source(HEAD + src))


def rules(src):
    return sorted({d.rule for d in diags(src)})


def ir_of(src, tool="t"):
    return build_tool_ir(load_source(HEAD + src), tool)


# ---- check ------------------------------------------------------------------------------------
def test_get_set_and_append_are_accepted():
    assert diags('''
@tool
def t() -> int:
    saved.set(saved.get())
    saved.append("x")
    rows.append(Row(n=1))
    count.set(count.get() + 1)
    return count.get()
''') == []


def test_append_on_a_non_list_store_is_refused():
    assert "store" in rules('''
@tool
def t() -> int:
    count.append(1)
    return 1
''')


def test_a_store_has_no_other_calls_and_exact_arguments():
    for bad in ("saved.clear()", "saved.update([])", "saved.get(1)", "saved.set()", "saved.append()"):
        assert rules(f"@tool\ndef t() -> int:\n    {bad}\n    return 1\n"), bad


def test_store_value_type_is_checked_best_effort():
    assert "store" in rules('''
@tool
def t() -> int:
    count.set("x")
    return 1
''')


def test_get_gives_the_stored_type_to_the_checker():
    assert "optional-access" not in rules('''
@tool
def t() -> int:
    return len(saved.get())
''')


def test_a_store_call_in_the_second_coalesce_argument_is_refused_as_an_effect():
    assert "eager-coalesce" in rules('''
from tooldef import coalesce
@tool
def t(a: int | None = None) -> int:
    return coalesce(a, count.get())
''')


# ---- IR: effect is computed --------------------------------------------------------
def test_effect_follows_the_store_ops():
    assert ir_of("@tool\ndef t() -> int:\n    return count.get()\n")["effect"] == "read"
    assert ir_of("@tool\ndef t() -> int:\n    count.set(1)\n    return 1\n")["effect"] == "control"
    assert ir_of("@tool\ndef t() -> int:\n    saved.append('x')\n    return 1\n")["effect"] == "control"


def test_ir_lists_state_and_closure_holds_the_store_and_its_record():
    t = ir_of("@tool\ndef t() -> int:\n    rows.append(Row(n=1))\n    return len(rows.get())\n")
    assert t["state"] == [{"name": "rows", "var": "rows", "type": "list[Row]", "per": None, "best_effort": False, "default": [], "ops": ["append", "get"]}]
    assert t["defs"]["rows"]["kind"] == "store" and t["defs"]["Row"]["kind"] == "record"
    json.dumps(t)


# ---- fitted tools -----------------------------------------------------------------------------
def rec(name, tool=None):
    return describe(build_tool_ir(load_file(FIT / f"{name}.py"), tool or name))


def test_describe_lists_state_for_state_and_load_and_nothing_for_the_rest():
    assert rec("state")["state"] == [{"name": "saved-models", "type": "list[str]", "per": "dev", "best_effort": False, "default": [], "ops": ["get", "set"]}]
    assert rec("load")["state"] == [{"name": "changes", "type": "list[Change]", "per": None, "best_effort": False, "default": [], "ops": ["append"]}]
    assert rec("fits")["state"] == []
    assert rec("state")["effect"] == "control" and rec("load")["effect"] == "control"


def test_fitted_state_and_load_pass_the_check():
    assert check(load_file(FIT / "state.py")) == [] and check(load_file(FIT / "load.py")) == []


def test_no_stage_is_hollow():
    """the fitted store tools pass every stage, and the generated module defines every name it uses."""
    assert [r for r in stage_rows(FIT) if r["tool"] in ("state", "load") and "FAIL" in str(r)] == []
    for f in TOOLS:
        defs = load_file(FIT / f"{f}.py")
        for t in tools_of_file(defs, f):
            src = generate(build_tool_ir(defs, t))
            tree = ast.parse(src)
            bound = set(dir(builtins))
            for n in ast.walk(tree):
                if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
                    bound.add(n.id)
                elif isinstance(n, (ast.FunctionDef, ast.ClassDef)):
                    bound.add(n.name)
                elif isinstance(n, ast.ExceptHandler) and n.name:
                    bound.add(n.name)
                elif isinstance(n, ast.arg):
                    bound.add(n.arg)
                elif isinstance(n, (ast.Import, ast.ImportFrom)):
                    bound |= {(a.asname or a.name).split(".")[0] for a in n.names}
            used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
            assert used - bound == set(), (t, used - bound)


# ---- generated Python against the file binding ------------------------------------------------
def mod(file, tool=None):
    return load_module(generate(build_tool_ir(load_file(FIT / f"{file}.py"), tool or file)))


def routes_for(running_seq, installed="abc"):
    return {("GET", "/models/running"): lambda n, _j: (200, {"running": running_seq[min(n, len(running_seq)) - 1]}),
            ("GET", "/models/"): (200, {"data": [{"model_id": m} for m in installed]}),
            ("POST", "/models/a/stop"): (200, {}), ("POST", "/models/b/start"): (200, {}), ("POST", "/models/c/start"): (200, {})}


class Spy:
    """Wrap a service object; put each request in the same list as the lock events."""
    def __init__(self, inner, events):
        self.inner, self.events = inner, events

    def request(self, **kw):
        self.events.append(("req", kw["method"], kw["path"]))
        return self.inner.request(**kw)


def test_state_save_then_load_round_trips_through_the_store(tmp_path):
    st = FileStore(tmp_path, per={"dev": "kitchen"})
    m = mod("state")
    out = m.run(FakeSvc({("GET", "/models/running"): (200, {"running": ["b", "c"]})}), adapters(), stores=st, action="save")
    assert out["json"]["models"] == ["b", "c"]
    assert st.get("saved-models", "dev", True) == ["b", "c"]
    assert list(tmp_path.rglob("saved-models*")) and "kitchen" in str(next(tmp_path.rglob("saved-models*")))
    events = []
    ad = adapters(device_lock=recording_lock(events))
    seq = [["a"], ["a"], ["b"], ["b", "c"], ["c"]]       # b is evicted once c is up
    clock = Clock()
    out = mod("state").run(Spy(FakeSvc(routes_for(seq)), events), ad, stores=st, clock=clock.now, sleep=clock.sleep, action="load")
    assert out["json"]["unloaded"] == ["a"] and out["json"]["loaded"] == ["b", "c"] and out["json"]["models"] == ["b", "c"]
    assert [f["kind"] for f in out["flags"]] == ["no-room"] and "b" in out["flags"][0]["message"]


def test_state_load_reads_running_and_installed_inside_the_lock(tmp_path):
    """Both reads happen with the device lock held: another caller may change the device before the lock is taken."""
    st = FileStore(tmp_path, per={"dev": "kitchen"})
    st.set("saved-models", "dev", ["b"], True)
    events = []
    clock = Clock()
    seq = [["a"], ["a"], ["b"]]
    mod("state").run(Spy(FakeSvc(routes_for(seq)), events), adapters(device_lock=recording_lock(events)), stores=st,
                     clock=clock.now, sleep=clock.sleep, action="load")
    reqs = [i for i, e in enumerate(events) if isinstance(e, tuple)]
    assert events.index("lock") < reqs[0] and reqs[-1] < events.index("unlock")
    assert ("req", "GET", "/models/running") in events and ("req", "GET", "/models/") in events


def test_state_load_not_installed_stops_nothing_and_releases_the_lock(tmp_path):
    st = FileStore(tmp_path, per={"dev": "kitchen"})
    st.set("saved-models", "dev", ["zzz"], True)
    events = []
    m = mod("state")
    with pytest.raises(m.ToolFail) as e:
        m.run(Spy(FakeSvc(routes_for([["a"]])), events), adapters(device_lock=recording_lock(events)), stores=st, action="load")
    assert e.value.kind == "not-installed"
    assert not [x for x in events if isinstance(x, tuple) and x[1] == "POST"] and events[-1] == "unlock"


def test_state_load_with_an_empty_store_fails_empty_before_the_lock(tmp_path):
    events = []
    m = mod("state")
    with pytest.raises(m.ToolFail) as e:
        m.run(Spy(FakeSvc(routes_for([["a"]])), events), adapters(device_lock=recording_lock(events)),
              stores=FileStore(tmp_path, per={"dev": "kitchen"}), action="load")
    assert e.value.kind == "empty" and "lock" not in events


def test_load_appends_one_change_line_per_load(tmp_path):
    routes = {("GET", "/models/"): (200, {"data": [{"model_id": "new"}]}),
              ("GET", "/models/running"): lambda n, _j: (200, {"running": [] if n < 3 else ["new"]}),
              ("GET", "/models/new/unload_candidate"): (200, {"unload_required": False, "npu_required": 1, "npu_available": 9}),
              ("POST", "/models/new/start"): (200, {})}
    clock = Clock()
    mod("load").run(FakeSvc(routes), adapters(), stores=FileStore(tmp_path), clock=clock.now, sleep=clock.sleep, model="new")
    lines = (tmp_path / "changes.jsonl").read_text().splitlines()
    assert [json.loads(l) for l in lines] == [{"kind": "load", "model": "new"}]


def test_a_tool_with_a_store_and_no_binding_fails_loud():
    m = mod("state")
    with pytest.raises(m.ToolFail) as e:
        m.run(FakeSvc({("GET", "/models/running"): (200, {"running": ["a"]})}), adapters(), action="save")
    assert e.value.kind == "store"


# ---- the file binding: set = temp file then rename; list store = JSON lines, append = one write ---------
def test_value_store_set_writes_a_temp_file_in_the_same_folder_then_renames(tmp_path, monkeypatch):
    st = FileStore(tmp_path)
    st.set("count", None, 3, False)
    assert st.get("count", None, False) == 3 and sorted(p.name for p in tmp_path.iterdir()) == ["count.json"]
    seen = []
    real = os.replace
    monkeypatch.setattr(os, "replace", lambda a, b: (seen.append((os.path.dirname(a), os.path.dirname(b), os.path.exists(a))), real(a, b))[1])
    st.set("count", None, 4, False)
    assert seen == [(str(tmp_path), str(tmp_path), True)]


def test_a_crash_before_the_rename_leaves_the_old_value(tmp_path, monkeypatch):
    st = FileStore(tmp_path)
    st.set("count", None, 3, False)
    monkeypatch.setattr(os, "replace", lambda a, b: (_ for _ in ()).throw(OSError("crash")))
    with pytest.raises(OSError):
        st.set("count", None, 4, False)
    assert json.loads((tmp_path / "count.json").read_text()) == 3


def test_list_store_is_json_lines_and_append_is_one_write_in_append_mode(tmp_path, monkeypatch):
    st = FileStore(tmp_path)
    st.append("ev", None, {"a": 1})
    st.append("ev", None, {"a": 2})
    assert (tmp_path / "ev.jsonl").read_text() == '{"a": 1}\n{"a": 2}\n'
    assert st.get("ev", None, True) == [{"a": 1}, {"a": 2}]
    writes, flags = [], []
    real_open, real_write = os.open, os.write
    monkeypatch.setattr(os, "open", lambda p, f, *a: (flags.append(f), real_open(p, f, *a))[1])
    monkeypatch.setattr(os, "write", lambda fd, b: (writes.append(b), real_write(fd, b))[1])
    st.append("ev", None, {"a": 3})
    assert writes == [b'{"a": 3}\n'] and flags[0] & os.O_APPEND


def test_list_set_rewrites_through_a_temp_file_and_missing_gives_none(tmp_path):
    st = FileStore(tmp_path)
    assert st.get("ev", None, True) is None
    st.set("ev", None, [1, 2], True)
    st.set("ev", None, [3], True)
    assert st.get("ev", None, True) == [3] and sorted(p.name for p in tmp_path.iterdir()) == ["ev.jsonl"]


def test_unsafe_names_and_a_missing_per_value_are_refused(tmp_path):
    from tooldef.rt import StoreError as ToolFail
    st = FileStore(tmp_path, per={"dev": "kitchen"})
    for bad in ("../x", "a/b", "_x", "", ".", "a\nb"):
        with pytest.raises(ToolFail):
            st.get(bad, None, False)
    with pytest.raises(ToolFail):
        st.get("ok", "other-service", False)
    with pytest.raises(ToolFail):
        FileStore(tmp_path, per={"dev": "a/b"}).get("ok", "dev", False)


# ---- the type text is pasted into generated code, so it has a closed grammar ---------------------
EVIL = 'from tooldef import tool, store\nx = store("x", __import__("os").system("true"), default=0)\n@tool\ndef t() -> int:\n    return x.get()\n'


def test_a_store_type_outside_the_closed_grammar_is_refused_by_the_check():
    assert "store" in {d.rule for d in check(load_source(EVIL))}


def test_the_generator_refuses_an_unsafe_type_even_if_the_check_was_skipped():
    with pytest.raises(ValueError):
        generate(build_tool_ir(load_source(EVIL), "t"))


def test_stage_rows_do_not_load_a_module_whose_check_failed(tmp_path):
    (tmp_path / "evil.py").write_text(EVIL)
    import tooldef.stages as st
    st.TEN = ["evil"]
    try:
        rows = st.stage_rows(tmp_path)
    finally:
        st.TEN = "fits disk usage rerank load say ask asr state image".split()
    assert rows[0]["check"].startswith("FAIL") and rows[0]["gen"].startswith("skipped")
