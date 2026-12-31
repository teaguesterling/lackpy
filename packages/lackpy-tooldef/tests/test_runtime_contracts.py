"""The runtime contracts of the store and the checker: the reserved error kinds, `best_effort` on a list store, an opaque Json,
no lock field in describe, the lock adapter's runtime root, and where the checker rule set lives."""
import fcntl
import pytest
from conftest import FIT, TOOLS
from fakesvc import FakeSvc, adapters
from tooldef import check as check_mod
from tooldef import rt
from tooldef.source import load_source, load_file
from tooldef.check import check
from tooldef.ir import build_tool_ir, tools_of_file
from tooldef.describe import describe
from tooldef.gen import generate, load_module
from tooldef.files import FileStore
from tooldef import files

HEAD = '''
from tooldef import tool, Record, Json, store, fail, service, adapter, note
dev = service("dev", bases={"v1": "{addr}/v1"}, config={"addr": str}, timeout=10)
log = store("log", list[str], default=[], best_effort=True)
saved = store("saved", list[str], default=[], best_effort=True)
count = store("count", int, default=0)
'''
NO_BE = HEAD.replace(', best_effort=True', '')


def rules(src, head=HEAD):
    return sorted({d.rule for d in check(load_source(head + src))})


class Down:
    """A store binding whose writes fail with a chosen kind."""
    def __init__(self, kind="offline", fail_get=False):
        self.kind, self.fail_get = kind, fail_get

    def get(self, name, per, is_list):
        if self.fail_get:
            raise rt.StoreError(self.kind, "down")
        return None

    def set(self, name, per, value, is_list):
        raise rt.StoreError(self.kind, "down")

    def append(self, name, per, item):
        raise rt.StoreError(self.kind, "down")


def mod_of(src, head=HEAD, tool="t"):
    return load_module(generate(build_tool_ir(load_source(head + src), tool)))


# ---- reserved error kinds ------------------------------------------------------------------------------
RESERVED = ["http", "unreachable", "timeout", "protocol", "adapter", "index", "value", "store", "sealed", "conflict", "offline"]     # spec 8.5.2 (R95 adds http and adapter)


def test_kinds_the_reserved_kinds_are_the_spec_list_and_locked_is_not_one():
    assert sorted(check_mod.RESERVED_ERROR_KINDS) == sorted(RESERVED)


def test_kinds_a_store_binding_may_raise_sealed():
    m = mod_of('@tool\ndef t() -> int:\n    count.set(1)\n    return 1\n')
    with pytest.raises(m.ToolFail) as e:
        m.run(FakeSvc({}), adapters(), stores=Down("sealed"))
    assert e.value.kind == "sealed"


def test_kinds_the_store_error_doc_names_sealed_not_locked():
    assert "sealed" in rt.StoreError.__doc__ and "locked" not in rt.StoreError.__doc__


@pytest.mark.parametrize("kind", RESERVED)
def test_kinds_a_service_map_may_not_give_a_reserved_name_a_second_meaning(kind):
    src = HEAD.replace('timeout=10)', f'timeout=10, errors={{500: "{kind}"}})')
    assert "reserved-kind" in rules("", src)


@pytest.mark.parametrize("kind", RESERVED)
def test_kinds_an_adapter_may_not_declare_a_reserved_name(kind):
    src = f'@adapter(effect="read", errors={{"{kind}"}})\ndef lookup(k: str) -> str:\n    ...\n'
    assert "reserved-kind" in rules(src)


def test_kinds_locked_is_the_services_own_name_again():
    src = HEAD.replace('timeout=10)', 'timeout=10, errors={502: "locked", 404: "missing"})')
    assert rules("", src) == []
    assert rules('@adapter(effect="read", errors={"locked"})\ndef lookup(k: str) -> str:\n    ...\n') == []


def test_kinds_a_tool_may_fail_with_a_reserved_kind():
    assert rules('@tool\ndef t() -> int:\n    fail("timeout", "gave up")\n') == []


# ---- best_effort on a list store ---------------------------------------------------------
def test_best_effort_best_effort_is_accepted_on_a_list_store():
    assert rules('@tool\ndef t() -> int:\n    log.append("x")\n    return 1\n') == []


@pytest.mark.parametrize("decl", ['n = store("n", int, default=0, best_effort=True)',
                                  'n = store("n", dict[str, int], default={}, best_effort=True)',
                                  'n = store("n", list[str], default=[], best_effort="yes")'])
def test_best_effort_best_effort_is_refused_on_a_store_that_is_not_a_list_or_not_a_bool_literal(decl):
    assert "store" in rules("", HEAD + decl + "\n")


def test_best_effort_a_failed_append_is_a_note_and_the_tool_continues():
    m = mod_of('@tool\ndef t() -> int:\n    log.append("x")\n    return 7\n')
    out = m.run(FakeSvc({}), adapters(), stores=Down("offline"))
    assert out["value"] == 7
    assert len(out["notes"]) == 1 and "log" in out["notes"][0] and "offline" in out["notes"][0]


def test_best_effort_a_failed_set_or_get_always_fails_even_on_a_best_effort_store():
    m = mod_of('@tool\ndef t() -> list[str]:\n    saved.set(["a"])\n    return saved.get()\n')
    with pytest.raises(m.ToolFail) as e:
        m.run(FakeSvc({}), adapters(), stores=Down("offline"))
    assert e.value.kind == "offline"
    m = mod_of('@tool\ndef t() -> list[str]:\n    return saved.get()\n')
    with pytest.raises(m.ToolFail):
        m.run(FakeSvc({}), adapters(), stores=Down("offline", fail_get=True))


def test_best_effort_without_best_effort_a_failed_append_fails():
    m = mod_of('@tool\ndef t() -> int:\n    log.append("x")\n    return 7\n', head=NO_BE)
    with pytest.raises(m.ToolFail):
        m.run(FakeSvc({}), adapters(), stores=Down("offline"))


def test_best_effort_a_best_effort_append_with_no_binding_is_a_note():
    m = mod_of('@tool\ndef t() -> int:\n    log.append("x")\n    return 1\n')
    out = m.run(FakeSvc({}), adapters())
    assert out["value"] == 1 and len(out["notes"]) == 1


def test_best_effort_ir_and_describe_carry_best_effort():
    ir = build_tool_ir(load_source(HEAD + '@tool\ndef t() -> int:\n    log.append("x")\n    count.set(1)\n    return 1\n'), "t")
    st = {s["name"]: s for s in describe(ir)["state"]}
    assert st["log"]["best_effort"] is True and st["count"]["best_effort"] is False


# ---- Json is opaque ----------------------------------------------------------------------
@pytest.mark.parametrize("body", ["return j.name", 'return j["a"]', "return j[0]"])
def test_json_a_field_read_or_an_index_on_a_json_is_refused(body):
    assert "json-opaque" in rules(f"@tool\ndef t(j: Json) -> str:\n    {body}\n")


def test_json_a_record_field_of_type_json_is_opaque_too():
    src = "class Box(Record):\n    payload: Json\n@tool\ndef t(b: Box) -> str:\n    return b.payload.name\n"
    assert "json-opaque" in rules(src)


def test_json_passing_a_json_on_and_reading_a_declared_record_are_fine():
    assert rules("class P(Record):\n    name: str\n@tool\ndef t(j: Json, p: P) -> str:\n    x = j\n    return p.name\n") == []


# ---- describe has no lock field ----------------------------------------------------------
def _keys(v):
    if isinstance(v, dict):
        for k, x in v.items():
            yield k
            yield from _keys(x)
    elif isinstance(v, list):
        for x in v:
            yield from _keys(x)


def test_describe_describe_has_no_lock_field_for_any_fitted_tool():
    for f in TOOLS:
        defs = load_file(FIT / f"{f}.py")
        for t in tools_of_file(defs, f):
            bad = [k for k in _keys(describe(build_tool_ir(defs, t))) if "lock" in str(k).lower()]
            assert bad == [], (t, bad)


# ---- the lock adapter gets the binding runtime root ------------------------------------
def test_runtime_root_the_file_binding_names_a_runtime_root_that_no_store_can_use(tmp_path):
    st = FileStore(tmp_path)
    assert st.runtime_root() == tmp_path / ".run"
    with pytest.raises(rt.StoreError):
        st.set(".run", None, 1, False)                    # a store name never starts with a dot


def test_runtime_root_the_lock_adapter_puts_its_lock_file_under_the_runtime_root(tmp_path):
    lock = files.file_lock(FileStore(tmp_path).runtime_root(), "device")
    with lock():
        assert (tmp_path / ".run" / "device.lock").exists()


def test_runtime_root_a_second_holder_is_kept_out_until_the_first_leaves(tmp_path):
    lock = files.file_lock(FileStore(tmp_path).runtime_root(), "device")
    path = tmp_path / ".run" / "device.lock"
    with lock():
        fd = open(path, "a")
        with pytest.raises(BlockingIOError):
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fd.close()
    fd = open(path, "a")
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)        # free again
    fd.close()


def test_runtime_root_the_adapter_name_is_a_safe_name(tmp_path):
    with pytest.raises(rt.StoreError):
        files.file_lock(FileStore(tmp_path).runtime_root(), "../x")


def test_runtime_root_the_generated_state_tool_runs_under_the_file_lock_adapter(tmp_path):
    st = FileStore(tmp_path, per={"dev": "dev1"})
    m = load_module(generate(build_tool_ir(load_file(FIT / "state.py"), "state")))
    routes = {("GET", "/models/running"): (200, {"running": ["a"]}), ("GET", "/models/"): (200, {"data": [{"model_id": "a"}]})}
    st.set("saved-models", "dev", ["a"], True)
    out = m.run(FakeSvc(routes), adapters(device_lock=files.file_lock(st.runtime_root(), "device")), stores=st, action="load")
    assert out["value"].models == ["a"] and (tmp_path / ".run" / "device.lock").exists()


# ---- the rule set lives in this package --------------------------------------------------
def test_rules_the_tooldef_rule_set_is_defined_in_this_package_and_passed_to_the_lang_checker(monkeypatch):
    for name in ("ALLOWED_STMT", "ALLOWED_EXPR", "REFUSED_NODES", "WAIVED", "STR_METHODS"):
        assert hasattr(check_mod, name)
    seen = []
    real = check_mod.validate
    monkeypatch.setattr(check_mod, "validate", lambda src, names=None, **kw: seen.append(set(names)) or real(src, names, **kw))
    check(load_source(HEAD + "@tool\ndef t() -> int:\n    return 1\n"))
    assert seen and all({"t", "log"} <= n for n in seen)
