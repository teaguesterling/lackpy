"""Replay the recorded examples in tests/examples/*.json against the generated Python module.

The result of a replay is one plain dict, the same shape for every target: json or fail, flags, notes, log, and (when
the example asks) store_after and elapsed. The TypeScript replay (ts/replay.mjs) builds the same dict.
"""
import contextlib, json, pathlib
from types import SimpleNamespace

from conftest import FIT
from fakesvc import Clock
from tooldef.gen import generate, load_module
from tooldef.ir import build_tool_ir
from tooldef.source import load_file

EXAMPLES = pathlib.Path(__file__).resolve().parent / "examples"
DEFAULT_PORT = {"checked": True}


def example_files():
    return sorted(EXAMPLES.glob("*.json"))


def applies(ex, target):
    """An example may name the targets it applies to (R70); with no `targets` it applies to all."""
    return ex.get("targets") is None or target in ex["targets"]


def example_files_for(target):
    """The examples that are for a target. A test of a target is made only for these: an example that is not for it is not collected, not skipped (R107)."""
    return [f for f in example_files() if applies(json.loads(pathlib.Path(f).read_text()), target)]


def load_example(path):
    return json.loads(pathlib.Path(path).read_text())


def dec(v):
    """{"$bytes": "text"} -> bytes (one byte for each character, latin-1), everywhere in a value."""
    if isinstance(v, dict):
        return v["$bytes"].encode("latin-1") if set(v) == {"$bytes"} else {k: dec(x) for k, x in v.items()}
    return [dec(x) for x in v] if isinstance(v, list) else v


def enc(v):
    if isinstance(v, bytes):
        return {"$bytes": v.decode("latin-1")}
    if isinstance(v, dict):
        return {k: enc(x) for k, x in v.items()}
    return [enc(x) for x in v] if isinstance(v, list) else v


class ReplaySvc:
    """Answers each request from the example's routes; the k-th request to a route gets its k-th reply (the last one repeats)."""
    def __init__(self, routes, log):
        self.routes = {(r["method"], r["path"]): r["replies"] for r in routes}
        self.count, self.log = {}, log

    def request(self, method, base, path, query=None, json=None, multipart=None, headers=None, timeout=None, stream=None):
        entry = {"method": method, "path": path}
        if query is not None:
            entry["query"] = query
        if json is not None:
            entry["json"] = json
        self.log.append(entry)
        key = (method, path)
        replies = self.routes.get(key)
        if replies is None:
            return 404, {"error": "no route"}
        n = self.count[key] = self.count.get(key, 0) + 1
        r = replies[min(n, len(replies)) - 1]
        if "error" in r:
            raise {"unreachable": ConnectionRefusedError, "timeout": TimeoutError}[r["error"]](r.get("message", f"{method} {path}"))
        return r["status"], dec(r["body"])


class Down(Exception):
    """What a store binding raises: `tooldef_kind` is the kind of the failure (offline, sealed, ...)."""
    def __init__(self, kind, message):
        super().__init__(message)
        self.tooldef_kind = kind


class MemStore:
    """The in-memory store binding: values by name. A list store is a list. `fail` = {"kind", "message", "ops"} makes those ops raise."""
    def __init__(self, before, fail=None):
        self.data = json.loads(json.dumps(before))
        self.fail = fail

    def _down(self, op):
        if self.fail and op in self.fail["ops"]:
            raise Down(self.fail["kind"], self.fail.get("message", "down"))

    def get(self, name, per, is_list):
        self._down("get")
        return self.data.get(name)

    def set(self, name, per, value, is_list):
        self._down("set")
        self.data[name] = json.loads(json.dumps(value))

    def append(self, name, per, item):
        self._down("append")
        self.data.setdefault(name, []).append(json.loads(json.dumps(item)))


def adapter(spec, name, log, fail_t):
    """An adapter of an example. `fails` raises the run time's failure, `raises` a foreign exception (R95); a scope adapter may fail
    before the body (`enter_raises`) or after it (`exit_raises`). `fail_t` is the ToolFail class of the run that is replayed."""
    if spec.get("scope"):
        @contextlib.contextmanager
        def scope(*_a):
            if spec.get("enter_raises"):
                raise RuntimeError(spec["enter_raises"])
            log.append("lock")
            try:
                yield
            finally:
                log.append("unlock")
            if spec.get("exit_raises"):
                raise RuntimeError(spec["exit_raises"])
        return scope
    if "fails" in spec:
        def fails(*_a):
            raise fail_t(spec["fails"]["kind"], spec["fails"]["message"])
        return fails
    if "raises" in spec:
        def raises(*_a):
            raise RuntimeError(spec["raises"])
        return raises
    if "returns" in spec:
        return lambda *_a: dec(spec["returns"])
    return lambda *a: dec(spec["by_arg"].get(str(a[0]), spec["default"]))


def module_for(ex):
    defs = load_file(FIT / f"{ex['file']}.py")
    return load_module(generate(build_tool_ir(defs, ex["tool"])))


def replay(ex, m=None, direct=False):
    """Replay one example. direct=True runs the tool file itself through tooldef.direct (the reference run); the default
    runs the generated module."""
    if direct:
        from tooldef import direct as d
        m = d.load(FIT / f"{ex['file']}.py")
    m = m or module_for(ex)
    log, clock = [], Clock()
    svc = ReplaySvc(ex["replies"], log)
    fail_t = d.ToolFail if direct else m.ToolFail
    ad = SimpleNamespace(**{n: adapter(s, n, log, fail_t) for n, s in ex["adapters"].items()})
    store = None if ex.get("no_store") else MemStore(ex.get("store_before", {}), ex.get("store_fail"))
    if "today" in ex:
        import datetime
        today = datetime.date.fromisoformat(ex["today"])
        fake = lambda days_ago=0: (today - datetime.timedelta(days=days_ago)).isoformat()
        for mod in (d.modules(m) if direct else [m]):          # a direct run has one namespace for each tool file
            if hasattr(mod, "iso_date"):
                mod.iso_date = fake
    kw = {"stores": store, "settings": ex.get("settings")}
    if ex.get("clock") == "fake":
        kw.update(clock=clock.now, sleep=clock.sleep)
    out = {}
    run = (lambda *a, **k: d.run(getattr(m, ex["tool"]), *a, **k)) if direct else m.run
    try:
        r = run(svc, ad, **kw, **dec(ex["params"]))
        out.update(json=enc(r["json"]), flags=r["flags"], notes=r["notes"])
    except fail_t as e:
        out["fail"] = {"kind": e.kind, "message": e.message, **({"status": e.status} if e.status is not None else {})}
    out["log"] = log
    if store is not None:
        out["store_after"] = store.data
    if ex.get("clock") == "fake":
        out["elapsed"] = clock.t
    return out


def whole(x):
    """An int, or a float with no fraction part: a whole number (F3)."""
    return isinstance(x, int) or (isinstance(x, float) and x.is_integer())


def same(a, b, rel=1e-9):
    """Equal as JSON, except that a float compares with a relative tolerance (R85.7). Two whole numbers always compare with ==
    (R101, F3), also when one is a whole float: the tolerance never hides a difference between two whole numbers, whatever their size."""
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if whole(a) and whole(b):
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b or abs(a - b) <= rel * max(abs(a), abs(b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k], rel) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same(x, y, rel) for x, y in zip(a, b))
    return a == b


def check(ex, got):
    """Compare a replay result with the example's expectation. Only the keys the example names are compared.
    A fail compares its kind, and its status and message when the example gives them."""
    want, errs = ex["expect"], []
    for k, v in want.items():
        if k == "fail":
            f = got.get("fail")
            if f is None:
                errs.append(f"expected fail {v}, got a result")
            else:
                for fk, fv in v.items():
                    if f.get(fk) != fv:
                        errs.append(f"fail.{fk}: want {fv!r}, got {f.get(fk)!r}")
        elif not same(got.get(k), v):
            errs.append(f"{k}: want {v!r}, got {got.get(k)!r}")
    if "json" in want and "fail" in got:
        errs.append(f"expected a result, got fail {got['fail']}")
    return errs
