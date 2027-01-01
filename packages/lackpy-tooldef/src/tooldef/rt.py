"""Runtime for generated tool modules. Standard library only. The generator pastes this file at the top of each module."""
from __future__ import annotations
import ast, contextlib, datetime, math, re, time, types, typing, urllib.parse
from typing import Literal

Path = str
Secret = str
Json = object


class _Gen:
    def __class_getitem__(cls, item):
        return (cls.__name__, item)


class Stream(_Gen): ...
class Result(_Gen): ...


class ToolFail(Exception):
    def __init__(self, kind, message="", status=None):
        super().__init__(f"{kind}: {message}")
        self.kind, self.message, self.status = kind, message, status


class RangeFail(Exception):
    """An int result beyond 2**53 - 1 (R80, R88). run() turns it into a ToolFail of kind `value`; attempt() does not catch it."""


def empty_separator(e):
    """True for the error of `text.split("")` in the tool's own code (R112): a plain ValueError with Python's text for it. A subclass (CheckFailed,
    JSONDecodeError) and any other ValueError are not it."""
    return type(e) is ValueError and e.args == ("empty separator",)


class StoreError(Exception):
    """Raised by a store binding. `tooldef_kind` becomes the kind of the ToolFail (store, sealed, conflict, offline)."""
    def __init__(self, kind, message=""):
        super().__init__(message)
        self.tooldef_kind = kind


class Entry:
    def __init__(self, key, value):
        self.key, self.value = key, value


class Tick:
    def __init__(self, elapsed):
        self.elapsed = elapsed


class Res:
    """attempt() result: ok, failed, kind, message, status, value."""
    def __init__(self, ok, value=None, kind=None, message=None, status=None):
        self.ok, self.failed, self.value, self.kind, self.message, self.status = ok, not ok, value, kind, message, status


_NS = {"str": str, "int": int, "float": float, "bool": bool, "bytes": bytes, "list": list, "dict": dict,
       "Path": Path, "Secret": Secret, "Json": Json, "Literal": Literal, "Stream": Stream, "Result": Result}


def _read_annotation(n, ns):
    """An annotation node -> the type object, with no eval: names come from `ns`, and only the forms of a type are read."""
    if isinstance(n, ast.Constant):
        if n.value is None:
            return None
        raise TypeError(f"an annotation may not hold the constant {n.value!r} outside Literal[...]")
    if isinstance(n, ast.Name):
        if n.id.startswith("__") or n.id not in ns:
            raise NameError(n.id)
        return ns[n.id]
    if isinstance(n, ast.BinOp) and isinstance(n.op, ast.BitOr):
        return _read_annotation(n.left, ns) | _read_annotation(n.right, ns)
    if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name) and n.value.id in _ANN_HEADS:
        head, sl = n.value.id, n.slice
        els = sl.elts if isinstance(sl, ast.Tuple) else [sl]
        if head == "Literal":
            return Literal[tuple(ast.literal_eval(e) for e in els)]
        if head == "Annotated":
            return typing.Annotated[(_read_annotation(els[0], ns), *[_read_annotation(e, ns) for e in els[1:]])]
        return ns[head][tuple(_read_annotation(e, ns) for e in els)] if len(els) > 1 else ns[head][_read_annotation(els[0], ns)]
    if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in _ANN_CALLS and n.func.id in ns:
        return ns[n.func.id](*[ast.literal_eval(a) for a in n.args], **{k.arg: ast.literal_eval(k.value) for k in n.keywords})
    raise TypeError(f"not a type form: {ast.dump(n)[:60]}")


_ANN_HEADS = {"list", "dict", "Literal", "Annotated", "Stream", "Result"}
_ANN_CALLS = {"P", "H", "setting", "secret", "bearer"}


class Record:
    """A record: annotated fields, optional defaults, no methods. Fields are read from the class annotations."""
    _fields_cache = None

    @classmethod
    def fields(cls):
        if cls.__dict__.get("_fields_cache") is None:
            ns = {**_NS, **globals_of(cls)}
            out = []
            for klass in reversed(cls.__mro__):
                for n, a in klass.__dict__.get("__annotations__", {}).items():
                    if klass is Record:
                        continue
                    tp = _read_annotation(ast.parse(a, mode="eval").body, ns) if isinstance(a, str) else a
                    out.append((n, tp, klass.__dict__.get(n, _MISSING)))
            cls._fields_cache = out
        return cls._fields_cache

    def __init__(self, **kw):
        names = set()
        for n, _tp, d in self.fields():
            names.add(n)
            if n in kw:
                setattr(self, n, kw[n])
            elif d is _MISSING:
                raise TypeError(f"{type(self).__name__}: field {n!r} is required")
            else:
                import copy
                setattr(self, n, copy.deepcopy(d))
        extra = set(kw) - names
        if extra:
            raise TypeError(f"{type(self).__name__}: unknown fields {sorted(extra)}")

    def __repr__(self):
        return f"{type(self).__name__}({', '.join(f'{n}={getattr(self, n)!r}' for n, _t, _d in self.fields())})"


_MISSING = object()
_MODULE_GLOBALS = {}


def globals_of(cls):
    import sys
    return vars(sys.modules[cls.__module__]) if cls.__module__ in sys.modules else {}


def to_json(v):
    if isinstance(v, Record):
        return {n: to_json(getattr(v, n)) for n, _t, _d in v.fields()}
    if isinstance(v, (list, tuple)):
        return [to_json(x) for x in v]
    if isinstance(v, dict):
        return {k: to_json(x) for k, x in v.items()}
    return v


def to_body(v):
    """The request body: as to_json, but a record field whose value is None is not sent (R85.4). A dict keeps its None values."""
    if isinstance(v, Record):
        return {n: to_body(getattr(v, n)) for n, _t, _d in v.fields() if getattr(v, n) is not None}
    if isinstance(v, (list, tuple)):
        return [to_body(x) for x in v]
    if isinstance(v, dict):
        return {k: to_body(x) for k, x in v.items()}
    if type(v) is float and not math.isfinite(v):                     # R98 F8: a number that JSON cannot carry
        raise RangeFail(f"the request holds {v}, which is not finite")
    if type(v) in (int, float) and v == int(v) and abs(v) > 2 ** 53 - 1:
        raise RangeFail(f"the request holds {v}, a whole number beyond 2**53 - 1")
    return v


def decode(tp, v, where="reply"):
    """Check the shape of a decoded reply once, at the op boundary. A mismatch is kind `protocol`."""
    def bad(why):
        raise ToolFail("protocol", untrusted_text(f"{where}: {why}"))
    if tp is Json or tp is object:
        return v
    origin = typing.get_origin(tp)
    if origin is types.UnionType or origin is typing.Union:
        if v is None and type(None) in typing.get_args(tp):
            return None
        inner = [a for a in typing.get_args(tp) if a is not type(None)]
        return decode(inner[0], v, where)
    if origin is list:
        if not isinstance(v, list):
            bad(f"expected a list, got {type(v).__name__}")
        return [decode(typing.get_args(tp)[0], x, f"{where}[]") for x in v]
    if origin is dict:
        if not isinstance(v, dict):
            bad(f"expected an object, got {type(v).__name__}")
        return {k: decode(typing.get_args(tp)[1], x, f"{where}.{k}") for k, x in v.items()}
    if origin is Literal:
        if v not in typing.get_args(tp):
            bad(f"{v!r} is not one of {typing.get_args(tp)}")
        return v
    if isinstance(tp, type) and issubclass(tp, Record):
        if not isinstance(v, dict):
            bad(f"expected an object for {tp.__name__}, got {type(v).__name__}")
        kw = {}
        for n, ftp, d in tp.fields():
            if n in v:
                kw[n] = decode(ftp, v[n], f"{where}.{n}")
            elif d is _MISSING:
                bad(f"{tp.__name__}.{n} is missing")
        return tp(**kw)
    if tp is float and isinstance(v, int) and not isinstance(v, bool):
        return float(v)
    if tp is int and isinstance(v, bool):
        bad("expected int, got bool")
    if tp is int and isinstance(v, (int, float)):           # R72: a whole number of magnitude at most 2**53 - 1 (R88); 3.0 is 3
        if isinstance(v, float) and not v.is_integer():
            bad(f"expected a whole number, got {v!r}")
        if abs(v) > 2 ** 53 - 1:                              # R88
            bad(f"{v!r} is beyond 2**53 - 1")
        return int(v)
    if tp in (str, int, float, bool, bytes):
        if not isinstance(v, tp):
            bad(f"expected {tp.__name__}, got {type(v).__name__}")
        return v
    return v


# ---- built-ins of the subset ---------------------------------------------------------------------
def coalesce(a, b):
    return a if a is not None else b


def unique(xs):
    seen, out = set(), []
    for x in xs:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def sort_by(xs, field, reverse=False):
    return sorted(xs, key=lambda r: getattr(r, field), reverse=reverse)      # stable, also for reverse


def ints(text):
    runs = re.findall(r"[0-9]+", text)
    if any(len(r) > 15 for r in runs):
        raise ToolFail("value", "a run of more than 15 digits")
    return [int(r) for r in runs]


def pad(n, width):
    return str(n).zfill(width)


def iso_date(days_ago=0):
    return (datetime.date.today() - datetime.timedelta(days=days_ago)).isoformat()


def entries(d):
    return [Entry(k, v) for k, v in d.items()]


def json_int(v):
    """R85.6: the value of a Json that is a whole number in the range of R72 (a float such as 3.0 gives 3); None otherwise."""
    if isinstance(v, bool) or not isinstance(v, (int, float)) or v != v or abs(v) > 2 ** 53 - 1 or v != int(v):
        return None
    return int(v)


def part(data, filename=None, content_type=None):
    return {"data": data, "filename": filename, "content_type": content_type}


_UNSAFE_CHARS = re.compile("[\u0000-\u001f\u007f-\u009f\u00ad\u034f\u0600-\u0605\u061c\u06dd\u070f\u0890-\u0891\u08e2\u115f-\u1160\u180e\u200b-\u200f\u2028-\u202e\u2060-\u206f\u3164\ud800-\uf8ff\ufdd0-\ufdef\ufe0f\ufeff\ufff9-\ufffb\ufffe-\uffff\U000110bd\U000110cd\U00013430-\U0001343f\U0001bca0-\U0001bca3\U0001d173-\U0001d17a\U0001fffe-\U0001ffff\U0002fffe-\U0002ffff\U0003fffe-\U0003ffff\U0004fffe-\U0004ffff\U0005fffe-\U0005ffff\U0006fffe-\U0006ffff\U0007fffe-\U0007ffff\U0008fffe-\U0008ffff\U0009fffe-\U0009ffff\U000afffe-\U000affff\U000bfffe-\U000bffff\U000cfffe-\U000cffff\U000dfffe-\U000dffff\U000e0001\U000e0020-\U000e007f\U000efffe-\U0010ffff]")   # the clean set of spec 3.3.2.1, merged: D800-F8FF is surrogates and private use


def untrusted_text(s):
    """R98 F7, R104, R105: text that a service sent is untrusted. At most 500 code points; each code point of the clean set (spec 3.3.2.1:
    controls, line and paragraph separators, surrogates, private use, noncharacters, format characters, fillers) is replaced by U+FFFD.
    The cut comes first; the replacement keeps the length. The set is a fixed list of ranges, the same in every target, not a Unicode category."""
    return _UNSAFE_CHARS.sub("\ufffd", s[:500])


def q(v):
    return urllib.parse.quote(str(v), safe="")


# ---- int arithmetic stays in the safe range (R80): the result of + - * // % and sum on ints is at most 2**53 ----
def _chk(r):
    if type(r) is int and abs(r) > 2 ** 53 - 1:                      # R88
        raise RangeFail(f"{r} is beyond 2**53 - 1")
    if type(r) is float and not math.isfinite(r):                    # R85.7
        raise RangeFail(f"the result {r} is not finite")
    return r


def check_args(kw, spec):
    """R98 F4: each int argument of a tool, and each item of a list[int] argument, is a magnitude of at most 2**53 - 1 (R88).
    `spec` is [(name, "int" | "list[int]")]. Outside the range raises RangeFail, which run() turns into kind value."""
    for name, form in spec:
        v = kw.get(name)
        for x in (v if form == "list[int]" and isinstance(v, list) else [v] if form == "int" else ()):
            if type(x) is int and abs(x) > 2 ** 53 - 1:
                raise RangeFail(f"argument {name!r}: {x} is beyond 2**53 - 1")


def _add(a, b):
    return _chk(a + b)


def _sub(a, b):
    return _chk(a - b)


def _mul(a, b):
    return _chk(a * b)


def _floordiv(a, b):
    return _chk(a // b)


def _mod(a, b):
    return _chk(a % b)


def _div(a, b):
    return _chk(a / b)


def sqrt(x):
    """R85.7: the square root, as a float. A negative number fails with kind value."""
    if x < 0:
        raise RangeFail(f"sqrt of a negative number: {x}")
    return _chk(math.sqrt(x))


def _sum(xs):
    return _chk(sum(xs))



def attempt(f, *args, **kw):
    """attempt(f, a, k=v): call f(a, k=v); a ToolFail becomes a failed Res (R75)."""
    try:
        return Res(True, value=f(*args, **kw))
    except ToolFail as e:
        return Res(False, kind=e.kind, message=e.message, status=e.status)


# ---- stores ---------------------------------------------------------------------------------
class StoreDecl:
    """What a tool file says about one store: name, value type, default, and the service it is kept per (or None)."""
    def __init__(self, name, tp, default, per, best_effort=False):
        self.name, self.tp, self.default, self.per, self.best_effort = name, tp, default, per, best_effort
        self.is_list = typing.get_origin(tp) is list


class Bound:
    """A store declaration joined to the binding the caller gave run(). get, set, and on a list type append."""
    def __init__(self, decl, binding, note=None):
        self.decl, self.binding, self.note = decl, binding, note

    def _do(self, fn, *args):
        if self.binding is None:
            raise ToolFail("store", f"no store binding was given for {self.decl.name!r}")
        try:
            return fn(self.decl.name, self.decl.per, *args)
        except ToolFail:
            raise
        except (OSError, ValueError) as e:
            raise ToolFail("store", untrusted_text(f"{self.decl.name}: {e}"))
        except Exception as e:
            kind = getattr(e, "tooldef_kind", None)
            if kind:
                raise ToolFail(kind, untrusted_text(f"{self.decl.name}: {e}"))
            raise

    def get(self):
        raw = self._do(self.binding.get if self.binding else None, self.decl.is_list)
        import copy
        return copy.deepcopy(self.decl.default) if raw is None else decode(self.decl.tp, raw, self.decl.name)

    def set(self, value):
        self._do(self.binding.set if self.binding else None, to_json(value), self.decl.is_list)

    def append(self, item):
        try:
            self._do(self.binding.append if self.binding else None, to_json(item))
        except ToolFail as e:
            if not self.decl.best_effort:         # best_effort covers append only: set and get always fail
                raise
            if self.note:
                self.note(f"{self.decl.name}: append failed ({e.kind}), the tool continues: {e.message}")


# ---- adapters (R95) ------------------------------------------------------------------------------
def _first_line(text):
    return str(text).strip("\t\n\x0b\x0c\r ").split("\n")[0][:200]       # trim U+0009 to U+000D and U+0020 only, then the line ends at U+000A only (3.3.2.2, R107); code points


def adapter_fail(name, declared, e):
    """What an adapter's failure becomes: a declared kind stays; an undeclared kind and any other exception are the kind `adapter`."""
    if isinstance(e, ToolFail):
        if e.kind in declared:
            return e
        return ToolFail("adapter", untrusted_text(f"adapter {name} failed with the undeclared kind {e.kind!r}: {_first_line(e.message)}"))
    return ToolFail("adapter", untrusted_text(f"adapter {name} failed: {_first_line(e)}"))


class _GuardedScope:
    """A scope adapter. A failure before the body ends the call. A failure after a body that gave a result is kept as a flag; after a
    body that failed it is dropped, as for a @scope (rule 9.2.4)."""
    def __init__(self, ctx, name, declared, cm):
        self.ctx, self.name, self.declared, self.cm = ctx, name, declared, cm

    def __enter__(self):
        try:
            return self.cm.__enter__()
        except Exception as e:
            raise adapter_fail(self.name, self.declared, e) from e

    def __exit__(self, et, ev, tb):
        try:
            return self.cm.__exit__(et, ev, tb)
        except Exception as e:
            if et is None:
                f = adapter_fail(self.name, self.declared, e)
                self.ctx.flag(f.kind, f.message)
            return False


# ---- context -------------------------------------------------------------------------------------
class Ctx:
    def __init__(self, svc, adapters=None, settings=None, errors=None, timeout=10, clock=time.monotonic, sleep=time.sleep,
                 stores=None, error_text=None, adapter_spec=None):
        self.error_text = error_text
        self.adapter_spec = adapter_spec or {}               # adapter name -> (declared error kinds, is a scope)
        self.svc, self.adapters, self.settings, self.stores = svc, adapters, settings or {}, stores
        self.errors, self.timeout, self.clock, self.sleep = errors or {}, timeout, clock, sleep
        self.flags, self.notes = [], []

    def adapter(self, name, spec=None):
        """The call of one adapter, guarded (R95, spec 8.4.4). `spec` is (declared kinds, scope?); a generated module has it in adapter_spec."""
        declared, scope = spec if spec is not None else self.adapter_spec.get(name, ((), False))
        fn = getattr(self.adapters, name)

        def call(*a, **k):
            try:
                out = fn(*a, **k)
            except Exception as e:
                raise adapter_fail(name, declared, e) from e
            return _GuardedScope(self, name, declared, out) if scope else out
        return call

    def flag(self, kind, message):
        self.flags.append({"kind": kind, "message": message})

    def note(self, text):
        self.notes.append(text)

    def store(self, decl):
        return Bound(decl, self.stores, self.note)

    def setting(self, name, default):
        return self.settings.get(name, default)

    def every(self, interval, timeout):
        start = self.clock()
        while True:
            elapsed = int(self.clock() - start)
            yield Tick(elapsed)
            if elapsed >= timeout:
                return
            self.sleep(interval)

    def op(self, method, base, path, returns, query=None, json=None, multipart=None, headers=None, timeout=None,
           unwrap=None, unwrap_optional=False, stream=None, done=None):
        req = dict(method=method, base=base, path=path, query=query, json=to_body(json), multipart=multipart,
                   headers=headers, timeout=timeout or self.timeout, stream=stream)
        try:
            status, body = self.svc.request(**req)
        except TimeoutError as e:
            raise ToolFail("timeout", untrusted_text(str(e)))
        except OSError as e:
            raise ToolFail("unreachable", untrusted_text(str(e)))
        if not (200 <= status < 300):
            text = body.get(self.error_text) if self.error_text and isinstance(body, dict) else None     # R85.1
            raise ToolFail(self.errors.get(status, "http"), untrusted_text(text) if isinstance(text, str) else f"{method} {path}: HTTP {status}", status)
        if stream:
            return self._events(body, returns, done, stream)
        if returns is bytes:
            return body
        if unwrap is not None:
            keys = (unwrap,) if isinstance(unwrap, str) else tuple(unwrap)
            hit = next((k for k in keys if isinstance(body, dict) and k in body), None)
            if hit is not None:
                body = body[hit]
            elif not unwrap_optional:
                raise ToolFail("protocol", untrusted_text(f"{path}: none of {keys} in the reply"))
        return decode(returns, body, path)

    def _events(self, events, returns, done, stream="sse"):
        item = returns            # the generator passes the item type of Stream[T]
        for ev in events:
            if stream != "ndjson" and ev == (done or "[DONE]"):      # R85.3: an ndjson stream ends when the body ends
                return
            yield decode(item, ev, "event")
