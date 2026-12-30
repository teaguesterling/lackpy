"""The names a tool file imports from `tooldef`, as real Python objects: the direct run (spec 14, "python (direct)").

A tool file runs as ordinary Python. What the generated module passes as `ctx` is here the current run context, held in
a ContextVar that `direct.run` sets. The built-ins and the run time are the ones in rt.py, imported, not copied.
`direct.load` makes three small rewrites that plain Python cannot express: see direct.py.
"""
from __future__ import annotations
import builtins, contextlib, contextvars, functools, inspect, typing

from . import rt
from .rt import (Entry, Json, Literal, Path, Record, Res, Result, Secret, Stream, StoreDecl, Tick, ToolFail, attempt,
                 coalesce, entries, ints, iso_date, json_int, pad, part, sort_by, sqrt, unique)

_CTX = contextvars.ContextVar("tooldef_ctx", default=None)


def current():
    ctx = _CTX.get()
    if ctx is None:
        raise RuntimeError("a tooldef definition ran outside direct.run: no run context")
    return ctx


class _Setting:
    """The default of a parameter that a setting supplies. Resolved when the definition is called."""
    def __init__(self, name, default, env=None):
        self.name, self.default, self.env = name, default, env


def setting(name, default, env=None):
    return _Setting(name, default, env)


def _resolved(f):
    """Wrap f so a _Setting default becomes the setting's value in the current context (as the generated prologue does)."""
    sig = inspect.signature(f)
    if not any(isinstance(p.default, _Setting) for p in sig.parameters.values()):
        return f

    @functools.wraps(f)
    def wrapper(*a, **k):
        bound = sig.bind(*a, **k)
        bound.apply_defaults()
        for n, v in bound.arguments.items():
            if isinstance(v, _Setting):
                bound.arguments[n] = current().setting(v.name, v.default)
        return f(*bound.args, **bound.kwargs)
    return wrapper


def _decorator(kind, mk):
    """A decorator that works bare (@fn) and with options (@tool(effect=...))."""
    def deco(f=None, **opts):
        def make(f):
            g = mk(f, opts)
            g.tooldef = {"kind": kind, "name": f.__name__, "opts": opts}
            return g
        return make(f) if f is not None else make
    return deco


tool = _decorator("tool", lambda f, o: _resolved(f))
fn = _decorator("fn", lambda f, o: _resolved(f))


def _scope(f, opts):
    """f is a generator function: the part before its bare `yield`, then the part after. Rules 9.2.4 and 9.2.5 as in gen_scope."""
    f = _resolved(f)

    @contextlib.contextmanager
    @functools.wraps(f)
    def cm(*a, **k):
        g = f(*a, **k)
        next(g)                                           # the part before the yield
        try:
            yield
        except BaseException:
            try:
                next(g, None)                             # the part after the yield runs on every way out
            except ToolFail:
                pass
            raise
        else:
            try:
                next(g, None)
            except ToolFail as e:
                current().flag(e.kind, e.message)
    return cm


scope = _decorator("scope", _scope)


def _adapter(f, opts):
    name = f.__name__

    @functools.wraps(f)
    def call(*a, **k):
        return getattr(current().adapters, name)(*a, **k)
    return call


adapter = _decorator("adapter", _adapter)


# ---- ops ---------------------------------------------------------------------------------------
class _Request:
    def __init__(self, method, base, path, opts):
        self.method, self.base, self.path, self.opts = method, base, path, opts


def _verb(method):
    return lambda base, path, **opts: _Request(method, base, path, opts)


get, post, put, delete = _verb("GET"), _verb("POST"), _verb("PUT"), _verb("DELETE")


class Service:
    """What a tool file says about one service. `var` is the module variable that holds it (set by direct.load)."""
    def __init__(self, name, bases=None, config=None, auth=None, timeout=10, errors=None, error_text=None):
        self.name, self.bases, self.config, self.auth = name, bases or {}, config or {}, auth
        self.timeout, self.errors, self.error_text, self.var = timeout, errors or {}, error_text, None

    def _op(self, f, opts):
        returns = f.__annotations__.get("return", Json)
        item = None
        if isinstance(returns, tuple) and returns[0] == "Stream":
            item, extra = returns[1], {"stream": "sse"}
        else:
            extra = {}

        @functools.wraps(f)
        def call(*a, **k):
            req = f(*a, **k)
            o = {**extra, **req.opts}
            return current().op(req.method, req.base, req.path, item if item is not None else returns, **o)
        return call

    def op(self, f=None, **opts):
        mk = lambda f: _tag(self._op(f, opts), "op", f, opts)
        return mk(f) if f is not None else mk

    def adapter(self, f=None, **opts):
        mk = lambda f: _tag(_adapter(f, opts), "adapter", f, opts)
        return mk(f) if f is not None else mk


def _tag(g, kind, f, opts):
    g.tooldef = {"kind": kind, "name": f.__name__, "opts": opts}
    return g


def service(name, **kw):
    return Service(name, **kw)


def bearer(secret_ref):
    return ("bearer", secret_ref)


def secret(name):
    return ("secret", name)


# ---- statements --------------------------------------------------------------------------------
def fail(kind, message="", status=None):
    raise ToolFail(kind, message, status)


def flag(kind, message):
    current().flag(kind, message)


def note(text):
    current().note(text)


def emit(item):
    current().emitted.append(item)


def every(interval, timeout):
    return current().every(interval, timeout)


# ---- stores ------------------------------------------------------------------------------------
class _Store(StoreDecl):
    """The same declaration the generated module makes; the operations go to the current context's binding."""
    def __init__(self, name, tp, default=None, per=None, best_effort=False):
        super().__init__(name, tp, default, None, best_effort)
        self.per_service = per                          # the service object; direct.load sets .per to its variable name

    def get(self):
        return current().store(self).get()

    def set(self, value):
        current().store(self).set(value)

    def append(self, item):
        current().store(self).append(item)


def store(name, tp, default=None, per=None, best_effort=False):
    return _Store(name, tp, default, per, best_effort)


# ---- display hints: a surface may ignore them, so they only keep their values --------------------
class H(dict):
    def __init__(self, **kw):
        super().__init__(kw)


class P(dict):
    def __init__(self, **kw):
        super().__init__(kw)


# Python built-ins that a tool file may import from tooldef: the same objects, not copies
enumerate, len, str, int, any, all, min, max = (builtins.enumerate, builtins.len, builtins.str, builtins.int,
                                                builtins.any, builtins.all, builtins.min, builtins.max)
sum = rt._sum                       # the built-in, and the result stays in the safe range (R80)

__all__ = ["enumerate", "sum", "len", "str", "int", "any", "all", "min", "max", "Entry", "H", "Json", "Literal", "P", "Path", "Record", "Res", "Result", "Secret", "Stream", "Tick", "adapter",
           "attempt", "bearer", "coalesce", "delete", "emit", "entries", "every", "fail", "flag", "fn", "get", "ints",
           "iso_date", "json_int", "note", "pad", "part", "post", "put", "scope", "secret", "service", "setting", "sort_by", "sqrt", "store",
           "tool", "unique"]
