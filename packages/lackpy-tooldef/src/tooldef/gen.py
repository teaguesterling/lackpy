"""Stage d: IR -> one runnable Python module per tool (standard library only; the runtime in rt.py is pasted at the top)."""
import ast, keyword, pathlib, sys, itertools, types

from .ir import dict_to_node
from .source import int_arg_form, safe_type, literal_value, unsafe_op_expr, RESERVED_NAMES, FREE_BUILTINS, TOOLDEF_NAMES

RT = pathlib.Path(__file__).with_name("rt.py").read_text()
OP_OPTIONS = ("query", "json", "multipart", "headers", "timeout", "unwrap", "unwrap_optional", "stream", "done")


def _name(n, ctx=None):
    return ast.Name(id=n, ctx=ctx or ast.Load())


def _call(f, args=(), kws=()):
    return ast.Call(func=f, args=list(args), keywords=list(kws))


def _ctx_attr(*path):
    n = _name("ctx")
    for p in path:
        n = ast.Attribute(value=n, attr=p, ctx=ast.Load())
    return n


class Lower(ast.NodeTransformer):
    """Rewrite tooldef constructs into plain Python that runs on rt."""

    def __init__(self, kinds):
        self.kinds = kinds          # name -> kind of every definition in the closure

    def visit_BinOp(self, node):
        self.generic_visit(node)
        name = {ast.Add: "_add", ast.Sub: "_sub", ast.Mult: "_mul", ast.FloorDiv: "_floordiv", ast.Mod: "_mod", ast.Div: "_div"}.get(type(node.op))
        return _call(_name(name), [node.left, node.right]) if name else node

    def visit_Call(self, node):
        self.generic_visit(node)
        f = node.func
        if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and self.kinds.get(f.value.id) == "store":
            f.value = _call(_ctx_attr("store"), [f.value])           # saved.get() -> ctx.store(saved).get()
            return node
        if isinstance(f, ast.Name):
            kind = self.kinds.get(f.id)
            if kind in ("op", "fn", "tool", "scope"):
                node.args = [_name("ctx")] + node.args
            elif kind == "adapter":
                node.func = _call(_ctx_attr("adapter"), [ast.Constant(f.id)])          # R95: ctx.adapter("name") is the guarded call
            elif f.id == "sum":
                node.func = _name("_sum")
            elif f.id == "every":
                node.func = _ctx_attr("every")
            elif f.id == "attempt":                          # R75: attempt(f, a) -> attempt(f, ctx, a); an adapter hangs on ctx
                f0 = node.args[0]
                if self.kinds.get(f0.id) == "adapter":
                    node.args[0] = _call(_ctx_attr("adapter"), [ast.Constant(f0.id)])
                else:
                    node.args.insert(1, _name("ctx"))
        return node

    def visit_Expr(self, node):
        self.generic_visit(node)
        v = node.value
        if isinstance(v, ast.Call) and isinstance(v.func, ast.Name):
            n = v.func.id
            if n == "fail":
                return ast.Raise(exc=_call(_name("ToolFail"), v.args, v.keywords), cause=None)
            if n == "flag":
                return ast.Expr(_call(_ctx_attr("flag"), v.args))
            if n == "note":
                return ast.Expr(_call(_ctx_attr("note"), v.args))
        return node

    def visit_AnnAssign(self, node):
        self.generic_visit(node)
        if node.value is None:
            return ast.Pass()
        return ast.Assign(targets=[node.target], value=node.value, lineno=1)


def _stmts(dicts, lower):
    out = []
    for d in dicts:
        raw = dict_to_node(d)
        for x in ast.walk(raw):
            if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Store) and x.id in RESERVED_NAMES:
                raise ValueError(f"a body binds {x.id!r}, a Python builtin or a name the generated module uses")
            if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Load) and x.id in RESERVED_NAMES - FREE_BUILTINS - TOOLDEF_NAMES:
                raise ValueError(f"a body loads {x.id!r}, a name the generated module uses")
            if isinstance(x, ast.AnnAssign) and x.value is None:
                raise ValueError("a body has an annotation without a value")
        n = lower.visit(raw)
        out.append(n)
    return out


def _unparse_all(stmts, indent="    "):
    mod = ast.fix_missing_locations(ast.Module(stmts or [ast.Pass()], []))
    return "\n".join(indent + line if line else line for line in ast.unparse(mod).splitlines())


def _signature(ir_params, defaults):
    parts = ["ctx"]
    for p in ir_params:
        d = defaults.get(p["name"])
        if d is None:
            parts.append(p["name"])
        else:
            parts.append(f"{p['name']}={literal_value(dict_to_node(d))!r}")
    return ", ".join(parts)


def gen_record(d, known):
    for f in d["fields"]:
        if not safe_type(f["type"], known):
            raise ValueError(f"record {d['name']}.{f['name']}: unsafe type {f['type']!r}")
    lines = [f"class {d['name']}(Record):"]
    for f in d["fields"]:
        dflt = f" = {literal_value(dict_to_node(f['default']))!r}" if f["default"] is not None else ""
        lines.append(f"    {f['name']}: {f['type']}{dflt}")
    return "\n".join(lines + (["    pass"] if len(lines) == 1 else []))


def gen_store(d, known):
    if not safe_type(d["type"], known):
        raise ValueError(f"store {d['name']}: unsafe type {d['type']!r}")
    if not isinstance(d["best_effort"], bool):
        raise ValueError(f"store {d['name']}: best_effort is a bool, not {d['best_effort']!r}")
    default = repr(literal_value(dict_to_node(d["default"]))) if d["default"] is not None else "None"
    return f"{d['name']} = StoreDecl({d['store']!r}, {d['type']}, {default}, {d['per']!r}, {d['best_effort']!r})"


def gen_op(d, lower, known):
    names = {p["name"] for p in d["params"]}
    path_node = dict_to_node(d["path_node"])
    exprs = [path_node] + [dict_to_node(v) for v in d["options"].values()]
    for e in exprs:
        why = unsafe_op_expr(e, names)
        if why:
            raise ValueError(f"op {d['name']}: {why}")
    path = path_node
    if isinstance(path, ast.JoinedStr):
        path.values = [ast.FormattedValue(value=_call(_name("q"), [v.value]), conversion=-1) if isinstance(v, ast.FormattedValue) else v
                       for v in path.values]
    returns = d["returns"]
    if not safe_type(returns, known):
        raise ValueError(f"op {d['name']}: unsafe return type {returns!r}")
    opts = {k: lower.visit(dict_to_node(v)) for k, v in d["options"].items()}
    unknown = set(opts) - set(OP_OPTIONS)
    if unknown:
        raise ValueError(f"{d['name']}: unknown op option {sorted(unknown)}")
    if returns.startswith("Stream["):
        returns = returns[len("Stream["):-1]
        opts.setdefault("stream", ast.Constant("sse"))
    kws = ", ".join(f"{k}={ast.unparse(v)}" for k, v in opts.items())
    args = ", ".join(["ctx"] + [p["name"] for p in d["params"]])
    return (f"def {d['name']}({args}):\n    return ctx.op({d['method']!r}, {d['base']!r}, {ast.unparse(ast.fix_missing_locations(path))}, "
            f"{returns}{', ' + kws if kws else ''})")


def gen_fn(d, lower):
    body = _stmts(d["body"], lower)
    return f"def {d['name']}({_signature(d['params'], d['defaults'])}):\n" + _unparse_all(body)


def gen_scope(d, lower):
    stmts = _stmts(d["body"], lower)
    i = next(k for k, s in enumerate(stmts) if isinstance(s, ast.Expr) and isinstance(s.value, ast.Yield))     # R76
    pre, post = stmts[:i], stmts[i + 1:]
    head = f"@contextlib.contextmanager\ndef {d['name']}({_signature(d['params'], d['defaults'])}):"
    body = _unparse_all(pre) + "\n    def _after():\n" + _unparse_all(post, "        ") + "\n"
    tail = ("    try:\n        yield\n    except BaseException:\n"
            "        try:\n            _after()\n        except ToolFail:\n            pass\n        raise\n"
            "    else:\n        try:\n            _after()\n        except ToolFail as e:\n            ctx.flag(e.kind, e.message)\n")
    return head + "\n" + body + tail


def _ident(n, what, kind):
    """Every name that generate() writes into source passes here first. kind: def (tool, fn, scope, op, store, record),
    param, field. A field may be called id (a class attribute); a def or a parameter may not take a builtin or a generated name."""
    if not (isinstance(n, str) and n.isascii() and n.isidentifier()) or keyword.iskeyword(n) or (n.startswith("__") and n.endswith("__")):
        raise ValueError(f"{what} name {n!r} is not a plain identifier")
    if kind in ("def", "param") and n in RESERVED_NAMES:
        raise ValueError(f"{n!r} is a Python builtin or a name the generated module uses")


def _check_names(t, defs):
    _ident(t["name"], "tool", "def")
    for p in t["params"]:
        _ident(p["name"], "parameter", "param")
    for key, d in defs.items():
        for n in (key, d["name"]):
            _ident(n, d["kind"], "def")
            if d["kind"] == "fn" and n.startswith("_"):
                raise ValueError(f"fn name {n!r} starts with an underscore; the generated module uses those")
        for p in d.get("params", ()):
            _ident(p["name"], "parameter", "param")
        for f in d.get("fields", ()):
            _ident(f["name"], "field", "field")


def generate(t):
    """tool IR -> source text of a module with run(svc, adapters, settings=None, clock=None, sleep=None, stores=None, **params)."""
    if t.get("targets") is not None and "python" not in t["targets"]:            # R70
        raise ValueError(f"tool {t.get('name')!r} does not list the target 'python' (its targets: {sorted(t['targets'])}); "
                         "the Python generator writes nothing for it")
    if t.get("check") != []:
        raise ValueError(f"{t.get('name')}: generate() needs a tool whose check passed; check said {t.get('check')!r}")
    defs = t["defs"]
    _check_names(t, defs)
    kinds = {n: d["kind"] for n, d in defs.items()}
    kinds[t["name"]] = "tool"
    lower = Lower(kinds)
    parts = [RT, "\n# ---- generated from tool IR: " + t["name"] + " ----"]
    svc = next((d for d in defs.values() if d["kind"] == "service"), None)
    errors, timeout, error_text = {}, 10, None
    if svc:
        kw = {k["arg"]: k["value"] for k in svc["node"]["keywords"]}
        errors = ast.literal_eval(ast.unparse(dict_to_node(kw["errors"]))) if "errors" in kw else {}
        timeout = ast.literal_eval(ast.unparse(dict_to_node(kw["timeout"]))) if "timeout" in kw else 10
        error_text = ast.literal_eval(ast.unparse(dict_to_node(kw["error_text"]))) if "error_text" in kw else None
    adapters = {n: (tuple(sorted(d["opts"].get("errors") or ())), bool(d["opts"].get("scope"))) for n, d in defs.items() if d["kind"] == "adapter"}
    parts.append(f"_ERRORS = {errors!r}\n_TIMEOUT = {timeout!r}\n_ERROR_TEXT = {error_text!r}\n_ADAPTERS = {adapters!r}")
    for d in sorted((d for d in defs.values() if d["kind"] in ("record", "settings")), key=lambda d: d["order"]):
        parts.append(gen_record(d, set(defs)))
    for d in defs.values():
        if d["kind"] == "store":
            parts.append(gen_store(d, set(defs)))
    for d in defs.values():
        if d["kind"] == "op":
            parts.append(gen_op(d, lower, set(defs)))
        elif d["kind"] == "fn":
            parts.append(gen_fn(d, lower))
        elif d["kind"] == "scope":
            parts.append(gen_scope(d, lower))
    name = t["name"]
    if t["native"]:
        parts.append(f"def {name}(ctx, **_):\n    raise ToolFail('native', 'header-only tool: the body is hand-written per target')")
    else:
        parts.append(f"def {name}({_signature(t['params'], {})}):\n" + _unparse_all(_stmts(t["body"], lower)))
    spec = [(p["name"], p["required"], p["default"]) for p in t["params"]]
    int_args = [(p["name"], int_arg_form(p.get("type"))) for p in t["params"] if int_arg_form(p.get("type"))]
    sets = ", ".join(f"{p['name']!r}: ({p['settings']}, {tuple((f['name'], f['setting'], literal_value(dict_to_node(f['default']))) for f in defs[p['settings']]['fields'])!r})"
                     for p in t["params"] if "settings" in p)
    parts.append(f'''_PARAMS = {spec!r}
_SETTINGS = {{{sets}}}
_INT_ARGS = {int_args!r}
TOOL = {t["name"]!r}


def run(svc, adapters=None, settings=None, clock=None, sleep=None, stores=None, **params):
    ctx = Ctx(svc, adapters, settings, _ERRORS, _TIMEOUT, stores=stores, error_text=_ERROR_TEXT, adapter_spec=_ADAPTERS, **{{k: v for k, v in (("clock", clock), ("sleep", sleep)) if v}})
    kw = {{}}
    for pname, required, default in _PARAMS:
        if pname in params:
            kw[pname] = params.pop(pname)
            if pname in _SETTINGS and isinstance(kw[pname], dict):
                kw[pname] = _SETTINGS[pname][0](**kw[pname])
        elif pname in _SETTINGS:
            cls, fields = _SETTINGS[pname]
            kw[pname] = cls(**{{f: ctx.setting(n, d) for f, n, d in fields}})
        elif required:
            raise TypeError(f"missing argument {{pname!r}}")
        else:
            kw[pname] = default
    if params:
        raise TypeError(f"unknown arguments {{sorted(params)}}")
    try:
        check_args(kw, _INT_ARGS)
        out = {name}(ctx, **kw)
        if isinstance(out, types.GeneratorType):
            out = list(out)
    except IndexError as e:
        raise ToolFail("index", str(e))
    except (ZeroDivisionError, RangeFail) as e:
        raise ToolFail("value", str(e))
    except ValueError as e:
        if not empty_separator(e):       # R112: only split("") in the tool's own code
            raise
        raise ToolFail("value", str(e))
    return {{"value": out, "json": to_json(out), "flags": ctx.flags, "notes": ctx.notes}}
''')
    return "\n\n".join(parts)


_counter = itertools.count()


def load_module(src):
    name = f"_tooldef_gen_{next(_counter)}"
    m = types.ModuleType(name)
    sys.modules[name] = m
    exec(compile(src, f"<{name}>", "exec"), m.__dict__)
    return m
