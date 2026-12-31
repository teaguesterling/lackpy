"""Stage a, part 1: read tool source files into definitions (no import, no execution)."""
import ast, pathlib, sys
from dataclasses import dataclass, field

from .toplevel import check_toplevel

BUILTINS_PURE = {"len", "str", "int", "any", "all", "min", "max", "sum", "unique", "sort_by", "ints", "pad",
                 "iso_date", "enumerate", "entries", "coalesce", "json_int", "sqrt"}
STMT_FUNCS = {"fail", "flag", "note"}          # statement-level forms
SPECIAL = {"attempt", "every", "part", "get", "post", "put", "delete", "secret", "bearer", "service", "store"}
TOOLDEF_NAMES = BUILTINS_PURE | STMT_FUNCS | SPECIAL
# keys of Annotated[T, P(...)] on a parameter. "name" is checked as an identifier; setting, default, required are not hints.
PARAM_META = frozenset({"help", "pattern", "min", "max", "label", "unit", "name"})
EFFECT_ORDER = {"read": 0, "infer": 1, "control": 2}


@dataclass
class Def:
    kind: str                 # tool fn scope adapter op record service
    name: str
    node: ast.AST
    opts: dict = field(default_factory=dict)
    module: str = "main"


@dataclass
class Defs:
    defs: dict = field(default_factory=dict)       # name -> Def, in source order
    problems: list = field(default_factory=list)   # (line, message) found while loading
    toplevel: list = field(default_factory=list)   # (module, line, message): a top-level form not on the closed list (R90)
    trees: dict = field(default_factory=dict)      # module name -> the parsed tree that the check saw; the direct run runs these
    bound: dict = field(default_factory=dict)      # name -> (module, how): each top-level binding, a definition, an import or an assignment (R99)

    def of(self, kind):
        return [d for d in self.defs.values() if d.kind == kind]

    def get(self, name):
        return self.defs.get(name)


def _deco(d):
    """decorator node -> (name, options dict). `@dev.op(effect="control")` gives ("op", {...})."""
    call = d if isinstance(d, ast.Call) else None
    f = call.func if call else d
    name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
    opts = {}
    if call:
        for k in call.keywords:
            try:
                opts[k.arg] = ast.literal_eval(k.value)
            except ValueError:
                opts[k.arg] = k.value
    return name, opts


TYPING_NAMES = {"Annotated", "Literal"}     # R99: the names of `typing` that the spec and the fitted tool files use


def _tooldef_exports():
    from . import lang
    return set(lang.__all__)                # R99: the names that a tool file may take from tooldef


def _add(defs, tree, modname, load_sibling):
    defs.trees[modname] = tree
    defs.toplevel += [(modname, line, msg) for line, msg in check_toplevel(tree)]

    def claim(name, node, how, origin=None):
        """R99: a definition, an import and an assignment each bind a top-level name; a second binding is refused. The same name
        imported again from one module is one binding, and a name taken from a sibling is the sibling's own binding."""
        old = defs.bound.get(name)
        if old is None:
            defs.bound[name] = (modname if origin is None else origin, how)
            return True
        if how == "import" and (old[1] == "import" and old[0] == origin or old[0] == origin):
            return True
        if old[1] == "def" and how == "def":
            defs.problems.append((node.lineno, f"{name!r} is already defined in {old[0]}.py; "
                                  "a second top-level definition of one name is refused (R97)"))
        else:
            defs.problems.append((node.lineno, f"{name!r} is already bound in {old[0]}.py ({old[1]}) and is bound again here ({how}); "
                                  "a top-level name is bound once (R99)"))
        return False

    def put(name, d, node):
        if claim(name, node, "def"):
            defs.defs[name] = d

    for st in tree.body:
        if isinstance(st, ast.ImportFrom):
            if st.module == "tooldef" or st.module == "typing":
                ok = _tooldef_exports() if st.module == "tooldef" else TYPING_NAMES
                for a in st.names:
                    if a.name not in ok:
                        defs.problems.append((st.lineno, f"from {st.module} import {a.name}: a tool file takes only the names that the "
                                              f"spec names from {st.module} (R99)"))
                    else:
                        claim(a.asname or a.name, st, "import", origin=st.module)
                continue
            if st.level or not st.module:
                continue                                   # check_toplevel reports a relative import
            if st.module in sys.stdlib_module_names or st.module in sys.builtin_module_names:
                defs.problems.append((st.lineno, f"import of {st.module!r}: a sibling file may not take the name of a standard module"))
                continue
            sib = load_sibling(st.module)
            if sib is None:
                defs.problems.append((st.lineno, f"import of {st.module!r}: only tooldef and sibling tool files are allowed"))
            else:
                if st.module not in defs._seen:
                    defs._seen.add(st.module)
                    _add(defs, sib, st.module, load_sibling)
                for a in st.names:
                    if a.name in defs.bound:                # the sibling's binding, taken whole: not a second binding
                        defs.bound.setdefault(a.name, (st.module, "import"))
        elif isinstance(st, ast.Import):
            defs.problems.append((st.lineno, "import of a module: only 'from tooldef import' and sibling tool files are allowed"))
        elif isinstance(st, ast.ClassDef):
            is_settings = any(isinstance(b, ast.Name) and b.id == "Settings" for b in st.bases)       # R94
            put(st.name, Def("settings" if is_settings else "record", st.name, st, {}, modname), st)
        elif isinstance(st, ast.FunctionDef):
            kind, opts = "plain", {}
            for d in st.decorator_list:
                n, o = _deco(d)
                if n in ("tool", "fn", "scope", "adapter", "op"):
                    kind, opts = n, o
            put(st.name, Def(kind, st.name, st, opts, modname), st)
        elif isinstance(st, ast.Assign) and isinstance(st.value, ast.Call) \
                and getattr(st.value.func, "id", "") == "service":
            name = st.targets[0].id
            put(name, Def("service", name, st, {}, modname), st)
        elif isinstance(st, ast.Assign) and isinstance(st.value, ast.Call) and len(st.targets) == 1 \
                and isinstance(st.targets[0], ast.Name) and getattr(st.value.func, "id", "") in ("secret", "bearer"):
            claim(st.targets[0].id, st, "assign")
        elif isinstance(st, ast.Assign) and isinstance(st.value, ast.Call) \
                and getattr(st.value.func, "id", "") == "store":
            name = st.targets[0].id
            put(name, Def("store", name, st, {}, modname), st)


def _load(tree, modname, load_sibling):
    defs = Defs()
    defs._seen = set()
    _add(defs, tree, modname, load_sibling)
    return defs


def load_source(text, siblings=None, name="main"):
    siblings = siblings or {}
    return _load(ast.parse(text), name, lambda m: ast.parse(siblings[m]) if m in siblings else None)


def load_file(path):
    path = pathlib.Path(path)

    def sib(m):
        p = path.parent / f"{m}.py"
        return ast.parse(p.read_text()) if p.exists() else None
    return _load(ast.parse(path.read_text()), path.stem, sib)


# ---- types ------------------------------------------------------------------------------
@dataclass(frozen=True)
class Ty:
    kind: str                 # name | opt | list | dict | lit | stream | result | entry | tick | none
    arg: object = None        # name string, inner Ty, or tuple of literal values

    def __str__(self):
        k = self.kind
        if k == "name": return self.arg
        if k == "opt": return f"{self.arg} | None"
        if k in ("list", "stream", "result", "entry"): return f"{k.capitalize() if k != 'list' else 'list'}[{self.arg}]"
        if k == "dict": return f"dict[str, {self.arg}]"
        if k == "lit": return "Literal[" + ", ".join(repr(a) for a in self.arg) + "]"
        return k


def parse_type(n):
    """annotation node -> (Ty, meta dict from Annotated[..., P(...)])."""
    if n is None:
        return None, {}
    if isinstance(n, ast.Subscript) and getattr(n.value, "id", "") == "Annotated":
        if not isinstance(n.slice, ast.Tuple) or not n.slice.elts:        # F1, R106: Annotated[T] has no metadata and Annotated[()] has no type; the checker says what is wrong
            return Ty("name", ast.unparse(n)), {}
        ty, _ = parse_type(n.slice.elts[0])
        meta = {}
        for extra in n.slice.elts[1:]:
            if isinstance(extra, ast.Call):
                for k in extra.keywords:
                    try:
                        meta[k.arg] = ast.literal_eval(k.value)
                    except ValueError:
                        meta[k.arg] = ast.unparse(k.value)
        return ty, meta
    if isinstance(n, ast.BinOp) and isinstance(n.op, ast.BitOr):
        l, _ = parse_type(n.left)
        r, _ = parse_type(n.right)
        if r == Ty("none"):
            return Ty("opt", l), {}
        if l == Ty("none"):
            return Ty("opt", r), {}
        return Ty("name", ast.unparse(n)), {}
    if isinstance(n, ast.Constant) and n.value is None:
        return Ty("none"), {}
    if isinstance(n, ast.Name):
        return Ty("name", n.id), {}
    if isinstance(n, ast.Subscript):
        head = getattr(n.value, "id", "")
        if head == "Literal":
            els = n.slice.elts if isinstance(n.slice, ast.Tuple) else [n.slice]
            if all(isinstance(e, ast.Constant) or (isinstance(e, ast.UnaryOp) and isinstance(e.op, ast.USub)
                                                   and isinstance(e.operand, ast.Constant)) for e in els):
                return Ty("lit", tuple(ast.literal_eval(e) for e in els)), {}      # a call, a name or a list: the type stays an unknown name
        if head == "dict":
            return Ty("dict", parse_type(n.slice.elts[1])[0]), {}
        if head in ("list", "Stream", "Result"):
            return Ty(head.lower(), parse_type(n.slice)[0]), {}
    return Ty("name", ast.unparse(n)), {}


def int_arg_form(text):
    """The declared type of a tool parameter as text -> "int" or "list[int]" (an `| None` is allowed), else None. R98 F4: those
    arguments are checked against the safe range at the call."""
    t = (text or "").replace(" ", "")
    for tail in ("|None",):
        t = t[:-len(tail)] if t.endswith(tail) else t
    return t if t in ("int", "list[int]") else None


def params_of(fn):
    """FunctionDef -> list of (name, Ty, default node or None, meta)."""
    a = fn.args
    pos = a.posonlyargs + a.args
    defaults = [None] * (len(pos) - len(a.defaults)) + list(a.defaults)
    out = []
    for arg, d in zip(pos, defaults):
        ty, meta = parse_type(arg.annotation)
        out.append((arg.arg, ty, d, meta))
    return out


def record_fields(rec):
    out = []
    for st in rec.node.body:
        if isinstance(st, ast.AnnAssign):
            ty, meta = parse_type(st.annotation)
            out.append((st.target.id, ty, st.value, meta))
    return out


def settings_fields(d):
    """settings Def -> [dict(field, ty, default node or None, name, env, ok)] for `f: Annotated[T, S(name, env=)] = default` (R94).
    `ok` is False for a field that does not have that form; the checker says why."""
    out = []
    for st in d.node.body:
        if not isinstance(st, ast.AnnAssign) or not isinstance(st.target, ast.Name):
            continue
        a, name, env, ok = st.annotation, None, None, False
        if isinstance(a, ast.Subscript) and getattr(a.value, "id", "") == "Annotated" and isinstance(a.slice, ast.Tuple) \
                and len(a.slice.elts) == 2 and isinstance(a.slice.elts[1], ast.Call) and callee(a.slice.elts[1]) == "S":
            c = a.slice.elts[1]
            kw = {k.arg: k.value for k in c.keywords}
            nm = c.args[0] if len(c.args) == 1 else None
            name = nm.value if isinstance(nm, ast.Constant) and isinstance(nm.value, str) else None
            env = kw["env"].value if isinstance(kw.get("env"), ast.Constant) else None
            ok = name is not None and set(kw) <= {"env"} and len(c.args) == 1
            ty = parse_type(a.slice.elts[0])[0]
        else:
            ty = parse_type(a)[0]
        out.append({"field": st.target.id, "ty": ty, "default": st.value, "name": name, "env": env, "ok": ok, "node": st})
    return out


def data_names(defs):
    """The names a data type may use: every definition except a settings class, which is a parameter and nothing else (R94)."""
    return {n for n, d in defs.defs.items() if d.kind != "settings"}


def callee(call):
    """name of a plain call target: f(...) -> 'f'; x.m(...) -> None."""
    return call.func.id if isinstance(call, ast.Call) and isinstance(call.func, ast.Name) else None


def attempted(call):
    """attempt(f, a, k=v) -> the call f(a, k=v) that attempt makes (R75); anything else -> None."""
    if callee(call) == "attempt" and call.args and isinstance(call.args[0], ast.Name):
        return ast.copy_location(ast.Call(func=call.args[0], args=call.args[1:], keywords=call.keywords), call)
    return None


def calls_in(node):
    """Every call in node, and for attempt(f, ...) also the call of f that it makes, so effects and closures see it."""
    out = []
    for n in ast.walk(node):
        if isinstance(n, ast.Call):
            out.append(n)
            if (a := attempted(n)) is not None:
                out.append(a)
    return out


def body_of(fn):
    b = fn.body
    if b and isinstance(b[0], ast.Expr) and isinstance(getattr(b[0], "value", None), ast.Constant) \
            and isinstance(b[0].value.value, str):
        return b[1:]
    return b


def docstring(fn):
    return ast.get_docstring(fn) or ""


# ---- type text that is pasted into generated code ---------------------------------------------------
SAFE_TYPE_NAMES = {"str", "int", "float", "bool", "bytes", "list", "dict", "Path", "Secret", "Json", "Literal", "Stream", "Result"}


def safe_type(text, known=()):
    """True if `text` is a type expression made only of data type names, the record names in `known`, [], |, and
    literal strings, ints or None. A generated module pastes the type text, so anything else must not reach it."""
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError:
        return False
    for n in ast.walk(tree):
        if isinstance(n, ast.Name):
            if n.id not in SAFE_TYPE_NAMES and n.id not in known:
                return False
        elif isinstance(n, ast.Constant):
            if not (n.value is None or type(n.value) in (str, int)):
                return False
        elif isinstance(n, ast.BinOp):
            none = lambda x: isinstance(x, ast.Constant) and x.value is None
            if not isinstance(n.op, ast.BitOr) or not (none(n.left) or none(n.right)):      # 4.6, R81: no union other than T | None
                return False
        elif not isinstance(n, (ast.Expression, ast.Subscript, ast.Tuple, ast.Load, ast.BitOr)):
            return False
    return True


def literal_value(node):
    """the value of a literal node (what ast.literal_eval accepts), else ValueError. A generated module pastes repr(value)."""
    try:
        return ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError) as e:
        raise ValueError(f"not a literal: {ast.unparse(node)[:60]!r}") from e


# ---- op path and option expressions: a small closed set of nodes, only the op's parameters as names ----------
OP_EXPR_CALLS = {"part", "str", "int", "len", "coalesce", "ints", "pad"}
OP_EXPR_NODES = (ast.Constant, ast.Name, ast.JoinedStr, ast.FormattedValue, ast.Dict, ast.List, ast.Tuple, ast.Subscript,
                 ast.Attribute, ast.Compare, ast.BoolOp, ast.UnaryOp, ast.BinOp, ast.IfExp, ast.Call, ast.keyword, ast.Load,
                 ast.operator, ast.boolop, ast.unaryop, ast.cmpop)


def unsafe_op_expr(node, names):
    """None if `node` may be pasted into a generated op, else the reason. Names are the op's parameters; calls are a short list;
    no attribute starts with an underscore."""
    heads = {id(n.func) for n in ast.walk(node) if isinstance(n, ast.Call)}        # the called name is checked at the call
    for n in ast.walk(node):
        if not isinstance(n, OP_EXPR_NODES):
            return f"{type(n).__name__} is not allowed in an op expression"
        if isinstance(n, ast.Name) and n.id not in names and id(n) not in heads:
            return f"name {n.id!r} is not a parameter of the op"
        if isinstance(n, ast.Attribute) and n.attr.startswith("_"):
            return f"attribute {n.attr!r} is not allowed"
        if isinstance(n, ast.Call) and not (isinstance(n.func, ast.Name) and n.func.id in OP_EXPR_CALLS):
            return "an op expression may call only " + ", ".join(sorted(OP_EXPR_CALLS))
        if isinstance(n, ast.Call) and any(k.arg is None for k in n.keywords):
            return "star arguments are not allowed"
    return None


# ---- names a generated module already uses: a definition may not take one ----------------------------------------
def _rt_names():
    import builtins
    out = set(dir(builtins)) | {"_ERRORS", "_TIMEOUT", "_ERROR_TEXT", "_UNSET", "_PARAMS", "_SETTINGS", "_ADAPTERS", "TOOL", "run", "ctx"}
    for st in ast.parse(pathlib.Path(__file__).with_name("rt.py").read_text()).body:
        if isinstance(st, (ast.FunctionDef, ast.ClassDef)):
            out.add(st.name)
        elif isinstance(st, ast.Assign):
            out |= {t.id for t in st.targets if isinstance(t, ast.Name)}
        elif isinstance(st, (ast.Import, ast.ImportFrom)):
            out |= {(a.asname or a.name).split(".")[0] for a in st.names}
    return frozenset(out)


RESERVED_NAMES = _rt_names()
FREE_BUILTINS = {"list", "dict", "tuple", "bool", "float", "range", "sorted", "abs", "round", "zip"}     # pure builtins a body may name


# ---- stores: one kind, get / set / append ------------------------------------------------
STORE_OPS = {"get": ("read", 0), "set": ("control", 1), "append": ("control", 1)}      # op -> (kind, argument count); the first is not an effect (R78)


def store_info(d):
    """store Def -> dict(var, name, ty, default node or None, per service name or None, best_effort bool). Shape problems are the checker's."""
    call = d.node.value
    kws = {k.arg: k.value for k in call.keywords}
    name = call.args[0].value if call.args and isinstance(call.args[0], ast.Constant) else None
    ty = parse_type(call.args[1])[0] if len(call.args) > 1 else None
    per = kws["per"].id if isinstance(kws.get("per"), ast.Name) else None
    be = kws.get("best_effort")
    return {"var": d.name, "name": name, "ty": ty, "default": kws.get("default"), "per": per,
            "best_effort": isinstance(be, ast.Constant) and be.value is True}


def store_call(defs, call):
    """`saved.get()` -> (store Def, "get"); anything else -> None."""
    f = call.func if isinstance(call, ast.Call) else None
    if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name):
        d = defs.get(f.value.id)
        if d is not None and d.kind == "store":
            return d, f.attr
    return None


def store_calls_in(defs, node):
    return [sc for c in calls_in(node) for sc in [store_call(defs, c)] if sc]


# ---- effect (computed) ---------------------------------------------------------------------
def op_effect(d):
    if "effect" in d.opts:
        return d.opts["effect"]
    call = body_of(d.node)[0].value if body_of(d.node) and isinstance(body_of(d.node)[0], ast.Return) else None
    return "read" if callee(call) == "get" else "control"


def effect_of(defs, name, _seen=None):
    """Highest effect of the ops and adapters a definition calls. None if it calls nothing effectful.
    A store is not a device, so a store call adds nothing (R78)."""
    _seen = _seen if _seen is not None else set()
    d = defs.get(name)
    if d is None or name in _seen:
        return None
    _seen.add(name)
    if d.kind == "op":
        return op_effect(d)
    if d.kind == "adapter":
        return d.opts.get("effect", "read")
    best = None
    for c in calls_in(d.node):
        n = callee(c)
        e = effect_of(defs, n, _seen) if n else None
        if e is not None and (best is None or EFFECT_ORDER[e] > EFFECT_ORDER[best]):
            best = e
    if d.kind == "scope" or d.kind == "tool":
        pass
    return best


def is_effectful(defs, name, _seen=None):
    """True for an op, adapter, tool, scope, or a helper that calls one."""
    _seen = _seen if _seen is not None else set()
    d = defs.get(name)
    if d is None or name in _seen:
        return False
    _seen.add(name)
    if d.kind in ("op", "adapter", "tool", "scope"):
        return True
    if d.kind == "fn":
        return any(is_effectful(defs, callee(c), _seen) for c in calls_in(d.node) if callee(c)) \
            or bool(store_calls_in(defs, d.node))
    return False
