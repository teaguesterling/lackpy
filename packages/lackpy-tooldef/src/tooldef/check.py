"""Stage a, part 2: check. lackpy-lang's validate, then a tooldef tier (subset, eager-coalesce, optional-access, effect).

The type pass is best effort: an expression whose type it cannot work out is skipped, never refused.
"""
import ast, keyword
from dataclasses import dataclass

from lackpy.lang import validate

from .toplevel import type_form
from .source import (Defs, Ty, TOOLDEF_NAMES, EFFECT_ORDER, attempted, body_of, callee, calls_in, effect_of,
                     is_effectful, params_of, parse_type, record_fields, store_call, store_calls_in, store_info,
                     STORE_OPS, safe_type, literal_value, unsafe_op_expr, RESERVED_NAMES, PARAM_META, FREE_BUILTINS, settings_fields,
                     data_names)

# Error kinds that only the runtime makes (spec 8.5.2). A tool may raise one with fail; a service map or an adapter may not use one
# of these names for something else. `locked` is not here: it is the service's own name.
RESERVED_ERROR_KINDS = frozenset({"http", "unreachable", "timeout", "protocol", "adapter", "store", "sealed", "conflict", "offline", "index", "value"})   # spec 8.5.2

# lackpy rules tooldef waives, with the reason .
WAIVED = {
    "style.def-length": "style cap of 12 statements; tools are longer by design",
    "style.def-signature": "non-constant defaults: Literal defaults are a tooldef form",
    "style.def-return-mode": "a path that ends in fail() has no return; lackpy cannot see fail ends the path",
    "style.comprehension-multi-for": "a comprehension may have two for clauses",
}

REFUSED_NODES = {ast.While: "while", ast.Try: "try", ast.Raise: "raise", ast.Lambda: "lambda",
                 ast.Global: "global", ast.Nonlocal: "nonlocal", ast.GeneratorExp: "generator",
                 ast.Set: "set", ast.SetComp: "set", ast.DictComp: "dict comprehension",
                 ast.Starred: "star argument", ast.Slice: "slice", ast.Delete: "del",
                 ast.FunctionDef: "nested def", ast.ClassDef: "nested class", ast.Import: "import",
                 ast.ImportFrom: "import"}
MUTATING = {"append", "extend", "insert", "pop", "remove", "update", "add", "clear", "sort", "reverse", "setdefault"}
ALLOWED_STMT = (ast.Assign, ast.AnnAssign, ast.If, ast.For, ast.With, ast.Return, ast.Expr, ast.Break, ast.Continue)
ALLOWED_EXPR = (ast.Constant, ast.Name, ast.JoinedStr, ast.FormattedValue, ast.Attribute, ast.Subscript, ast.Compare,
                ast.BoolOp, ast.UnaryOp, ast.BinOp, ast.IfExp, ast.Call, ast.List, ast.ListComp, ast.Tuple,
                ast.keyword, ast.comprehension, ast.withitem, ast.expr_context, ast.operator, ast.boolop,
                ast.unaryop, ast.cmpop)
STREAM_KINDS = {"sse", "ndjson"}             # the named values of stream= (R85.3)
STR_METHODS = {"startswith", "endswith", "lower", "strip", "split", "join"}
BOOLISH = Ty("name", "bool")
JSON = Ty("name", "Json")
INT, STR, FLOAT = Ty("name", "int"), Ty("name", "str"), Ty("name", "float")


@dataclass
class Diagnostic:
    rule: str
    message: str
    line: int | None = None
    where: str = ""

    def __str__(self):
        return f"{self.where}:{self.line}: [{self.rule}] {self.message}"


@dataclass
class Report:
    diagnostics: list
    waived: list            # (where, rule_id, message)


def is_dunder(n):
    return n.startswith("__") and n.endswith("__")


def key_of(e):
    """a Name or an attribute chain as a string; None for anything else."""
    if isinstance(e, ast.Name):
        return e.id
    if isinstance(e, ast.Attribute):
        k = key_of(e.value)
        return f"{k}.{e.attr}" if k else None
    return None


def terminates(stmts):
    for s in stmts:
        if isinstance(s, (ast.Return, ast.Break, ast.Continue)):
            return True
        if isinstance(s, ast.Expr) and callee(s.value) == "fail":
            return True
        if isinstance(s, ast.If) and s.orelse and terminates(s.body) and terminates(s.orelse):
            return True
        if isinstance(s, ast.With) and terminates(s.body):
            return True
    return False


def facts(test):
    """test expression -> (facts if true, facts if false). A fact maps key -> 'some' | 'none' | 'ok' | 'failed'."""
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        t, f = facts(test.operand)
        return f, t
    if isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.comparators[0], ast.Constant) \
            and test.comparators[0].value is None and isinstance(test.ops[0], (ast.Is, ast.IsNot)):
        k = key_of(test.left)
        if k:
            a, b = ({k: "none"}, {k: "some"}) if isinstance(test.ops[0], ast.Is) else ({k: "some"}, {k: "none"})
            return a, b
    if isinstance(test, ast.Attribute) and test.attr in ("ok", "failed") and key_of(test.value):
        k = key_of(test.value)
        return ({k: "ok"}, {k: "failed"}) if test.attr == "ok" else ({k: "failed"}, {k: "ok"})
    if isinstance(test, ast.BoolOp):
        parts = [facts(v) for v in test.values]
        if isinstance(test.op, ast.And):
            t = {}
            for pt, _ in parts:
                t.update(pt)
            return t, {}
        f = {}
        for _, pf in parts:
            f.update(pf)
        return {}, f
    return {}, {}


def assigned(stmts):
    out = set()
    for s in stmts:
        for n in ast.walk(s):
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                out.add(n.id)
    return out


def kill(narrow, names):
    return {k: v for k, v in narrow.items() if k.split(".")[0] not in names}


def has_result(t):
    """True when a Result appears anywhere inside the type t (R96: a Result is a local value, never part of a type)."""
    while t is not None and isinstance(t, Ty):
        if t.kind == "result":
            return True
        if t.kind in ("lit", "none", "name"):
            return False
        t = t.arg
    return False


def strip_opt(t):
    return t.arg if t is not None and t.kind == "opt" else t


class Checker:
    def __init__(self, defs: Defs):
        self.defs = defs
        self.diags: list[Diagnostic] = []
        self.waived: list = []
        self.where = ""

    # -- helpers
    def add(self, rule, msg, node=None):
        self.diags.append(Diagnostic(rule, msg, getattr(node, "lineno", None), self.where))

    def run(self) -> Report:
        for line, msg in self.defs.problems:
            self.diags.append(Diagnostic("import", msg, line, "module"))
        for mod, line, msg in self.defs.toplevel:
            self.diags.append(Diagnostic("toplevel", msg, line, mod))
        self.check_settings_names()
        for d in self.defs.defs.values():
            self.where = d.name
            if d.name in RESERVED_NAMES:
                self.add("name", f"{d.name!r} is a Python builtin or a name the generated module uses; choose another name", d.node)
            if d.kind in ("store", "record", "settings") and is_dunder(d.name):
                self.add("name", f"{d.name!r}: a dunder name is not allowed", d.node)
            if d.kind == "fn" and d.name.startswith("_"):
                self.add("name", f"{d.name!r}: a helper name does not start with an underscore (the generated module uses those)", d.node)
            if d.kind in ("tool", "fn", "scope", "op"):
                self.check_param_meta(d)
            if d.kind in ("tool", "fn", "scope", "op", "adapter"):
                self.check_settings_use(d)
                self.check_result_use(d)
            if d.kind == "settings":
                self.check_settings_class(d)
            if d.kind in ("service", "adapter"):
                self.check_error_kinds(d)
            if d.kind == "op":
                self.check_op(d)
            elif d.kind in ("tool", "fn", "scope"):
                self.check_function(d)
            elif d.kind == "store":
                self.check_store(d)
            elif d.kind == "record":
                for n, ty, _v, _m in record_fields(d):
                    if is_dunder(n):
                        self.add("name", f"{d.name}.{n}: a dunder field name is not allowed", d.node)
                    if has_result(ty):
                        self.add("result-type", f"{d.name}.{n}: a Result is a local value, not a field type (R96)", d.node)
                    if ty is None or not safe_type(str(ty), data_names(self.defs)):
                        self.add("field-type", f"{d.name}.{n}: the field type is not a data type or a record", d.node)
                self.check_record_hints(d)
                self.check_record_defaults(d)
        return Report(self.diags, self.waived)

    # -- ops: exactly one return of get/post/put/delete
    def check_op(self, d):
        body = body_of(d.node)
        ok = len(body) == 1 and isinstance(body[0], ast.Return) and callee(body[0].value) in ("get", "post", "put", "delete")
        if not ok:
            self.add("op-shape", "an op body is exactly one return of get, post, put or delete", d.node)
            return
        call, names = body[0].value, {n for n, _t, _d, _m in params_of(d.node)}
        if len(call.args) != 2:
            self.add("op-shape", "an op call is get(base, path, ...): two positional arguments", d.node)
            return
        if not safe_type(ast.unparse(d.node.returns) if d.node.returns is not None else "", data_names(self.defs)):
            self.add("op-type", f"the op return type {ast.unparse(d.node.returns) if d.node.returns is not None else None!r} is not a data type or a record", d.node)
        for e in [*call.args[1:], *(k.value for k in call.keywords)]:
            why = unsafe_op_expr(e, names)
            if why:
                self.add("op-expr", why, e)
        try:
            literal_value(call.args[0])
        except ValueError:
            self.add("op-expr", "the base of an op call is a literal", call.args[0])
        kinds = {k.arg: k.value for k in call.keywords}
        if "done" in kinds and isinstance(kinds.get("stream"), ast.Constant) and kinds["stream"].value == "ndjson":
            self.add("op-stream", 'done= is for stream="sse" only', kinds["done"])
        for k in call.keywords:
            if k.arg is None:
                self.add("op-expr", "star arguments are not allowed", k.value)
            elif k.arg == "stream" and not (isinstance(k.value, ast.Constant) and k.value.value in STREAM_KINDS):
                self.add("op-stream", f"stream= is one of {sorted(STREAM_KINDS)}, written as a string", k.value)
            elif k.arg == "stream" and not (parse_type(d.node.returns)[0] or Ty("none")).kind == "stream":      # R89
                self.add("op-stream", "stream= is for an op whose return type is Stream[T]", k.value)

    def check_default_literals(self, d):
        for name, _ty, default, _m in params_of(d.node):
            if default is None:
                continue
            if isinstance(default, ast.Call) and callee(default) == "setting":
                self.add("setting", f"{name}: setting(...) is withdrawn (R94); write a class X(Settings) with S(name) fields "
                         "and take a parameter of that class", d.node)
                continue
            try:
                literal_value(default)
            except ValueError:
                self.add("default", f"{name}: a parameter default is a literal", d.node)

    def check_record_defaults(self, d):
        for n, _ty, v, _m in record_fields(d):
            if v is not None:
                try:
                    literal_value(v)
                except ValueError:
                    self.add("default", f"{d.name}.{n}: a field default is a literal", d.node)

    # -- error kinds a service map or an adapter names
    def check_error_kinds(self, d):
        if d.kind == "service":
            kws = {k.arg: k.value for k in d.node.value.keywords}
            node = kws.get("errors")
            kinds = [v.value for v in node.values if isinstance(v, ast.Constant)] if isinstance(node, ast.Dict) else []
            et = kws.get("error_text")
            if et is not None and not (isinstance(et, ast.Constant) and isinstance(et.value, str)):
                self.add("error-text", f"{d.name}: error_text is a string literal naming a field of an error reply (R98 F9)", d.node)
        else:
            errs = d.opts.get("errors")
            kinds = [k for k in errs if isinstance(k, str)] if isinstance(errs, (set, list, tuple, dict, frozenset)) else []
        for k in kinds:
            if k in RESERVED_ERROR_KINDS:
                self.add("reserved-kind", f"{d.name}: the error kind {k!r} is reserved for the runtime; choose another name "
                         "(a tool may raise it with fail)", d.node)

    # -- stores: store(name, T, default=, per=, best_effort=)
    def check_store(self, d):
        call = d.node.value
        names = [k.arg for k in call.keywords]
        if len(call.args) != 2 or not (isinstance(call.args[0], ast.Constant) and isinstance(call.args[0].value, str)) \
                or any(n not in ("default", "per", "best_effort") for n in names):
            self.add("store", "a store is store(name, Type, default=..., per=service, best_effort=True): a literal name, a type, and those options", d.node)
            return
        i = store_info(d)
        if has_result(i["ty"]):
            self.add("result-type", f"{d.name}: a Result is a local value, not a store type (R96)", d.node)
        be = next((k.value for k in call.keywords if k.arg == "best_effort"), None)
        if be is not None:
            if not (isinstance(be, ast.Constant) and isinstance(be.value, bool)):
                self.add("store", "best_effort is True or False", d.node)
            elif i["ty"] is None or i["ty"].kind != "list":
                self.add("store", f"best_effort is for a list store (it covers append only); {d.name} holds {i['ty']}", d.node)
        if i["ty"] is None or not safe_type(str(i["ty"]), data_names(self.defs)):
            self.add("store", f"the store type {ast.unparse(call.args[1])!r} is not a data type or a record", d.node)
        if i["per"] is not None and not (self.defs.get(i["per"]) and self.defs.get(i["per"]).kind == "service"):
            self.add("store", f"per={i['per']} must name a service", d.node)
        if i["default"] is not None:
            try:
                ast.literal_eval(i["default"])
            except ValueError:
                self.add("store", "a store default is a literal", d.node)

    def store_op(self, sc, call, argt):
        """checks one `x.get()`, `x.set(v)` or `x.append(v)`; returns the type of the call."""
        sd, op = sc
        i = store_info(sd)
        ty = i["ty"]
        if op not in STORE_OPS:
            self.add("store", f".{op}() is not a store op: a store has get, set and append", call)
            return None
        if len(call.args) != STORE_OPS[op][1] or call.keywords:
            self.add("store", f"{sd.name}.{op}() takes {STORE_OPS[op][1]} argument(s)", call)
            return None
        if op == "get":
            return ty
        if op == "append" and (ty is None or ty.kind != "list"):
            self.add("store", f"append is for a list store; {sd.name} holds {ty}", call)
            return None
        want = ty.arg if op == "append" else ty
        got = argt[0] if argt else None
        if want is not None and got is not None and str(want) != str(got) and not (str(want) == "float" and str(got) == "int"):
            self.add("store", f"{sd.name}.{op}() takes {want}, not {got}", call)
        return None

    # -- parameter hints: Annotated[T, P(...)] takes only the known keys; a name is a plain identifier
    def check_param_meta(self, d):
        for pname, _ty, _v, meta in params_of(d.node):
            for k, v in meta.items():
                if k not in PARAM_META:
                    self.add("param-meta", f"{pname}: P({k}=...) is not a parameter hint; the hints are {sorted(PARAM_META)}", d.node)
                elif k == "name" and not (isinstance(v, str) and v.isascii() and v.isidentifier() and not keyword.iskeyword(v)
                                          and not is_dunder(v) and v not in RESERVED_NAMES):
                    self.add("param-meta", f"{pname}: P(name={v!r}) must be a plain identifier that is not a keyword, a builtin or a name the generated module uses", d.node)

    # -- display hints
    def check_record_hints(self, d):
        for n, _ty, _v, meta in record_fields(d):
            for k, v in meta.items():
                if k not in ("label", "unit") or not isinstance(v, str):
                    self.add("hint", f"{d.name}.{n}: a field hint is label=\"...\" or unit=\"...\" (strings); got {k}={v!r}", d.node)

    def check_columns(self, d):
        cols = d.opts.get("columns")
        if cols is None:
            return
        ret = parse_type(d.node.returns)[0]
        while ret is not None and ret.kind in ("list", "opt"):
            ret = ret.arg
        rec = self.defs.get(ret.arg) if ret is not None and ret.kind == "name" else None
        if not (isinstance(cols, list) and all(isinstance(c, str) for c in cols)):
            self.add("hint", "columns is a list of field names", d.node)
        elif rec is None or rec.kind != "record":
            self.add("hint", "columns needs a tool that returns a record, or a list of records", d.node)
        else:
            known = {n for n, _t, _v, _m in record_fields(rec)}
            for c in cols:
                if c not in known:
                    self.add("hint", f"columns names {c!r}, which is not a field of {rec.name}", d.node)

    # -- settings (R94)
    def settings_names(self):
        return {n for n, d in self.defs.defs.items() if d.kind == "settings"}

    def check_settings_names(self):
        """Two classes may name one setting only with the same type and default: the surface holds one value for a name."""
        seen = {}
        for d in self.defs.of("settings"):
            self.where = d.name
            for f in settings_fields(d):
                if not f["ok"] or f["default"] is None:
                    continue
                try:
                    key = (str(f["ty"]), repr(literal_value(f["default"])))
                except ValueError:
                    continue
                if seen.setdefault(f["name"], (d.name, key))[1] != key:
                    self.add("setting", f"{d.name}.{f['field']}: the setting {f['name']!r} is also in {seen[f['name']][0]} "
                             "with another type or default", d.node)

    def check_settings_class(self, d):
        """`class X(Settings)`: fields `name: Annotated[T, S("dotted.name", env="UPPER")] = literal` (spec 6.3.2)."""
        for f in settings_fields(d):
            at = f"{d.name}.{f['field']}"
            if is_dunder(f["field"]):
                self.add("name", f"{at}: a dunder field name is not allowed", d.node)
            if not f["ok"] or not f["name"]:
                self.add("setting", f"{at}: a settings field is `name: Annotated[T, S(\"setting.name\", env=\"UPPER_NAME\")] = literal`", d.node)
                continue
            env = f["env"]
            if (f["env"] is not None or any(k.arg == "env" for k in f["node"].annotation.slice.elts[1].keywords)) and not (
                    isinstance(env, str) and env[:1].isalpha() and env[:1].isupper() and all(c.isupper() or c.isdigit() or c == "_" for c in env)):
                self.add("setting", f"{at}: env is a plain UPPER_NAME written as a string", d.node)
            if f["ty"] is None or not safe_type(str(f["ty"]), set()):
                self.add("setting", f"{at}: a setting has a data type (no record, no settings class)", d.node)
            if f["default"] is None:
                self.add("setting", f"{at}: a setting has a literal default", d.node)
            else:
                try:
                    literal_value(f["default"])
                except ValueError:
                    self.add("setting", f"{at}: a setting default is a literal", d.node)

    def check_result_use(self, d):
        """R96: a Result is not a parameter type or a return type, alone or inside another type. So a helper returns a value or fails."""
        for name, ty, _df, _m in params_of(d.node):
            if has_result(ty):
                self.add("result-type", f"{name}: a Result is a local value, not a parameter type (R96)", d.node)
        if has_result(parse_type(d.node.returns)[0]):
            self.add("result-type", f"{d.name}: a Result is a local value, not a return type; return the value or fail, and let the caller use attempt (R96)", d.node)

    def check_settings_use(self, d):
        """A settings class is a parameter of a tool, helper or scope, with no default, and nothing else (spec 6.3.3, 6.3.7)."""
        from .ir import type_names
        sn = self.settings_names()
        if not sn:
            return
        for name, ty, default, _m in params_of(d.node):
            if ty is not None and ty.kind == "name" and ty.arg in sn:
                if d.kind not in ("tool", "fn", "scope"):
                    self.add("setting", f"{name}: an {d.kind} does not take settings; a tool, helper or scope does", d.node)
                elif default is not None:
                    self.add("setting", f"{name}: a settings parameter has no default; the surface fills it", d.node)
            elif ty is not None and type_names(ty) & sn:
                self.add("setting", f"{name}: a settings class is a parameter type by itself, not part of {ty}", d.node)
        ret = parse_type(d.node.returns)[0]
        if ret is not None and type_names(ret) & sn:
            self.add("setting", "a settings class is not a result type", d.node)

    # -- tools, helpers, scopes
    def check_function(self, d):
        fn = d.node
        self.check_default_literals(d)
        if d.kind == "tool":
            self.check_columns(d)
        self.check_yield(d)
        self.lackpy_tier(d)
        self.check_free_names(d)
        for st in body_of(fn):
            for n in ast.walk(st):
                self.subset_node(n, d)
        self.declared_effect(d)
        env = {}
        for name, ty, _default, _m in params_of(fn):
            env[name] = ty
        self.env = env
        self.block(body_of(fn), {})

    def is_stream_tool(self, d):
        return d.kind == "tool" and (parse_type(d.node.returns)[0] or Ty("none")).kind == "stream"

    def check_yield(self, d):
        """R76: a scope has exactly one `yield`, a bare statement of its body. R91: `yield value` as a statement of a tool whose
        result is Stream[T] sends one item. Nowhere else is a yield allowed."""
        body = body_of(d.node)
        stmts = [st for st in body if isinstance(st, ast.Expr) and isinstance(st.value, ast.Yield) and st.value.value is None]
        self.ok_yield = {id(st.value) for st in stmts} if d.kind == "scope" else set()
        if d.kind == "scope" and len(stmts) != 1:
            self.add("yield", f"a scope has exactly one bare yield statement, where the body of the with runs; {d.name} has {len(stmts)}", d.node)
        if self.is_stream_tool(d):
            sends = [n.value for st in body for n in ast.walk(st)
                     if isinstance(n, ast.Expr) and isinstance(n.value, ast.Yield) and n.value.value is not None]
            self.ok_yield = {id(y) for y in sends}
            for st in body:
                for n in ast.walk(st):
                    if isinstance(n, ast.Return) and n.value is not None:
                        self.add("stream-return", f"{d.name} has a Stream result: `return value` is refused, a bare `return` ends the stream (R97)", n)
            if not sends:
                self.add("yield", f"{d.name} has a Stream result and no `yield value` statement; a stream tool sends each item with yield (R91)", d.node)

    def check_free_names(self, d):
        """A name loaded in a body is a parameter, a local, a definition of the closure or a tooldef name. The generated
        module also holds ctx, imported modules and runtime classes; an attribute chain from them reaches the settings,
        the service object or the process environment (spec 6.3.2: the language has no environment access)."""
        body = body_of(d.node)
        for n, _t, _d, _m in params_of(d.node):
            if n in RESERVED_NAMES:
                self.add("reserved-bind", f"parameter {n!r} is a Python builtin or a name the generated module uses; choose another name", d.node)
        # a definition named like a generated name binds nothing in a body: it may be outside the closure, so it is not emitted
        bound = {n for n, _t, _d, _m in params_of(d.node)} | (set(self.defs.defs) - RESERVED_NAMES) | TOOLDEF_NAMES | FREE_BUILTINS
        stored = {n.id: n for st in body for n in ast.walk(st) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
        for name, node in stored.items():
            if name in RESERVED_NAMES:
                self.add("reserved-bind", f"{name!r} is a Python builtin or a name the generated module uses; a body does not bind it "
                         "(in generated code it is not shadowed: ctx is a parameter and the rest are module globals)", node)
        bound |= set(stored) - RESERVED_NAMES
        seen = set()
        for st in body:
            for n in ast.walk(st):
                if isinstance(n, ast.AnnAssign) and n.value is None and n not in seen:
                    seen.add(n)
                    self.add("bare-annotation", "an annotation without a value binds nothing (it is emitted as pass); write a value", n)
                if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id not in bound and n.id not in seen:
                    seen.add(n.id)
                    self.add("free-name", f"{n.id!r} is not a parameter, a local, a definition or a tooldef name", n)

    def lackpy_tier(self, d):
        fn = ast.parse(ast.unparse(d.node)).body[0]
        fn.decorator_list = []
        fn.body = [ast.Pass() if isinstance(st, ast.Expr) and isinstance(st.value, ast.Yield) and st.value.value is None
                   and d.kind == "scope" else st for st in fn.body]        # lackpy-lang forbids Yield; check_yield rules on it
        if self.is_stream_tool(d):
            class Sends(ast.NodeTransformer):                              # `yield v` is checked as the expression v, which lackpy-lang knows
                def visit_Expr(self, n):
                    self.generic_visit(n)
                    return ast.copy_location(ast.Expr(n.value.value), n) if isinstance(n.value, ast.Yield) and n.value.value is not None else n
            fn = ast.fix_missing_locations(Sends().visit(fn))
        fn.returns = None
        for a in fn.args.args:
            a.annotation = None
        fn.args.defaults = []
        names = set(self.defs.defs) | TOOLDEF_NAMES
        for v in validate(ast.unparse(fn), names).violations:
            if v.rule_id in WAIVED:
                self.waived.append((d.name, v.rule_id, v.message))
            else:
                self.diags.append(Diagnostic(f"lackpy.{v.rule_id}", v.message, None, d.name))

    def declared_effect(self, d):
        comp = effect_of(self.defs, d.name)
        decl = d.opts.get("effect")
        if d.kind == "tool" and comp and decl and EFFECT_ORDER[decl] < EFFECT_ORDER[comp]:
            self.add("effect", f"declared effect {decl!r} is lower than the computed effect {comp!r}", d.node)

    def check_attempt(self, n):
        """R75: attempt(f, args...) takes the function, then its arguments; f is an op, a tool, a helper or an adapter."""
        a = n.args[0] if n.args else None
        d = self.defs.get(a.id) if isinstance(a, ast.Name) else None
        if d is not None and d.kind in ("op", "fn", "tool", "adapter") and not any(k.arg is None for k in n.keywords):
            if (parse_type(d.node.returns)[0] or Ty("none")).kind == "stream":      # R95, spec 8.3.7
                self.add("attempt-stream", f"attempt on {a.id}, whose result is Stream[T]: the body of a stream runs when it is read, "
                         "so attempt would catch nothing; a failure arrives at the for that reads it", n)
            return
        if isinstance(a, ast.Call) and not n.args[1:] and not n.keywords:
            args = [ast.unparse(x) for x in a.args] + [f"{k.arg}={ast.unparse(k.value)}" for k in a.keywords]
            right = ", ".join([ast.unparse(a.func)] + args)
            self.add("attempt-form", f"attempt takes the function, then its arguments: write attempt({right}), not {ast.unparse(n)}", n)
        else:
            self.add("attempt-form", "attempt takes the function, then its arguments: the first argument is the name of an op, "
                     "a tool, a helper or an adapter", n)

    def subset_node(self, n, d):
        if type(n) in REFUSED_NODES:
            self.add("refused", f"{REFUSED_NODES[type(n)]} is refused by the subset", n)
        elif isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Pow, ast.BitAnd)):
            self.add("refused", "operator not in the subset (R85.7: / gives a float; ** and & are refused)", n)
        elif isinstance(n, ast.Call):
            f = n.func
            if store_call(self.defs, n):
                pass                                   # checked with its types in call()
            elif callee(n) == "attempt":
                self.check_attempt(n)
            elif callee(n) == "fail":                       # fail(kind, message, status=None), R74 and R85.2
                if len(n.args) not in (1, 2) or any(k.arg != "status" for k in n.keywords) or len(n.keywords) > 1:
                    self.add("fail-form", "fail takes a kind, a message, and the keyword status=", n)
            elif isinstance(f, ast.Attribute) and f.attr in MUTATING | {"get"}:
                self.add("refused", f".{f.attr}() is refused (no mutation, no .get)", n)
            elif isinstance(f, ast.Attribute) and f.attr not in STR_METHODS | {"strip", "join"}:
                self.add("not-allowed", f"method .{f.attr}() is not in the allowed list", n)
            if any(k.arg is None for k in n.keywords):
                self.add("refused", "star arguments are refused", n)
        elif isinstance(n, (ast.Yield, ast.YieldFrom)):
            if id(n) not in self.ok_yield:
                self.add("yield", "yield is allowed only as `yield value` in the body of a tool whose result is Stream[T] (R91), and as one bare yield statement in a @scope (R76); yield from is refused", n)
        elif isinstance(n, ast.AugAssign):
            self.add("not-allowed", "augmented assignment is not in the allowed statements", n)
        elif isinstance(n, ast.stmt) and not isinstance(n, ALLOWED_STMT) and type(n) not in REFUSED_NODES:
            self.add("not-allowed", f"statement {type(n).__name__} is not allowed", n)
        elif isinstance(n, ast.expr) and not isinstance(n, ALLOWED_EXPR) and type(n) not in REFUSED_NODES:
            self.add("not-allowed", f"expression {type(n).__name__} is not allowed", n)
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Subscript) for t in n.targets):
            self.add("refused", "item assignment is refused (values do not change)", n)
        if isinstance(n, ast.Call) and callee(n) == "coalesce" and len(n.args) == 2:
            for c in calls_in(n.args[1]):
                name = callee(c)
                sc = store_call(self.defs, c)
                if sc:
                    self.add("eager-coalesce", f"coalesce evaluates both arguments; {sc[0].name}.{sc[1]}() in the second one has an effect. "
                                    "Use: a if a is not None else <call>", n)
                elif name and is_effectful(self.defs, name):
                    self.add("eager-coalesce", f"coalesce evaluates both arguments; {name}() in the second one has an effect. "
                                    "Use: a if a is not None else <call>", n)

    # -- flow
    def block(self, stmts, narrow):
        """visit statements; return (narrow after, terminates)."""
        for s in stmts:
            narrow, stop = self.stmt(s, narrow)
            if stop:
                return narrow, True
        return narrow, False

    def test(self, e, narrow):
        t = self.ex(e, narrow)
        if t != BOOLISH and (t is None or t.kind != "none"):
            self.add("refused", f"a condition must be a bool, not {t if t is not None else 'a value of unknown type'}; "
                                "use an explicit test such as len(xs) > 0 or x is not None", e)

    def stmt(self, s, narrow):
        if isinstance(s, ast.If):
            self.test(s.test, narrow)
            tf, ff = facts(s.test)
            n1, t1 = self.block(s.body, {**narrow, **tf})
            n2, t2 = self.block(s.orelse, {**narrow, **ff})
            if t1 and t2:
                return narrow, True
            if t1:
                return n2, False
            if t2:
                return n1, False
            return {k: v for k, v in n1.items() if n2.get(k) == v}, False
        if isinstance(s, (ast.Assign, ast.AnnAssign)):
            val = s.value
            t = self.ex(val, narrow) if val is not None else None
            if isinstance(s, ast.AnnAssign):
                if not type_form(s.annotation):          # R104 b: the body is held to the rule of the top level (a string is no type)
                    self.add("annotation-form", "a local annotation is a type: a name, list[T], dict[str, T], T | None, Literal[constants]; a string is not one", s)
                t, _ = parse_type(s.annotation)
                if has_result(t):
                    self.add("result-type", "a Result is made by attempt only; it has no annotation (R96)", s)
                targets = [s.target]
            else:
                targets = s.targets
            for tg in targets:
                if isinstance(tg, ast.Name):
                    self.env[tg.id] = t
                    narrow = kill(narrow, {tg.id})
            return narrow, False
        if isinstance(s, ast.For):
            it = s.iter
            elem = None
            if callee(it) == "every":
                elem = Ty("tick")
                for a in it.args + [k.value for k in it.keywords]:
                    self.ex(a, narrow)
            else:
                t = self.ex(it, narrow)
                elem = self.elem_of(it, t)
            self.bind(s.target, elem, it)
            self.block(s.body, kill(narrow, assigned(s.body)))
            return kill(narrow, assigned(s.body)), False
        if isinstance(s, ast.With):
            for item in s.items:
                self.ex(item.context_expr, narrow)
            n, stop = self.block(s.body, narrow)
            return n, stop
        if isinstance(s, ast.Return):
            if s.value is not None:
                self.ex(s.value, narrow)
            return narrow, True
        if isinstance(s, ast.Expr):
            self.ex(s.value, narrow)
            return narrow, terminates([s])
        if isinstance(s, (ast.Break, ast.Continue)):
            return narrow, True
        return narrow, False

    def elem_of(self, it, t):
        if callee(it) == "enumerate":
            inner = self.ex(it.args[0], {})
            return ("enum", inner.arg if inner is not None and inner.kind == "list" else None)
        if t is None:
            return None
        if t.kind in ("list", "stream"):
            return t.arg
        return None

    def bind(self, target, elem, it):
        if isinstance(target, ast.Name):
            self.env[target.id] = elem if not isinstance(elem, tuple) else None
        elif isinstance(target, ast.Tuple):
            if callee(it) != "enumerate":
                self.add("refused", "tuple target is limited to enumerate", target)
            names = [e.id for e in target.elts if isinstance(e, ast.Name)]
            if len(names) == 2:
                self.env[names[0]] = INT
                self.env[names[1]] = elem[1] if isinstance(elem, tuple) else None

    # -- expressions: return a Ty or None (unknown)
    def ex(self, e, narrow):
        k = key_of(e)
        if isinstance(e, (ast.Name, ast.Attribute)) and k in narrow and narrow[k] == "some":
            return strip_opt(self.ex_raw(e, narrow))
        return self.ex_raw(e, narrow)

    def ex_raw(self, e, narrow, quiet=False):
        if isinstance(e, ast.Constant):
            v = e.value
            return Ty("none") if v is None else Ty("name", {bool: "bool", int: "int", float: "float", str: "str", bytes: "bytes"}.get(type(v), "?"))
        if isinstance(e, ast.Name):
            return self.env.get(e.id)
        if isinstance(e, ast.JoinedStr):
            for v in e.values:
                if isinstance(v, ast.FormattedValue):
                    if self.ex(v.value, narrow) == FLOAT:
                        self.add("float", "a float is refused in an f-string (7.2.2, R85.7): the targets print it differently", v)
            return STR
        if isinstance(e, ast.Attribute):
            base = self.ex(e.value, narrow)
            bk = key_of(e.value)
            if base is not None and base.kind == "opt" and not quiet:
                self.add("optional-access", f"{ast.unparse(e.value)} is {base}; test `is not None` before using .{e.attr}", e)
                base = base.arg
            elif base is not None and base.kind == "opt":
                base = base.arg
            if base == JSON and not quiet:
                self.add("json-opaque", f"{ast.unparse(e.value)} is Json, which is opaque; declare a record with the fields that .{e.attr} needs", e)
            return self.attr_type(base, e, bk, narrow, quiet)
        if isinstance(e, ast.Subscript):
            base = self.ex(e.value, narrow)
            if self.ex(e.slice, narrow) == FLOAT:
                self.add("float", "a float is refused as an index (R85.7)", e)
            if base is not None and base.kind == "opt":
                self.add("optional-access", f"{ast.unparse(e.value)} is {base}; test `is not None` before indexing", e)
                base = base.arg
            if base == JSON and not quiet:
                self.add("json-opaque", f"{ast.unparse(e.value)} is Json, which is opaque; declare a record with the fields that the index needs", e)
            return base.arg if base is not None and base.kind == "list" else None
        if isinstance(e, ast.Compare):
            ts = [self.ex(e.left, narrow)] + [self.ex(c, narrow) for c in e.comparators]
            if any(isinstance(o, (ast.Eq, ast.NotEq)) for o in e.ops):
                for t in ts:
                    if t is not None and (t.kind == "list" or (t.kind == "name" and self.defs.get(t.arg) and self.defs.get(t.arg).kind == "record")):
                        self.add("refused", f"== on a {t} is refused", e)
            return BOOLISH
        if isinstance(e, ast.BoolOp):
            narrow2 = dict(narrow)
            for v in e.values:
                t = self.ex(v, narrow2)
                if t != BOOLISH:
                    self.add("refused", f"and/or on a non-bool ({t if t is not None else 'unknown type'}); use an explicit test", v)
                tf, ff = facts(v)
                narrow2 = {**narrow2, **(tf if isinstance(e.op, ast.And) else ff)}
            return BOOLISH
        if isinstance(e, ast.UnaryOp):
            t = self.ex(e.operand, narrow)
            if isinstance(e.op, ast.Not) and t != BOOLISH:
                self.add("refused", f"not on a non-bool ({t if t is not None else 'unknown type'}); use an explicit test", e)
            return BOOLISH if isinstance(e.op, ast.Not) else t
        if isinstance(e, ast.BinOp):
            l = self.ex(e.left, narrow)
            r = self.ex(e.right, narrow)
            self.arith_operands(e, l, r, narrow)
            if isinstance(e.op, ast.Div):
                return FLOAT
            if isinstance(e.op, (ast.FloorDiv, ast.Mod)) and FLOAT in (l, r):
                self.add("float", "// and % take int operands only (7.2.10, R98): a float result differs between the targets", e)
            if l is not None and l.kind == "list":
                return l
            return l if l is not None else r
        if isinstance(e, ast.IfExp):
            self.test(e.test, narrow)
            tf, ff = facts(e.test)
            a = self.ex(e.body, {**narrow, **tf})
            b = self.ex(e.orelse, {**narrow, **ff})
            if a == Ty("none"):
                return Ty("opt", b) if b is not None else None
            if b == Ty("none"):
                return Ty("opt", a) if a is not None else None
            return a if a is not None else b
        if isinstance(e, ast.List):
            ts = [self.ex(x, narrow) for x in e.elts]
            return Ty("list", ts[0]) if ts and ts[0] is not None else None
        if isinstance(e, ast.Tuple):
            for x in e.elts:
                self.ex(x, narrow)
            return None
        if isinstance(e, ast.ListComp):
            saved = dict(self.env)
            n = dict(narrow)
            for g in e.generators:
                it = self.ex(g.iter, n)
                self.bind(g.target, self.elem_of(g.iter, it), g.iter)
                for cond in g.ifs:
                    self.test(cond, n)
                    n = {**n, **facts(cond)[0]}
            if isinstance(e.elt, (ast.List, ast.ListComp)):
                self.add("comprehension", "a list or a comprehension in the element position is refused: there is no list of lists yet (7.2.17)", e.elt)
            t = self.ex(e.elt, n)
            self.env = saved
            return Ty("list", t) if t is not None else None
        if isinstance(e, ast.Call):
            return self.call(e, narrow)
        for c in ast.iter_child_nodes(e):
            if isinstance(c, ast.expr):
                self.ex(c, narrow)
        return None

    def declared_numeric(self, x, t, narrow):
        """R102 D1: True when the operand x is known as int or float by its declared type. A narrowing test does not count: the
        TypeScript target types a name by its declaration only, so a narrowed `int | None` would still pick its form by value."""
        if isinstance(x, (ast.Name, ast.Attribute)) and narrow.get(key_of(x)) == "some":
            t = self.ex_raw(x, narrow, quiet=True)
        return t in (INT, FLOAT)

    def arith_operands(self, e, l, r, narrow):
        if not isinstance(e.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod)):
            return
        if isinstance(e.op, ast.Add) and l is not None and l == r and (l == STR or l.kind == "list"):
            return                                          # concatenation, not arithmetic
        for x, t in ((e.left, l), (e.right, r)):
            if not self.declared_numeric(x, t, narrow):
                self.add("arith-type", f"{type(e.op).__name__} on {ast.unparse(x)}, whose declared type is {t if t is not None else 'unknown'}, "
                         "not int or float: the TypeScript target picks the int or float form from declared types (R102 D1)", e)
                return

    def attr_type(self, base, e, bk, narrow, quiet):
        a = e.attr
        if base is None:
            return None
        if base.kind == "result":
            if a in ("ok", "failed"):
                return BOOLISH
            if a in ("kind", "message", "status"):
                if narrow.get(bk) != "failed" and not quiet:                       # R96: readable only in the failed state
                    self.add("optional-access", f"{ast.unparse(e.value)}.{a} is read where failed is not known; test .failed or exit on .ok first", e)
                return STR if a != "status" else Ty("opt", INT)
            if a == "value":
                if narrow.get(bk) != "ok" and not quiet:
                    self.add("optional-access", f"{ast.unparse(e.value)}.value is read where ok is not known; test .ok or exit on .failed first", e)
                return base.arg
        if base.kind == "tick" and a == "elapsed":
            return INT
        if base.kind == "entry":
            return STR if a == "key" else base.arg
        if base.kind == "name":
            d = self.defs.get(base.arg)
            if d is not None and d.kind in ("record", "settings"):
                for n, ty, _v, _m in record_fields(d):
                    if n == a:
                        return ty
        return None

    def call(self, e, narrow):
        name = callee(e)
        argt = [self.ex(a, narrow) for a in e.args]
        for k in e.keywords:
            t = self.ex(k.value, narrow)
            if name == "fail" and k.arg == "status" and t is not None and t not in (INT, Ty("none"), Ty("opt", INT)):
                self.add("fail-status", f"fail(status=) takes an int or None, not {t} (R98 F9)", k.value)
        sc = store_call(self.defs, e)
        if sc:
            return self.store_op(sc, e, argt)
        if isinstance(e.func, ast.Attribute):
            self.ex(e.func.value, narrow)        # receiver (optional-access when optional)
            m = e.func.attr
            return {"strip": STR, "lower": STR, "join": STR, "startswith": BOOLISH, "endswith": BOOLISH,
                    "split": Ty("list", STR)}.get(m)
        if name is None:
            return None
        if name == "Result":
            self.add("result-type", "a tool does not construct a Result; only attempt makes one (R96)", e)
            return None
        d = self.defs.get(name)
        if d is not None:
            if d.kind == "record":
                return Ty("name", name)
            if d.kind == "settings":
                self.add("setting", f"{name} is a settings class: the surface builds it, a tool takes it as a parameter", e)
                return None
            if d.kind in ("op", "fn", "tool", "adapter"):
                return parse_type(d.node.returns)[0]
            return None
        if name == "coalesce":
            a = argt[0] if argt else None
            return strip_opt(a) if a is not None else (argt[1] if len(argt) > 1 else None)
        if name == "attempt":
            a = e.args[0] if e.args else None
            d = self.defs.get(a.id) if isinstance(a, ast.Name) else None
            it = parse_type(d.node.returns)[0] if d is not None and d.kind in ("op", "fn", "tool", "adapter") else None
            return Ty("result", it)
        if name == "sum":
            a = argt[0] if argt else None
            if not (a is not None and a.kind == "list" and a.arg in (INT, FLOAT)) and self.defs.get("sum") is None:
                self.add("arith-type", f"sum of {ast.unparse(e.args[0]) if e.args else 'nothing'}, whose declared type is "
                         f"{a if a is not None else 'unknown'}, not list[int] or list[float] (R102 D1)", e)
            return a.arg if a is not None and a.kind == "list" and a.arg == FLOAT else INT
        if name == "sqrt":
            return FLOAT
        if name in ("len", "int"):
            return INT
        if name in ("str", "pad", "iso_date"):
            return STR
        if name in ("any", "all"):
            return BOOLISH
        if name in ("min", "max"):
            return argt[0] if argt and argt[0] is not None and argt[0].kind != "list" else (argt[0].arg if argt and argt[0] else None)
        if name == "ints":
            return Ty("list", INT)
        if name == "json_int":
            return Ty("opt", INT)
        if name in ("unique", "sort_by"):
            return argt[0] if argt else None
        if name == "entries":
            a = argt[0] if argt else None
            return Ty("list", Ty("entry", a.arg)) if a is not None and a.kind == "dict" else None
        if name == "enumerate":
            return None
        return None


def check_report(defs) -> Report:
    return Checker(defs).run()


def check(defs):
    return check_report(defs).diagnostics
