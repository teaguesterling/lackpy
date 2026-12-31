"""Stage d, TypeScript target: tool IR -> one TypeScript module for each tool. No dependency at run time.

The module imports the hand-written runtime `rt.ts` (next to this file) as `./rt.js`. Python is the reference: each
construct means what it means in Python, and rt.ts holds the helpers that make it so. Like gen.py, this reads the IR that
`build_tool_ir` made in the same process; an IR from an untrusted source is out of scope. Every name that is written into
source passes a check first.

Every function the module defines is async, and every call to one is awaited, so a binding can answer a request with
`fetch`. Local variables are typed `any`; the exported record types, the parameters and the answer are typed.
"""
import ast, json, keyword, pathlib, re

from .ir import dict_to_node
from .source import int_arg_form, literal_value, unsafe_op_expr, safe_type, TOOLDEF_NAMES

RT_TS = pathlib.Path(__file__).with_name("rt.ts")
RT_JS = RT_TS.with_suffix(".js")          # rt.ts compiled once: the runtime of the no-build form
RT_DTS = RT_TS.with_suffix(".d.ts")

JS_RESERVED = set("""break case catch class const continue debugger default delete do else enum export extends false finally for
function if import in instanceof new null return super switch this throw true try typeof var void while with yield let static
implements interface package private protected public await async of as any boolean number string symbol type declare
namespace module abstract readonly keyof infer is asserts never unknown object undefined NaN Infinity arguments eval
constructor prototype Object Array Promise Error Math JSON Number String Boolean Symbol Map Set Date RegExp Uint8Array
globalThis window document console process require exports TypeError Function fetch Reflect Proxy BigInt""".split())
MODULE_NAMES = {"rt", "ctx", "adapters", "run", "Params", "RunOpts", "Adapters", "Outcome", "ToolFail", "TOOL"}
OP_OPTIONS = ("query", "json", "multipart", "headers", "timeout", "unwrap", "unwrap_optional", "stream", "done")
PRIMS = {"str": "str", "int": "int", "float": "float", "bool": "bool", "bytes": "bytes", "Path": "str", "Secret": "str", "Json": "json"}
TS_PRIMS = {"str": "string", "int": "number", "float": "number", "bool": "boolean", "bytes": "Uint8Array", "Path": "string",
            "Secret": "string", "Json": "unknown"}
# a built-in call: name -> (rt function, parameter names, for keyword arguments)
BUILTINS = {"len": ("len", ("x",)), "str": ("str", ("x",)), "int": ("int", ("x",)), "float": ("float", ("x",)), "bool": ("bool", ("x",)),
            "any": ("any", ("x",)), "all": ("all", ("x",)), "min": ("min", None), "max": ("max", None), "sum": ("sum", ("x",)),
            "unique": ("unique", ("xs",)), "sort_by": ("sort_by", ("xs", "field", "reverse")), "ints": ("ints", ("text",)),
            "pad": ("pad", ("n", "width")), "enumerate": ("enumerate", ("xs",)), "entries": ("entries", ("d",)), "json_int": ("json_int", ("v",)), "sqrt": ("sqrt", ("x",)),
            "coalesce": ("coalesce", ("a", "b")), "abs": ("abs", ("x",)), "round": ("round", ("x", "digits")),
            "range": ("range", None), "sorted": ("sorted", ("xs", "reverse")), "zip": ("zip", None), "list": ("list", ("x",)),
            "tuple": ("list", ("x",)), "part": ("part", ("data", "filename", "content_type"))}
METHODS = {"startswith", "endswith", "lower", "strip", "split", "join"}


class Unsupported(ValueError):
    pass


# ---- types ---------------------------------------------------------------------------------------
def _ty(text, known):
    """type text -> (TypeScript type, runtime schema expression). The text has the closed grammar of safe_type()."""
    if not safe_type(text, known):
        raise ValueError(f"unsafe type {text!r}")
    return _ty_node(ast.parse(text, mode="eval").body, known)


def _ty_node(n, known):
    if isinstance(n, ast.Constant) and n.value is None:
        return "null", '{k:"json"}'
    if isinstance(n, ast.Name):
        if n.id in PRIMS:
            return TS_PRIMS[n.id], '{k:"%s"}' % PRIMS[n.id]
        if n.id in known:
            return n.id, '{k:"rec",rec:()=>_R_%s}' % n.id
        raise ValueError(f"unknown type {n.id!r}")
    if isinstance(n, ast.BinOp) and isinstance(n.op, ast.BitOr):
        l, r = n.left, n.right
        if isinstance(r, ast.Constant) and r.value is None:
            t, s = _ty_node(l, known)
            return f"{t} | null", '{k:"opt",of:%s}' % s
        raise ValueError("only `T | None` is allowed")
    if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name):
        head, arg = n.value.id, n.slice
        if head == "list":
            t, s = _ty_node(arg, known)
            return (f"({t})[]" if " " in t else f"{t}[]"), '{k:"list",of:%s}' % s
        if head == "dict":
            t, s = _ty_node(arg.elts[1], known)
            return f"Record<string, {t}>", '{k:"dict",of:%s}' % s
        if head == "Stream":
            t, s = _ty_node(arg, known)
            return (f"({t})[]" if " " in t else f"{t}[]"), s
        if head == "Literal":
            vals = [a.value for a in (arg.elts if isinstance(arg, ast.Tuple) else [arg])]
            return " | ".join(json.dumps(v) for v in vals), '{k:"lit",of:%s}' % json.dumps(vals)
    raise ValueError(f"type {ast.unparse(n)!r} is not supported by the TypeScript target")


def _schema_of_item(text, known):
    """schema of the event type for a Stream[T] return, or of the type itself."""
    t = ast.parse(text, mode="eval").body
    if isinstance(t, ast.Subscript) and getattr(t.value, "id", "") == "Stream":
        return _ty_node(t.slice, known)[1]
    return _ty(text, known)[1]


# ---- names ---------------------------------------------------------------------------------------
def _name(n, what):
    if not (isinstance(n, str) and n.isascii() and n.isidentifier()) or keyword.iskeyword(n) or n.startswith("_"):
        raise ValueError(f"{what} name {n!r} is not a plain identifier without a leading underscore")
    if n in JS_RESERVED or n in MODULE_NAMES:
        raise ValueError(f"{what} name {n!r} is a JavaScript or TypeScript word, or a name the generated module uses")


def _check_names(t, defs):
    _name(t["name"], "tool")
    for p in t["params"]:
        _name(p["name"], "parameter")
    for key, d in defs.items():
        _name(key, d["kind"])
        _name(d["name"], d["kind"])
        for p in d.get("params", ()):
            _name(p["name"], "parameter")
        for f in d.get("fields", ()):
            n = f["name"]
            if not (isinstance(n, str) and n.isascii() and n.isidentifier()) or (n.startswith("__") and n.endswith("__")):
                raise ValueError(f"field name {n!r} is not a plain identifier")
        if d["kind"] in ("fn", "scope"):
            for x in ast.walk(ast.Module([dict_to_node(s) for s in d["body"]], [])):
                if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Store):
                    _name(x.id, "variable")
    for s in t["body"]:
        for x in ast.walk(dict_to_node(s)):
            if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Store):
                _name(x.id, "variable")


def _js(v):
    # U+27E6 and U+27E7 mark TypeScript-only text (_MARK); a tool string must never carry one raw
    return json.dumps(v, ensure_ascii=False).replace("\u27e6", "\\u27e6").replace("\u27e7", "\\u27e7")


# ---- expressions and statements ------------------------------------------------------------------
class Emit:
    """Python AST -> TypeScript text, for the bodies of fns, scopes and tools."""

    def __init__(self, kinds, defs, tool, streaming=False):
        self.kinds, self.defs, self.tool, self.streaming = kinds, defs, tool, streaming
        self.n = 0
        self.env = {}                   # name -> type text, for the def being written (see begin)

    # -- types (R98 F5): the int form or the float form of an operation comes from the declared types, never from the value
    def begin(self, params, body):
        """Type each name of a def: a parameter has its declared type; a local has the type of each value it is bound to, and
        a name bound to two types, or to a value of unknown type, has none (None). The pass repeats until it settles."""
        base = {p["name"]: (p.get("type") or "").replace(" ", "") or None for p in params}
        self.env = dict(base)
        for _ in range(4):
            new, seen = {}, set()

            def bind(name, t):
                if name in new and new[name] != t:
                    new[name] = None
                elif name not in new:
                    new[name] = t
                seen.add(name)

            for name, t in base.items():
                bind(name, t)
            for st in body:
                for n in ast.walk(st):
                    if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
                        bind(n.targets[0].id, self.ty(n.value))
                    elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name) and n.value is not None:
                        bind(n.target.id, self.ty(n.value))
                    elif isinstance(n, (ast.For, ast.comprehension)):
                        it = self.ty(n.iter)
                        el = it[5:-1] if it and it.startswith("list[") else "int" if isinstance(n.iter, ast.Call) \
                            and getattr(n.iter.func, "id", "") == "range" else None
                        if isinstance(n.target, ast.Name):
                            bind(n.target.id, el)
            for st in body:
                for n in ast.walk(st):
                    if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store) and n.id not in seen:
                        bind(n.id, None)
            if new == self.env:
                break
            self.env = new

    def ty(self, e):
        """The declared type of an expression as text ("int", "float", "list[int]", a record name), or None when it is not known."""
        num = {"int", "float"}
        if isinstance(e, ast.Constant):
            return {bool: "bool", int: "int", float: "float", str: "str"}.get(type(e.value))
        if isinstance(e, ast.Name):
            return self.env.get(e.id)
        if isinstance(e, ast.UnaryOp):
            t = self.ty(e.operand)
            return t if t in num and isinstance(e.op, (ast.USub, ast.UAdd)) else None
        if isinstance(e, ast.BinOp):
            a, b = self.ty(e.left), self.ty(e.right)
            if a in num and b in num:
                return "float" if isinstance(e.op, ast.Div) or "float" in (a, b) else "int"
            return a if a == b and isinstance(e.op, ast.Add) and a is not None and (a == "str" or a.startswith("list[")) else None
        if isinstance(e, ast.IfExp):
            a, b = self.ty(e.body), self.ty(e.orelse)
            return a if a == b else "float" if {a, b} == num else None
        if isinstance(e, ast.Subscript):
            t = self.ty(e.value)
            return t[5:-1] if t and t.startswith("list[") and not isinstance(e.slice, ast.Slice) else None
        if isinstance(e, ast.Attribute):
            t = self.ty(e.value)
            d = self.defs.get(t) if t else None
            return next((f["type"].replace(" ", "") for f in d.get("fields", ()) if f["name"] == e.attr), None) if d else None
        if isinstance(e, ast.ListComp):
            t = self.ty(e.elt)
            return f"list[{t}]" if t else None
        if isinstance(e, ast.List):
            ts = {self.ty(x) for x in e.elts}
            return f"list[{ts.pop()}]" if len(ts) == 1 and None not in ts else None
        if isinstance(e, ast.Call) and isinstance(e.func, ast.Name):
            f = e.func.id
            kind = self.kinds.get(f)
            if kind in ("op", "fn", "adapter", "tool"):
                d = self.tool if kind == "tool" and f == self.tool.get("name") else self.defs.get(f)
                return (d.get("returns") or "").replace(" ", "") or None if d else None
            if kind is None and f in ("len", "int"):
                return "int"
            if kind is None and f in ("float", "sqrt"):
                return "float"
            if kind is None and f == "sum" and e.args:
                t = self.ty(e.args[0])
                return t[5:-1] if t in ("list[int]", "list[float]") else None
            if kind is None and f in ("min", "max", "abs") and e.args:
                ts = [self.ty(a) for a in e.args]
                if len(ts) == 1 and ts[0] and ts[0].startswith("list[") and f != "abs":
                    ts = [ts[0][5:-1]]
                return ts[0] if len(set(ts)) == 1 and ts[0] in num else "float" if set(ts) == num else None
        return None

    def uid(self, p):
        self.n += 1
        return f"_{p}{self.n}"

    # -- expressions
    def test(self, e):
        return self.ex(e)                                 # R73: the check makes every condition a bool

    def ex(self, e):
        m = getattr(self, "ex_" + type(e).__name__, None)
        if m is None:
            raise Unsupported(f"{type(e).__name__} is not supported by the TypeScript target")
        return m(e)

    def ex_Constant(self, e):
        v = e.value
        if v is None:
            return "null"
        if isinstance(v, bool):
            return "true" if v else "false"
        if isinstance(v, str):
            return _js(v)
        if isinstance(v, int):
            if abs(v) > 2 ** 53 - 1:
                raise Unsupported("an integer beyond 2**53 - 1 is not exact in TypeScript")
            return str(v)
        if isinstance(v, float):
            return repr(v)
        if isinstance(v, bytes):
            return f"Uint8Array.from({_js(list(v))})"
        raise Unsupported(f"constant {v!r}")

    def ex_Name(self, e):
        if e.id in ("True", "False", "None"):
            return {"True": "true", "False": "false", "None": "null"}[e.id]
        return e.id

    def ex_JoinedStr(self, e):
        parts = []
        for v in e.values:
            if isinstance(v, ast.FormattedValue):
                if v.conversion not in (-1, 115) or v.format_spec is not None:
                    raise Unsupported("an f-string with a conversion or a format spec")
                parts.append(f"rt.str({self.ex(v.value)})")
            else:
                parts.append(_js(v.value))
        return "(" + (" + ".join(parts) or '""') + ")"

    def ex_Attribute(self, e):
        return f"{self.ex(e.value)}.{e.attr}"

    def ex_Subscript(self, e):
        return f"rt.sub({self.ex(e.value)}, {self.ex(e.slice)})"

    def ex_Compare(self, e):
        terms, left = [], e.left
        for op, right in zip(e.ops, e.comparators):
            terms.append(self.cmp(op, left, right))
            if len(e.ops) > 1 and not isinstance(right, (ast.Name, ast.Constant, ast.Attribute)):
                raise Unsupported("a chained comparison whose middle operand is not a name, a constant or an attribute")
            left = right
        return terms[0] if len(terms) == 1 else "(" + " && ".join(terms) + ")"

    def cmp(self, op, l, r):
        a, b = self.ex(l), self.ex(r)
        if isinstance(op, (ast.Is, ast.IsNot)):
            if not (isinstance(r, ast.Constant) and r.value is None):
                raise Unsupported("`is` is supported only against None")
            return f"({a} {'===' if isinstance(op, ast.Is) else '!=='} null)"
        table = {ast.Eq: f"rt.eq({a}, {b})", ast.NotEq: f"!rt.eq({a}, {b})", ast.Lt: f"rt.lt({a}, {b})", ast.LtE: f"rt.le({a}, {b})",
                 ast.Gt: f"rt.gt({a}, {b})", ast.GtE: f"rt.ge({a}, {b})", ast.In: f"rt.contains({b}, {a})",
                 ast.NotIn: f"!rt.contains({b}, {a})"}
        if type(op) not in table:
            raise Unsupported(f"comparison {type(op).__name__}")
        return table[type(op)]

    def ex_BoolOp(self, e):
        return "(" + (" && " if isinstance(e.op, ast.And) else " || ").join(self.ex(v) for v in e.values) + ")"

    def ex_UnaryOp(self, e):
        if isinstance(e.op, ast.Not):
            return f"!{self.paren_test(e.operand)}"
        return f"({'-' if isinstance(e.op, ast.USub) else '+'}{self.ex(e.operand)})"

    def paren_test(self, e):
        s = self.test(e)
        return s if isinstance(e, (ast.Name, ast.Attribute)) or s.startswith("(") or s.startswith("rt.T(") else f"({s})"

    def ex_BinOp(self, e):
        a, b = self.ex(e.left), self.ex(e.right)
        f = {ast.Add: "add", ast.Mult: "mul", ast.FloorDiv: "floordiv", ast.Mod: "mod", ast.Div: "div"}.get(type(e.op))
        if isinstance(e.op, ast.Sub):
            f = "minus"
        if f in ("add", "minus", "mul"):                  # R98 F5: the form follows the declared types, not the value
            ta, tb = self.ty(e.left), self.ty(e.right)
            if ta in ("int", "float") and tb in ("int", "float"):
                f = ("i" if ta == tb == "int" else "f") + f
        if f:
            return f"rt.{f}({a}, {b})"
        raise Unsupported(f"operator {type(e.op).__name__}")

    def ex_IfExp(self, e):
        return f"({self.test(e.test)} ? {self.ex(e.body)} : {self.ex(e.orelse)})"

    def ex_List(self, e):
        return "[" + ", ".join(self.ex(x) for x in e.elts) + "]"

    ex_Tuple = ex_List

    def ex_Dict(self, e):
        items = []
        for k, v in zip(e.keys, e.values):
            if not (isinstance(k, ast.Constant) and isinstance(k.value, str)):
                raise Unsupported("a dict key that is not a string constant")
            items.append(f"{_js(k.value)}: {self.ex(v)}")
        return "{" + ", ".join(items) + "}"

    def ex_ListComp(self, e):
        r, first = self.uid("r"), self.uid("i")
        out = f"{r}.push({self.ex(e.elt)});"
        for i, g in reversed(list(enumerate(e.generators))):
            conds = [self.test(c) for c in g.ifs]
            body = f"if ({' && '.join(conds)}) {{ {out} }}" if conds else out
            src = first if i == 0 else self.ex(g.iter)
            out = f"for await (const {self.target(g.target, True)} of {src}) {{ {body} }}"
        return (f"(await (async ({first}⟦: any⟧) => {{ const {r}⟦: any[]⟧ = []; {out} return {r}; }})"
                f"({self.iter_expr(e.generators[0].iter)}))")

    def target(self, t, decl=False):
        if isinstance(t, ast.Name):
            return t.id
        if isinstance(t, ast.Tuple) and all(isinstance(x, ast.Name) for x in t.elts):
            return "[" + ", ".join(x.id for x in t.elts) + "]"
        raise Unsupported("a loop target other than a name or a tuple of names")

    def iter_expr(self, it):
        if isinstance(it, ast.Call) and getattr(it.func, "id", "") == "every":
            args = self.args(it, ("interval", "timeout"))
            return f"ctx.every({', '.join(args)})"
        return self.ex(it)

    def args(self, call, params):
        """positional arguments in the order of `params`; keywords fill their place, gaps are undefined."""
        out = [self.ex(a) for a in call.args]
        if call.keywords:
            slots = list(out) + ["undefined"] * (len(params) - len(out))
            for k in call.keywords:
                if k.arg not in params:
                    raise Unsupported(f"unknown keyword {k.arg!r}")
                slots[params.index(k.arg)] = self.ex(k.value)
            while slots and slots[-1] == "undefined":
                slots.pop()
            out = slots
        return out

    def ex_Call(self, e):
        f = e.func
        if isinstance(f, ast.Attribute):
            if isinstance(f.value, ast.Name) and self.kinds.get(f.value.id) == "store":
                if f.attr not in ("get", "set", "append"):
                    raise Unsupported(f"store method {f.attr}")
                return f"(await ctx.store({f.value.id}).{f.attr}({', '.join(self.ex(a) for a in e.args)}))"
            if f.attr in METHODS:
                recv, args = self.ex(f.value), [self.ex(a) for a in e.args]
                if f.attr == "join":
                    return f"rt.join({recv}, {args[0]})"
                return f"rt.{f.attr}({', '.join([recv] + args)})"
            raise Unsupported(f"method .{f.attr}()")
        if not isinstance(f, ast.Name):
            raise Unsupported("a call of something that is not a name")
        name, kind = f.id, self.kinds.get(f.id)
        if kind == "record":
            if e.args:
                raise Unsupported("a record takes keyword arguments only")
            return f"{name}({{{', '.join(f'{k.arg}: {self.ex(k.value)}' for k in e.keywords)}}})"
        if kind in ("op", "fn", "tool"):
            d = self.defs[name] if name in self.defs else self.tool
            return f"(await {name}(ctx{''.join(', ' + a for a in self.args(e, [p['name'] for p in d['params']]))}))"
        if kind == "scope":
            raise Unsupported("a scope is used in a with statement only")
        if kind == "adapter":
            return f"(await ctx.adapter({_js(name)})({', '.join(self.ex(a) for a in e.args)}))"
        if name == "attempt":
            call = ast.Call(func=e.args[0], args=e.args[1:], keywords=e.keywords)          # R75: attempt(f, a) is the call f(a)
            return f"(await rt.attempt(async () => {self.ex(call)}))"
        if name == "iso_date":
            return f"ctx.iso_date({', '.join(self.args(e, ('days_ago',)))})"
        if name in BUILTINS:
            rtname, params = BUILTINS[name]
            if params is None:
                args = [self.ex(a) for a in e.args]
                if e.keywords:
                    raise Unsupported(f"keyword arguments of {name}")
            else:
                args = self.args(e, params)
            if name == "part":
                args = [a if a != "undefined" else "null" for a in args]
            if name == "sum" and e.args and self.ty(e.args[0]) in ("list[int]", "list[float]"):
                rtname = "isum" if self.ty(e.args[0]) == "list[int]" else "fsum"        # R98 F5
            return f"rt.{rtname}({', '.join(args)})"
        raise Unsupported(f"call of {name!r}")

    # -- statements
    def stores_of(self, stmts):
        """names assigned anywhere in the statements (not in comprehensions), for hoisting."""
        names = []

        def add(t):
            for x in ([t] if isinstance(t, ast.Name) else t.elts if isinstance(t, ast.Tuple) else []):
                if isinstance(x, ast.Name) and x.id not in names:
                    names.append(x.id)

        def walk(ss):
            for s in ss:
                if isinstance(s, ast.Assign):
                    for t in s.targets:
                        add(t)
                elif isinstance(s, ast.AnnAssign):
                    if s.value is not None:
                        add(s.target)
                elif isinstance(s, ast.For):
                    add(s.target)
                    walk(s.body)
                elif isinstance(s, (ast.If,)):
                    walk(s.body)
                    walk(s.orelse)
                elif isinstance(s, ast.With):
                    walk(s.body)
        walk(stmts)
        return names

    def block(self, stmts, ind):
        return "\n".join(self.stmt(s, ind) for s in stmts) or ind + ";"

    def stmt(self, s, ind):
        m = getattr(self, "st_" + type(s).__name__, None)
        if m is None:
            raise Unsupported(f"{type(s).__name__} is not supported by the TypeScript target")
        return m(s, ind)

    def st_Assign(self, s, ind):
        if len(s.targets) != 1 or not isinstance(s.targets[0], ast.Name):
            raise Unsupported("an assignment target other than one name")
        return f"{ind}{s.targets[0].id} = {self.ex(s.value)};"

    def st_AnnAssign(self, s, ind):
        if s.value is None:
            return ind + ";"
        return f"{ind}{self.ex(s.target)} = {self.ex(s.value)};"

    def st_If(self, s, ind):
        out = f"{ind}if ({self.test(s.test)}) {{\n{self.block(s.body, ind + '  ')}\n{ind}}}"
        if s.orelse:
            out += f" else {{\n{self.block(s.orelse, ind + '  ')}\n{ind}}}"
        return out

    def st_For(self, s, ind):
        if s.orelse:
            raise Unsupported("for ... else")
        t = self.target(s.target)
        return f"{ind}for await ({t} of {self.iter_expr(s.iter)}) {{\n{self.block(s.body, ind + '  ')}\n{ind}}}"

    def st_With(self, s, ind):
        if not s.items:
            raise Unsupported("with: no items")
        item, rest = s.items[0], s.items[1:]
        if item.optional_vars is not None:
            raise Unsupported("with ... as")
        call = item.context_expr
        if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name)):
            raise Unsupported("with: not a call of a scope")
        name, kind = call.func.id, self.kinds.get(call.func.id)
        r, f, ev = self.uid("r"), self.uid("f"), self.uid("e")
        if kind == "scope":
            d = self.defs[name]
            enter = f"await {name}(ctx{''.join(', ' + a for a in self.args(call, [p['name'] for p in d['params']]))})"
        elif kind == "adapter":
            enter = f"await ctx.adapter({_js(name)})({', '.join(self.ex(a) for a in call.args)})"
        else:
            raise Unsupported("with: not a scope or a scope adapter")
        inner = self.stmt(ast.With(items=rest, body=s.body), ind + "  ") if rest else self.block(s.body, ind + "  ")
        return (f"{ind}{{\n{ind}  const {r} = {enter};\n{ind}  let {f} = false;\n{ind}  try {{\n{inner}\n{ind}  }} "
                f"catch ({ev}) {{ {f} = true; throw {ev}; }} finally {{ await {r}({f}); }}\n{ind}}}")

    def st_Return(self, s, ind):
        if self.streaming:
            return f"{ind}return;"            # a stream tool's body is a generator: `return` ends it (R91)
        return f"{ind}return {self.ex(s.value) if s.value is not None else 'null'};"

    def st_Break(self, s, ind):
        return ind + "break;"

    def st_Continue(self, s, ind):
        return ind + "continue;"

    def st_Expr(self, s, ind):
        v = s.value
        if isinstance(v, ast.Call) and isinstance(v.func, ast.Name):
            n = v.func.id
            if n == "fail":
                a = [self.ex(x) for x in v.args]
                st = next((self.ex(k.value) for k in v.keywords if k.arg == "status"), None)        # R85.2
                if st is not None:
                    a += ['""'] * (2 - len(a)) + [st]
                return f"{ind}throw new rt.ToolFail({', '.join(a)});"
            if n in ("flag", "note"):
                return f"{ind}ctx.{n}({', '.join(self.ex(a) for a in v.args)});"
        if isinstance(v, ast.Yield):                    # R91: `yield value` of a stream tool
            return f"{ind}yield {self.ex(v.value)};"
        if isinstance(v, ast.Constant):
            return ind + ";"
        return f"{ind}{self.ex(v)};"


# ---- definitions ---------------------------------------------------------------------------------
def _stmts(dicts):
    return [dict_to_node(d) for d in dicts]


def _fn_params(d):
    """fn and scope parameters: a default is a literal node in d['defaults']."""
    parts, pro = ["ctx⟦: rt.Ctx⟧"], []
    for p in d["params"]:
        n, dflt = p["name"], d["defaults"].get(p["name"])
        if dflt is None:
            parts.append(f"{n}⟦: any⟧")
        else:
            parts.append(f"{n}⟦: any⟧ = {_js(literal_value(dict_to_node(dflt)))}")
    return ", ".join(parts), pro


def _hoist(em, stmts, params):
    names = [n for n in em.stores_of(stmts) if n not in params]
    return [f"  let {n}⟦: any⟧;" for n in names]


def gen_record(d, known):
    fields, ifields, init, defs = [], [], [], []
    for f in d["fields"]:
        t, s = _ty(f["type"], known)
        dflt = literal_value(dict_to_node(f["default"])) if f["default"] is not None else None
        has = f["default"] is not None
        ifields.append(f"  {f['name']}: {t};")
        init.append(f"  {f['name']}{'?' if has else ''}: {t};")
        defs.append("{name:%s,schema:%s,req:%s%s}" % (_js(f["name"]), s, "false" if has else "true", f",def:{_js(dflt)}" if has else ""))
    n = d["name"]
    ifaces = (f"export interface {n} {{\n" + "\n".join(ifields) + "\n}\n"
              f"export interface {n}Init {{\n" + "\n".join(init) + "\n}")
    return (f"⟦{ifaces}⟧\n"
            f"const _R_{n}⟦: rt.RecDef⟧ = {{name:{_js(n)},fields:[{','.join(defs)}]}};\n"
            f"export function {n}(kw⟦: {n}Init⟧)⟦: {n}⟧ {{ return rt.mkRec(_R_{n}, kw⟦ as any⟧)⟦ as {n}⟧; }}",
            ifaces + f"\nexport declare function {n}(kw: {n}Init): {n};")


def gen_store(d, known):
    if not isinstance(d["best_effort"], bool):
        raise ValueError(f"store {d['name']}: best_effort is a bool, not {d['best_effort']!r}")
    return (f"const {d['name']} = new rt.StoreDecl({_js(d['store'])}, {_ty(d['type'], known)[1]}, "
            f"{_js(literal_value(dict_to_node(d['default']))) if d['default'] is not None else 'null'}, {_js(d['per'])}, "
            f"{_js(d['best_effort'])});")


def gen_op(d, em, known):
    names = {p["name"] for p in d["params"]}
    path_node = dict_to_node(d["path_node"])
    nodes = [path_node] + [dict_to_node(v) for v in d["options"].values()]
    for e in nodes:
        why = unsafe_op_expr(e, names)
        if why:
            raise ValueError(f"op {d['name']}: {why}")
    if isinstance(path_node, ast.JoinedStr):
        path = " + ".join(f"rt.q({em.ex(v.value)})" if isinstance(v, ast.FormattedValue) else _js(v.value) for v in path_node.values) or '""'
    else:
        path = em.ex(path_node)
    unknown = set(d["options"]) - set(OP_OPTIONS)
    if unknown:
        raise ValueError(f"{d['name']}: unknown op option {sorted(unknown)}")
    opts = {k: em.ex(dict_to_node(v)) for k, v in d["options"].items()}
    ret = d["returns"]
    if ret.startswith("Stream["):
        opts.setdefault("stream", '"sse"')
    schema = _schema_of_item(ret, known)
    o = ", ".join(f"{k}: {v}" for k, v in opts.items())
    params = "".join(f", {p['name']}⟦: any⟧" for p in d["params"])
    return (f"async function {d['name']}(ctx⟦: rt.Ctx⟧{params})⟦: Promise<any>⟧ {{\n"
            f"  return await ctx.op({_js(d['method'])}, {_js(d['base'])}, {path}, {schema}, {{{o}}});\n}}")


def gen_fn(d, em):
    body = _stmts(d["body"])
    em.begin(d["params"], body)
    head, pro = _fn_params(d)
    hoist = _hoist(em, body, {p["name"] for p in d["params"]})
    return "\n".join([f"async function {d['name']}({head})⟦: Promise<any>⟧ {{"] + pro + hoist + [em.block(body, "  "), "  return null;", "}"])


def gen_scope(d, em):
    body = _stmts(d["body"])
    i = next(k for k, s in enumerate(body) if isinstance(s, ast.Expr) and isinstance(s.value, ast.Yield))     # R76
    pre, post = body[:i], body[i + 1:]
    em.begin(d["params"], body)
    head, pro = _fn_params(d)
    hoist = _hoist(em, body, {p["name"] for p in d["params"]})
    return "\n".join([f"async function {d['name']}({head})⟦: Promise<rt.Release>⟧ {{"] + pro + hoist
                     + [em.block(pre, "  "), "  return async (_failed⟦: boolean⟧) => {", "    try {", em.block(post, "      "),
                        "    } catch (_e) {",
                        "      if (!(_e instanceof rt.ToolFail)) throw _e;",
                        "      if (!_failed) ctx.flag(_e.kind, _e.message);",
                        "    }", "  };", "}"])


def gen_adapter(d, known):
    ps = []
    for p in d["params"]:
        t = _ty(p["type"], known)[0] if p.get("type") else "any"
        ps.append(f"{p['name']}{'?' if not p.get('required', True) else ''}: {t}")
    if d["opts"].get("scope"):
        ret = "rt.Release | Promise<rt.Release>"
    else:
        r = _ty(d["returns"], known)[0] if d.get("returns") and d["returns"] != "None" else "void"
        ret = f"{r} | Promise<{r}>"
    return f"  {d['name']}({', '.join(ps)}): {ret};"


TARGET = "typescript"


def _generate(t):
    if t.get("targets") is not None and TARGET not in t["targets"]:          # R70
        raise ValueError(f"tool {t.get('name')!r} does not list the target {TARGET!r} (its targets: {sorted(t['targets'])}); "
                         "the TypeScript generator writes nothing for it")
    if t.get("check") != []:
        raise ValueError(f"{t.get('name')}: generate_ts() needs a tool whose check passed; check said {t.get('check')!r}")
    defs = t["defs"]
    _check_names(t, defs)
    known = {n for n, d in defs.items() if d["kind"] in ("record", "settings")}
    kinds = {n: d["kind"] for n, d in defs.items()}
    kinds[t["name"]] = "tool"
    name = t["name"]
    em = Emit(kinds, defs, t)
    svc = next((d for d in defs.values() if d["kind"] == "service"), None)
    errors, timeout, error_text = {}, 10, None
    if svc:
        kw = {k["arg"]: k["value"] for k in svc["node"]["keywords"]}
        errors = ast.literal_eval(ast.unparse(dict_to_node(kw["errors"]))) if "errors" in kw else {}
        timeout = ast.literal_eval(ast.unparse(dict_to_node(kw["timeout"]))) if "timeout" in kw else 10
        error_text = ast.literal_eval(ast.unparse(dict_to_node(kw["error_text"]))) if "error_text" in kw else None
    dts = ['import * as rt from "./rt.js";', "export declare const ToolFail: typeof rt.ToolFail;", "export type ToolFail = rt.ToolFail;"]
    parts = [f"// Generated by tooldef (TypeScript target) from the tool {name!r}. Do not edit.\n"
             'import * as rt from "./rt.js";\n\nexport const ToolFail = rt.ToolFail;\n⟦export type ToolFail = rt.ToolFail;⟧\n'
             f"const _UNSET⟦: any⟧ = Symbol(\"unset\");\nconst _ERRORS⟦: Record<number, string>⟧ = {{{', '.join(f'{k}: {_js(v)}' for k, v in errors.items())}}};\n"
             f"const _TIMEOUT = {timeout};\nconst _ERROR_TEXT⟦: string | null⟧ = {_js(error_text) if error_text is not None else 'null'};\n"
             f"const _ADAPTERS⟦: rt.AdapterSpec⟧ = {_js({n: [sorted(d['opts'].get('errors') or []), bool(d['opts'].get('scope'))] for n, d in defs.items() if d['kind'] == 'adapter'})};"]
    for d in sorted((d for d in defs.values() if d["kind"] in ("record", "settings")), key=lambda d: d["order"]):
        code, decl = gen_record(d, known)
        parts.append(code)
        dts.append(decl)
    parts += [gen_store(d, known) for d in defs.values() if d["kind"] == "store"]
    adapters = [gen_adapter(d, known) for d in defs.values() if d["kind"] == "adapter"]
    iface = "export interface Adapters {\n" + "\n".join(adapters) + "\n}"
    parts.append(f"⟦{iface}⟧")
    dts.append(iface)
    for d in defs.values():
        if d["kind"] == "op":
            parts.append(gen_op(d, em, known))
        elif d["kind"] == "fn":
            parts.append(gen_fn(d, em))
        elif d["kind"] == "scope":
            parts.append(gen_scope(d, em))
    # the tool
    ret_t = _ty(t["returns"], known)[0] if t["returns"] else "null"
    pfields = []
    for p in t["params"]:
        ty = _ty(p["type"], known)[0] if p.get("type") else "any"
        if "settings" in p:                                  # R94: a value for the class may be given; the surface fills it otherwise
            pfields.append(f"  {p['name']}?: {ty}Init;")
        else:
            pfields.append(f"  {p['name']}{'' if p['required'] else '?'}: {ty};")
    iface = "export interface Params {\n" + "\n".join(pfields) + "\n}"
    parts.append(f"⟦{iface}⟧")
    dts.append(iface)
    if t["native"]:
        parts.append(f"async function {name}(ctx⟦: rt.Ctx⟧, ..._⟦: any[]⟧)⟦: Promise<any>⟧ {{\n"
                     "  throw new rt.ToolFail(\"native\", \"header-only tool: the body is hand-written per target\");\n}")
    else:
        body = _stmts(t["body"])
        stream = bool(t["stream"])
        em.streaming = stream
        em.begin(t["params"], body)
        head = ", ".join(["ctx⟦: rt.Ctx⟧"] + [f"{p['name']}⟦: any⟧" for p in t["params"]])
        hoist = _hoist(em, body, {p["name"] for p in t["params"]})
        if stream:                                      # R91: an async generator; the body runs as `run` reads the stream (spec 10.3)
            lines = [f"async function* {name}({head})⟦: AsyncGenerator<any, void, undefined>⟧ {{"] + hoist
            lines += [em.block(body, "  "), "}"]
        else:
            lines = [f"async function {name}({head})⟦: Promise<any>⟧ {{"] + hoist
            lines += [em.block(body, "  "), "  return null;", "}"]
        parts.append("\n".join(lines))
    if t["stream"] and not t["native"]:                 # the stream is read here, so a failure in the body arrives here
        call_tool = (f"(async () => {{ const _items⟦: any[]⟧ = []; for await (const _x of (({name})⟦ as (...a: any[]) => AsyncGenerator<any>⟧)"
                     f"(ctx, ...kw)) _items.push(_x); return _items; }})()")
    else:
        call_tool = f"(({name})⟦ as (...a: any[]) => Promise<any>⟧)(ctx, ...kw)"
    spec = [[p["name"], p["required"], p["default"]] for p in t["params"]]
    int_args = [[i, int_arg_form(p.get("type"))] for i, p in enumerate(t["params"]) if int_arg_form(p.get("type"))]
    sets = ", ".join(f"{p['name']}: [{p['settings']}, {_js([[f['name'], f['setting'], literal_value(dict_to_node(f['default']))] for f in defs[p['settings']]['fields']])}]"
                     for p in t["params"] if "settings" in p)
    parts.append(f'''const _PARAMS⟦: [string, boolean, unknown][]⟧ = {_js(spec)};
const _SETTINGS⟦: Record<string, [(kw: any) => any, [string, string, unknown][]]>⟧ = {{{sets}}};
const _INT_ARGS⟦: [number, string][]⟧ = {_js(int_args)};
export const TOOL = {_js(name)};

⟦export interface RunOpts extends rt.RunOptions {{
  params: Params;
}}⟧

export async function run(svc⟦: rt.Svc⟧, adapters⟦: Adapters | null⟧, opts⟦: RunOpts⟧)⟦: Promise<rt.Outcome<{ret_t}>>⟧ {{
  const ctx = new rt.Ctx(svc, adapters, opts, _ERRORS, _TIMEOUT, _ERROR_TEXT, _ADAPTERS);
  const given⟦: Record<string, any>⟧ = {{ ...opts.params }};
  const kw⟦: any[]⟧ = [];
  for (const [pname, required, dflt] of _PARAMS) {{
    if (Object.prototype.hasOwnProperty.call(given, pname)) {{
      kw.push(Object.prototype.hasOwnProperty.call(_SETTINGS, pname) ? _SETTINGS[pname][0](given[pname]) : given[pname]);
      delete given[pname];
    }} else if (Object.prototype.hasOwnProperty.call(_SETTINGS, pname)) {{
      const [mk, fields] = _SETTINGS[pname];
      kw.push(mk(Object.fromEntries(fields.map(([f, n, d]) => [f, ctx.setting(n, d)]))));
    }} else if (required) throw new TypeError(`missing argument ${{pname}}`);
    else kw.push(dflt);
  }}
  if (Object.keys(given).length) throw new TypeError(`unknown arguments ${{Object.keys(given).sort().join(", ")}}`);
  let out⟦: any⟧;
  try {{
    rt.checkArgs(kw, _INT_ARGS);
    out = await {call_tool};
  }} catch (e) {{
    if (e instanceof rt.PyIndexError) throw new rt.ToolFail("index", e.message);
    if (e instanceof rt.PyValueError) throw new rt.ToolFail("value", e.message);
    throw e;
  }}
  return {{ value: out, json: rt.toJson(out), flags: ctx.flags, notes: ctx.notes }};
}}
''')
    dts.append("export declare const TOOL: string;")
    dts.append(f"export declare function run(svc: rt.Svc, adapters: Adapters | null, opts: RunOpts): Promise<rt.Outcome<{ret_t}>>;")
    return "\n\n".join(parts) + "\n", "\n".join(dts) + "\n"


_MARK = re.compile("⟦(.*?)⟧", re.S)


def generate_ts_files(t):
    """tool IR -> the two forms of R71, written here with no compiler: `ts` (the checked module), and `js` with `d.ts`
    (the no-build ES module and its declarations). All three import `./rt.js`; see RT_JS and RT_DTS."""
    text, dts = _generate(t)
    return {"ts": _MARK.sub(r"\1", text), "js": _MARK.sub("", text), "d.ts": dts}


def generate_ts(t):
    """tool IR -> source text of the checked TypeScript module with `run(svc, adapters, opts)`."""
    return generate_ts_files(t)["ts"]
