"""R90: the closed list of top-level forms of a tool file. The direct run executes the file, so the checker refuses every
top-level statement that is not one of these (applied to the file and to each sibling it imports):

  * `from tooldef import names` and `from typing import names`, and `from sibling import names` (no `*`, no `as`);
  * `name = service(...)`, `store(...)`, `secret(...)` or `bearer(...)`, with value forms only;
  * `class X(Record)` or `class X(Settings)` (R94) whose body is a docstring, `pass`, and annotated fields with value forms only;
  * a decorated `def` (decorators tool, fn, scope, adapter, `<service>.op`, `<service>.adapter`, with value forms only), whose
    annotations and defaults are value forms. The body is checked by the rest of the checker and does not run at load;
  * a module docstring.

A value form is what a declaration needs and nothing that runs code: a constant, a name, a list, tuple, set or dict of value
forms, `-` or `not` on a constant, `A | B`, a subscript of list, dict, Literal, Annotated, Stream or Result, and a call of
S, secret, bearer, H or P with value forms. No attribute, no other call, no lambda, no comprehension, no f-string.
"""
import ast

TYPE_HEADS = {"list", "dict", "tuple", "Literal", "Annotated", "Stream", "Result"}
VALUE_CALLS = {"S", "secret", "bearer", "H", "P"}
ASSIGN_CALLS = {"service", "store", "secret", "bearer"}
DECORATORS = {"tool", "fn", "scope", "adapter"}
SERVICE_DECORATORS = {"op", "adapter"}
BASES = {"Record", "Settings"}


def _tooldef_names():
    from . import lang
    return set(lang.__all__)


def value_form(n):
    """True when n is a value form: it names or builds data and runs no code of the file."""
    if isinstance(n, ast.Constant):
        return True
    if isinstance(n, ast.Name):
        return not (n.id.startswith("__") and n.id.endswith("__"))
    if isinstance(n, (ast.List, ast.Tuple, ast.Set)):
        return all(value_form(e) for e in n.elts)
    if isinstance(n, ast.Dict):
        return all(k is not None and value_form(k) and value_form(v) for k, v in zip(n.keys, n.values))
    if isinstance(n, ast.UnaryOp):
        return isinstance(n.op, (ast.USub, ast.UAdd, ast.Not)) and isinstance(n.operand, ast.Constant)
    if isinstance(n, ast.BinOp):
        return isinstance(n.op, ast.BitOr) and value_form(n.left) and value_form(n.right)
    if isinstance(n, ast.Subscript):
        return isinstance(n.value, ast.Name) and n.value.id in TYPE_HEADS and not isinstance(n.slice, ast.Slice) and value_form(n.slice)
    if isinstance(n, ast.Call):
        return _call_ok(n, VALUE_CALLS)
    return False


def literal_form(n):
    """True when n is a literal: a constant, `-` or `+` on a number, or a list, tuple, set or dict of literals. A name is not one."""
    if isinstance(n, ast.Constant):
        return True
    if isinstance(n, ast.UnaryOp):
        return isinstance(n.op, (ast.USub, ast.UAdd)) and isinstance(n.operand, ast.Constant)
    if isinstance(n, (ast.List, ast.Tuple, ast.Set)):
        return all(literal_form(e) for e in n.elts)
    if isinstance(n, ast.Dict):
        return all(k is not None and literal_form(k) and literal_form(v) for k, v in zip(n.keys, n.values))
    return False


TYPE_HEADS_ANN = {"list", "dict", "Literal", "Annotated", "Stream", "Result"}


def type_form(n):
    """True when n is a type annotation: a name, None, list[T], dict[str, T], Literal[constants], Annotated[T, P(...)], Stream[T],
    Result[T], or `T | U`. A string is refused everywhere except as a constant inside Literal[...] (the run time once ran it)."""
    if isinstance(n, ast.Constant):
        return n.value is None
    if isinstance(n, ast.Name):
        return not (n.id.startswith("__") and n.id.endswith("__"))
    if isinstance(n, ast.BinOp):
        return isinstance(n.op, ast.BitOr) and type_form(n.left) and type_form(n.right)
    if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name) and n.value.id in TYPE_HEADS_ANN \
            and not isinstance(n.slice, ast.Slice):
        h, sl = n.value.id, n.slice
        els = sl.elts if isinstance(sl, ast.Tuple) else [sl]
        if h == "Literal":
            return all(isinstance(e, ast.Constant) or (isinstance(e, ast.UnaryOp) and isinstance(e.op, ast.USub)
                                                        and isinstance(e.operand, ast.Constant)) for e in els)
        if h == "dict":
            return len(els) == 2 and isinstance(els[0], ast.Name) and els[0].id == "str" and type_form(els[1])
        if h == "Annotated":
            return len(els) >= 2 and type_form(els[0]) and all(isinstance(e, ast.Call) and _call_ok(e, VALUE_CALLS) for e in els[1:])
        return not isinstance(sl, ast.Tuple) and type_form(sl)
    return False


def _call_ok(n, names):
    return isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in names and all(value_form(a) for a in n.args) \
        and all(k.arg is not None and value_form(k.value) for k in n.keywords)


def decorator_form(d):
    f = d.func if isinstance(d, ast.Call) else d
    if isinstance(f, ast.Name):
        ok = f.id in DECORATORS
    else:
        ok = isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.attr in SERVICE_DECORATORS
    if not ok:
        return False
    return not isinstance(d, ast.Call) or (all(value_form(a) for a in d.args)
                                           and all(k.arg is not None and value_form(k.value) for k in d.keywords))


def check_toplevel(tree):
    """tree -> [(line, message)] for each top-level statement that is not on the closed list."""
    taken = _tooldef_names() | {"service", "store", "secret", "bearer", "tool", "fn", "scope", "adapter", "H", "P", "S", "Settings"}
    out = []

    def bad(node, msg):
        out.append((getattr(node, "lineno", 0), f"top level: {msg} (a tool file may hold only declarations: R90)"))

    def named(node, name, what):
        if name in taken or (name.startswith("__") and name.endswith("__")):
            bad(node, f"{what} {name!r} would shadow a tooldef name or is a dunder name")

    for i, st in enumerate(tree.body):
        if i == 0 and isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant) and isinstance(st.value.value, str):
            continue
        if isinstance(st, ast.ImportFrom):
            if st.level or not st.module:
                bad(st, "a relative import")
            elif any(a.name == "*" or a.asname for a in st.names):
                bad(st, "an import with * or as")
        elif isinstance(st, ast.Assign):
            ok = len(st.targets) == 1 and isinstance(st.targets[0], ast.Name) and _call_ok(st.value, ASSIGN_CALLS)
            if ok:
                named(st, st.targets[0].id, "the name")
            else:
                bad(st, "an assignment other than `name = service|store|secret|bearer(value forms)`")
        elif isinstance(st, ast.ClassDef):
            if st.name.startswith("__") and st.name.endswith("__"):
                bad(st, f"the class {st.name!r} is a dunder name")        # a record may share a tooldef name: it holds no code
            if not (len(st.bases) == 1 and isinstance(st.bases[0], ast.Name) and st.bases[0].id in BASES
                    and not st.keywords and not st.decorator_list):
                bad(st, f"class {st.name}: a record is `class X(Record)` or `class X(Settings)` with no keyword and no decorator")
            for j, b in enumerate(st.body):
                if j == 0 and isinstance(b, ast.Expr) and isinstance(b.value, ast.Constant) and isinstance(b.value.value, str):
                    continue
                if isinstance(b, ast.Pass):
                    continue
                if isinstance(b, ast.AnnAssign) and isinstance(b.target, ast.Name) and type_form(b.annotation) \
                        and (b.value is None or value_form(b.value)):
                    continue
                bad(b, f"class {st.name}: only annotated fields with value forms are allowed in a record body")
        elif isinstance(st, ast.FunctionDef):
            named(st, st.name, "the function")
            if not st.decorator_list or not all(decorator_form(d) for d in st.decorator_list):
                bad(st, f"def {st.name}: needs decorators from tool, fn, scope, adapter, <service>.op, <service>.adapter, with value forms")
            a = st.args
            for arg in a.kwonlyargs + [x for x in (a.vararg, a.kwarg) if x]:
                bad(arg, f"def {st.name}: {arg.arg!r} is keyword-only, *args or **kwargs; a tool takes plain parameters (R97)")
            for arg in a.posonlyargs + a.args + a.kwonlyargs + [x for x in (a.vararg, a.kwarg) if x]:
                if arg.annotation is not None and not type_form(arg.annotation):
                    bad(arg, f"def {st.name}: the annotation of {arg.arg!r} is not a type form")
            for d in a.defaults + [x for x in a.kw_defaults if x is not None]:
                if not literal_form(d):
                    bad(d, f"def {st.name}: a default is not a literal")
            if st.returns is not None and not type_form(st.returns):
                bad(st.returns, f"def {st.name}: the return annotation is not a type form")
        else:
            bad(st, f"a {type(st).__name__} statement")
    return out
