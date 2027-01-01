"""The direct run (spec 14, "python (direct)"): the tool file itself, imported as Python, is the reference.

    mod = direct.load("tools/load.py")          # check first; a file with a diagnostic is refused
    r = direct.run(mod.load, svc, adapters, stores=..., settings={"load.timeout": 60}, model="fast")

`run` has the contract of the generated module's `run`: it returns {"value", "json", "flags", "notes"} and raises ToolFail.
The names a tool file imports from `tooldef` are in `tooldef.lang`; the built-ins and the run time are those of rt.py.

One form of the language is not plain Python: an op path. `load` rewrites an f-string path in an op, so each value is quoted as the
generated module quotes it (R77, the one exception to "a construct means what Python means"). Nothing else is rewritten:
`attempt(f, args)` (R75) and a scope's bare `yield` (R76) are plain Python.
"""
from __future__ import annotations
import ast, builtins, copy, inspect, pathlib, types

from . import lang, rt
from .check import check_report
from .rt import Ctx, ToolFail, to_json
from .source import load_file


class CheckFailed(ValueError):
    """The file has a diagnostic. `.diagnostics` holds them; the file is not imported."""
    def __init__(self, path, diagnostics):
        self.diagnostics = diagnostics
        super().__init__(f"{path}: check failed:\n" + "\n".join(f"  {d}" for d in diagnostics))


def _deco_name(d):
    f = d.func if isinstance(d, ast.Call) else d
    return f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")


class _Rewrite(ast.NodeTransformer):
    """R77: quote the values of an op's f-string path. R80: an int result of + - * // % stays in the safe range."""
    def visit_BinOp(self, node):
        self.generic_visit(node)
        name = {ast.Add: "add", ast.Sub: "sub", ast.Mult: "mul", ast.FloorDiv: "floordiv", ast.Mod: "mod", ast.Div: "div"}.get(type(node.op))
        return ast.copy_location(ast.Call(func=ast.Name(f"_tooldef_{name}", ast.Load()), args=[node.left, node.right], keywords=[]),
                                 node) if name else node

    def visit_FunctionDef(self, node):
        self.generic_visit(node)
        if "op" in {_deco_name(d) for d in node.decorator_list}:
            for c in ast.walk(node):
                if isinstance(c, ast.Call) and getattr(c.func, "id", "") in ("get", "post", "put", "delete") \
                        and len(c.args) > 1 and isinstance(c.args[1], ast.JoinedStr):
                    c.args[1].values = [ast.FormattedValue(value=ast.Call(func=ast.Name("_tooldef_q", ast.Load()),
                                                                          args=[v.value], keywords=[]), conversion=-1)
                                        if isinstance(v, ast.FormattedValue) else v for v in c.args[1].values]
        return node


# What the second barrier takes out of the builtins of a tool file. The fix is the closed list of top-level forms (R90); this only
# makes a miss cost more. `__import__` is replaced by one that serves tooldef, typing and the checked siblings, nothing else.
REMOVED_BUILTINS = ("open", "eval", "exec", "compile", "input", "breakpoint", "exit", "quit", "help", "globals", "locals", "vars",
                    "getattr", "setattr", "delattr")


def _builtins(loaded):
    def imp(mod, globals=None, locals=None, fromlist=(), level=0):
        if level == 0 and mod in loaded:
            return loaded[mod]
        if level == 0 and mod in ("tooldef", "typing"):
            return builtins.__import__(mod, globals, locals, fromlist, 0)
        raise ImportError(f"import of {mod!r} is not allowed in a tool file")
    return {**{k: v for k, v in vars(builtins).items() if k not in REMOVED_BUILTINS}, "__import__": imp}


def _exec(name, trees, loaded, order):
    """Run one checked tree, its sibling trees first. The trees are the ones the checker saw; no file is read here."""
    if name in loaded:
        return loaded[name]
    tree = copy.deepcopy(trees[name])
    for st in tree.body:
        if isinstance(st, ast.ImportFrom) and st.module in trees and st.module not in ("tooldef", "typing"):
            _exec(st.module, trees, loaded, order)
    m = types.ModuleType(f"_tooldef_direct_{name}")
    m.__dict__.update(__builtins__={**_builtins(loaded), "sum": rt._sum}, _tooldef_q=rt.q, __tooldef__=loaded,
                      _tooldef_add=rt._add, _tooldef_sub=rt._sub, _tooldef_mul=rt._mul, _tooldef_floordiv=rt._floordiv,
                      _tooldef_mod=rt._mod, _tooldef_div=rt._div)
    tree = ast.fix_missing_locations(_Rewrite().visit(tree))
    exec(compile(tree, name, "exec", dont_inherit=True), m.__dict__)
    loaded[name] = m
    order.append(m)
    return m


def load(path):
    """Check the file, then run the tree that the check saw. Returns the module of the tool file; its tools are attributes."""
    path = pathlib.Path(path).resolve()
    defs = load_file(path)                                  # the one read of the file and of each sibling
    report = check_report(defs)
    if report.diagnostics:
        raise CheckFailed(path, report.diagnostics)
    loaded, order = {}, []
    main = _exec(path.stem, defs.trees, loaded, order)
    for m in order:                                        # a service and a store know their module variable, as the IR does
        for k, v in vars(m).items():
            if isinstance(v, lang.Service):
                v.var = k
    for m in order:
        for v in vars(m).values():
            if isinstance(v, lang._Store):
                v.per = v.per_service.var if v.per_service is not None else None
    main.__tooldef__ = types.SimpleNamespace(modules=order, services=[v for m in order for v in vars(m).values()
                                                                      if isinstance(v, lang.Service)])
    return main


def modules(mod):
    """The loaded modules of a tool file: the file and the sibling files it imports."""
    return mod.__tooldef__.modules


def _int_form(tp):
    """A parameter annotation (an object, or text) -> "int" or "list[int]" for the argument range check (R98 F4), else None."""
    from .source import int_arg_form
    text = tp if isinstance(tp, str) else getattr(tp, "__name__", None) if isinstance(tp, type) else str(tp).replace("NoneType", "None")
    return int_arg_form(text)


def run(tool, svc, adapters=None, settings=None, clock=None, sleep=None, stores=None, **params):
    meta = getattr(tool, "tooldef", None)
    if not meta or meta["kind"] != "tool":
        raise TypeError(f"{tool!r} is not a tool of a loaded file")
    f = inspect.unwrap(tool)
    info = f.__globals__["__tooldef__"]
    targets = meta["opts"].get("targets")
    if targets is not None and "python" not in targets:
        raise ValueError(f"tool {meta['name']!r} does not list the target 'python' (its targets: {sorted(targets)})")
    if meta["opts"].get("native"):
        raise ToolFail("native", "header-only tool: the body is hand-written per target")
    service = info.services[0] if info.services else None
    ctx = Ctx(svc, adapters, settings, service.errors if service else {}, service.timeout if service else 10, stores=stores,
              error_text=service.error_text if service else None,
              **{k: v for k, v in (("clock", clock), ("sleep", sleep)) if v})
    kw = {}
    for p in inspect.signature(f).parameters.values():
        cls = p.annotation if isinstance(p.annotation, type) and issubclass(p.annotation, lang.Settings) else None
        if p.name in params:
            v = params.pop(p.name)
            kw[p.name] = cls(**v) if cls is not None and isinstance(v, dict) else v          # a settings value: an instance or a plain object
        elif cls is not None:
            kw[p.name] = cls.from_settings(ctx)                                               # R94: the surface fills it
        elif p.default is p.empty:
            raise TypeError(f"missing argument {p.name!r}")
        else:
            kw[p.name] = p.default
    if params:
        raise TypeError(f"unknown arguments {sorted(params)}")
    token = lang._CTX.set(ctx)
    try:
        try:
            rt.check_args(kw, [(n, form) for n, form in ((n, _int_form(f.__annotations__.get(n))) for n in kw) if form])
            out = tool(**kw)
            if isinstance(out, types.GeneratorType):
                out = list(out)
        except IndexError as e:
            raise ToolFail("index", str(e))
        except (ZeroDivisionError, rt.RangeFail) as e:     # R79, R80: a value that an operation cannot take
            raise ToolFail("value", str(e))
        except ValueError as e:
            if not rt.empty_separator(e):       # R112: only split("") in the tool's own code
                raise
            raise ToolFail("value", str(e))
    finally:
        lang._CTX.reset(token)
    return {"value": out, "json": to_json(out), "flags": ctx.flags, "notes": ctx.notes}
