"""Stage b: IR. One JSON-able dict per tool: header, computed effect, calls, body, and the closure of definitions it needs."""
import ast

from .check import check_report
from .source import (Defs, PARAM_META, EFFECT_ORDER, body_of, callee, calls_in, docstring, effect_of, op_effect, params_of,
                     parse_type, record_fields, settings_fields, store_call, store_info, TOOLDEF_NAMES)


# ---- AST <-> plain dicts (the body encoding) ---------------------------------------------------
def node_to_dict(n):
    if isinstance(n, ast.AST):
        d = {"_": type(n).__name__}
        for f, v in ast.iter_fields(n):
            d[f] = node_to_dict(v)
        return d
    if isinstance(n, list):
        return [node_to_dict(x) for x in n]
    if isinstance(n, bytes):
        return {"_bytes": n.hex()}
    return n


def dict_to_node(d):
    if isinstance(d, dict) and "_" in d:
        cls = getattr(ast, d["_"])
        node = cls(**{k: dict_to_node(v) for k, v in d.items() if k != "_"})
        for a in ("lineno", "col_offset"):
            if a in cls._attributes:
                setattr(node, a, 1 if a == "lineno" else 0)
        return node
    if isinstance(d, dict) and "_bytes" in d:
        return bytes.fromhex(d["_bytes"])
    if isinstance(d, list):
        return [dict_to_node(x) for x in d]
    return d


def _fix(n):
    return ast.fix_missing_locations(n)


def dict_to_stmt(d):
    return _fix(dict_to_node(d))


# ---- headers ------------------------------------------------------------------------------------
def _lit(node):
    try:
        return ast.literal_eval(node)
    except ValueError:
        return None


def param_ir(name, ty, default, meta):
    p = {"name": name, "type": str(ty) if ty is not None else None, "required": default is None, "default": None}
    if default is not None:
        p["default"] = _lit(default)
        p["required"] = False
    if ty is not None and ty.kind == "opt" and default is None:
        p["required"] = True
    if ty is not None and ty.kind == "lit":
        p["choices"] = list(ty.arg)
    p.update({k: v for k, v in meta.items() if k in PARAM_META})      # default and required are not hints
    return p


def params_ir(defs, fn):
    """the parameters of a def; one whose type is a settings class has `settings` = the class name (R94)."""
    out = []
    for p in params_of(fn):
        pi = param_ir(*p)
        d = defs.get(p[1].arg) if p[1] is not None and p[1].kind == "name" else None
        if d is not None and d.kind == "settings":
            pi["settings"] = d.name
        out.append(pi)
    return out


def path_template(node):
    """f"/models/{model}/start" -> "/models/{model}/start"."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.JoinedStr):
        return "".join(v.value if isinstance(v, ast.Constant) else "{" + ast.unparse(v.value) + "}" for v in node.values)
    return ast.unparse(node)


def op_ir(d):
    ret = body_of(d.node)[0].value
    opts = {k.arg: node_to_dict(k.value) for k in ret.keywords}
    return {"kind": "op", "name": d.name, "effect": op_effect(d),
            "params": [param_ir(*p) for p in params_of(d.node)],
            "returns": str(parse_type(d.node.returns)[0]),
            "method": callee(ret).upper(), "base": _lit(ret.args[0]),
            "path": path_template(ret.args[1]), "path_node": node_to_dict(ret.args[1]), "options": opts}


def def_ir(defs, d):
    if d.kind == "record":
        return {"kind": "record", "name": d.name, "order": list(defs.defs).index(d.name),
                "fields": [{"name": n, "type": str(t), "default": node_to_dict(v) if v is not None else None,
                            **{k: m[k] for k in ("label", "unit") if k in m}}          # display hints
                           for n, t, v, m in record_fields(d)]}
    if d.kind == "settings":
        return {"kind": "settings", "name": d.name, "order": list(defs.defs).index(d.name),
                "fields": [{"name": f["field"], "type": str(f["ty"]), "default": node_to_dict(f["default"]), "setting": f["name"], "env": f["env"]}
                           for f in settings_fields(d)]}
    if d.kind == "store":
        i = store_info(d)
        return {"kind": "store", "name": d.name, "store": i["name"], "type": str(i["ty"]), "per": i["per"],
                "best_effort": i["best_effort"], "default": node_to_dict(i["default"]) if i["default"] is not None else None}
    if d.kind == "service":
        return {"kind": "service", "name": d.name, "node": node_to_dict(d.node.value)}
    if d.kind == "op":
        return op_ir(d)
    base = {"kind": d.kind, "name": d.name, "params": params_ir(defs, d.node),
            "returns": str(parse_type(d.node.returns)[0]), "effect": d.opts.get("effect"),
            "opts": {k: (ast.unparse(v) if isinstance(v, ast.AST) else sorted(v) if isinstance(v, (set, frozenset)) else v)
                     for k, v in d.opts.items()}}
    if d.kind in ("fn", "scope"):
        base["body"] = node_to_dict(body_of(d.node))
        base["defaults"] = {n: node_to_dict(df) for n, _t, df, _m in params_of(d.node) if df is not None}
    return base


# ---- closure ------------------------------------------------------------------------------------
def type_names(ty):
    """names inside a Ty (for record dependencies)."""
    out = set()
    while ty is not None:
        if ty.kind == "name":
            out.add(ty.arg)
            break
        if ty.kind == "lit" or ty.kind == "none":
            break
        ty = ty.arg
    return out


def closure(defs, root):
    """names of every definition reachable from `root` by calls, annotations and record fields, in discovery order."""
    seen, order, stack = set(), [], [root]
    while stack:
        n = stack.pop()
        if n in seen:
            continue
        d = defs.get(n)
        if d is None:
            continue
        seen.add(n)
        order.append(n)
        nxt = []
        if d.kind in ("tool", "fn", "scope", "op", "adapter"):
            fn = d.node
            for c in calls_in(fn):
                if callee(c):
                    nxt.append(callee(c))
            for _n, ty, _df, _m in params_of(fn):
                nxt += type_names(ty)
            nxt += type_names(parse_type(fn.returns)[0])
            for dec in fn.decorator_list:
                x = dec.func if isinstance(dec, ast.Call) else dec
                if isinstance(x, ast.Attribute) and isinstance(x.value, ast.Name):
                    nxt.append(x.value.id)           # the service of @dev.op
            for st in ast.walk(fn):
                if isinstance(st, ast.AnnAssign):
                    nxt += type_names(parse_type(st.annotation)[0])
                if isinstance(st, ast.Call) and store_call(defs, st):
                    nxt.append(store_call(defs, st)[0].name)          # the store a body reads or writes
        elif d.kind == "store":
            i = store_info(d)
            nxt += type_names(i["ty"])
            if i["per"]:
                nxt.append(i["per"])
        elif d.kind == "record":
            for _n, ty, _v, _m in record_fields(d):
                nxt += type_names(ty)
            for _n, _t, v, _m in record_fields(d):
                if v is not None:
                    nxt += [callee(c) for c in calls_in(v) if callee(c)]
        stack += reversed(nxt)
    return order


def calls_of(defs, root):
    """ops reachable from a tool, in source order (depth first)."""
    out, seen = [], set()

    def walk(name):
        d = defs.get(name)
        if d is None or name in seen:
            return
        seen.add(name)
        if d.kind == "op":
            o = op_ir(d)
            out.append({"op": name, "method": o["method"], "base": o["base"], "path": o["path"], "effect": o["effect"]})
            return
        if d.kind in ("tool", "fn", "scope"):
            for c in sorted(calls_in(d.node), key=lambda c: (c.lineno, c.col_offset)):
                if callee(c):
                    walk(callee(c))
    walk(root)
    return out


def state_of(defs, names):
    """the stores a tool reads or writes, with the ops it uses, in closure order."""
    out = {}
    for n in names:
        d = defs.get(n)
        if d is not None and d.kind in ("tool", "fn", "scope"):
            for sd, op in (store_call(defs, c) for c in calls_in(d.node) if store_call(defs, c)):
                out.setdefault(sd.name, set()).add(op)
    res = []
    for var, ops in out.items():
        i = store_info(defs.get(var))
        res.append({"name": i["name"], "var": var, "type": str(i["ty"]), "per": i["per"],
                    "best_effort": i["best_effort"], "default": _lit(i["default"]) if i["default"] is not None else None, "ops": sorted(ops)})
    return res


def build_tool_ir(defs: Defs, name):
    d = defs.get(name)
    assert d is not None and d.kind == "tool", f"{name} is not a tool"
    ps = params_ir(defs, d.node)
    ret = parse_type(d.node.returns)[0]
    comp = effect_of(defs, name)
    decl = d.opts.get("effect")
    eff = max([e for e in (comp, decl) if e] or ["read"], key=EFFECT_ORDER.get)
    names = closure(defs, name)
    native = bool(d.opts.get("native"))
    calls = [] if native else calls_of(defs, name)
    mine = [f"{x.rule}: {x.message}" for x in check_report(defs).diagnostics if x.where in names or x.where == "module"]
    return {
        "check": mine,          # what the check said about this tool; generate() refuses a tool unless it is []
        "name": name, "module": d.module, "doc": docstring(d.node), "params": ps,
        "returns": str(ret) if ret is not None else None,
        "effect": eff, "declared_effect": decl, "computed_effect": comp,
        "stream": ret is not None and ret.kind == "stream",
        "native": native, "exit": d.opts.get("exit") or {}, "targets": sorted(d.opts["targets"]) if "targets" in d.opts else None,
        "calls": calls,
        "state": [] if native else state_of(defs, names),
        "columns": d.opts.get("columns"),
        "body": [] if native else node_to_dict(body_of(d.node)),
        "defs": {n: def_ir(defs, defs.get(n)) for n in names if n != name},
    }


def tools_of_file(defs, stem):
    return [d.name for d in defs.of("tool") if d.module == stem]
