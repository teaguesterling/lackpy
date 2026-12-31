"""Stage c: IR -> a tool record for a web surface. Fields the source does not carry (system-routes prefixes, media type) are inferred."""

from .ir import dict_to_node
from .source import literal_value

DATA_TYPES = {"str": "str", "int": "int", "float": "float", "bool": "bool", "bytes": "bytes", "Path": "str",
              "Secret": "str"}
SYSTEM_PREFIXES = ("/sys/", "/statistics/")
OCTET = "application/octet-stream"


def data_type(t):
    """'int | None' -> 'int'; 'list[str]' -> 'list'; 'Path' -> 'str'; 'Literal[...]' -> 'str'."""
    if t is None:
        return None
    t = t.split(" | ")[0]
    if t.startswith("list"):
        return "list"
    if t.startswith("Literal"):
        return "str"
    return DATA_TYPES.get(t, t)


def param_record(p):
    base = (p["type"] or "").split(" | ")[0]
    out = {"name": p["name"], "type": data_type(p["type"]), "format": p.get("format") or ("path" if base == "Path" else None),
           "required": p["required"], "default": p["default"], "help": p.get("help")}
    for k in ("choices", "min", "max", "pattern"):
        if k in p:
            out[k] = p[k]
    return out


def record_of(returns):
    """'list[UsageRow]' -> 'UsageRow'; 'Box | None' -> 'Box'; a data type or a Stream gives None."""
    r = (returns or "").split(" | ")[0]
    for head in ("list[", "Stream[", "Result["):
        if r.startswith(head) and r.endswith("]"):
            r = r[len(head):-1]
    return r or None


def display(t):
    """label and unit of the returned record's fields, and the tool's column order. A surface may ignore them."""
    rec = t["defs"].get(record_of(t["returns"]))
    fields = {}
    if rec is not None and rec["kind"] == "record":
        for f in rec["fields"]:
            h = {k: f[k] for k in ("label", "unit") if k in f}
            if h:
                fields[f["name"]] = h
    return {"columns": t.get("columns"), "fields": fields}


def settings_of(t):
    """each settings class that the tool needs, with its fields: {class: [{field, name, type, default, env}]} (R94, spec 6.3.8)."""
    out = {}
    for p in t["params"]:
        d = t["defs"].get(p.get("settings"))
        if d is not None:
            out[d["name"]] = [{"field": f["name"], "name": f["setting"], "type": f["type"], "default": literal_value(dict_to_node(f["default"])),
                               "env": f["env"]} for f in d["fields"]]
    return out


def describe(t):
    returns = t["returns"] or ""
    has_in = any((p["type"] or "").split(" | ")[0] in ("bytes", "Path") for p in t["params"])
    system = any(c["path"].startswith(SYSTEM_PREFIXES) for c in t["calls"])
    return {
        "name": t["name"],
        "title": (t["doc"].splitlines() or [""])[0],
        "params": [param_record(p) for p in t["params"] if "settings" not in p],      # a settings parameter is not for the person
        "requires": [p["settings"] for p in t["params"] if "settings" in p],
        "settings": settings_of(t),
        "run": {"module": f"tools/{t['name']}.js", "function": "run"},
        "calls": [{"method": c["method"], "base": c["base"], "path": c["path"]} for c in t["calls"]],
        "effect": t["effect"],
        "stream": "sse" if t["stream"] else "none",
        "binary": {"in": OCTET if has_in else None, "out": OCTET if returns == "bytes" else None},
        "returns": returns if returns and returns not in DATA_TYPES else None,
        "needs": None if not t["calls"] else ("system-routes" if system else "model-routes"),
        "backends": ["device"],
        "cli": t["name"].replace("_", " "),
        "state": [{k: v for k, v in s.items() if k != "var"} for s in t["state"]],
        "display": display(t),
        "reaches": sorted({c["op"] for c in t["calls"] if c["effect"] == "control"}),
        "exit": t["exit"],
        "targets": t["targets"],
    }
