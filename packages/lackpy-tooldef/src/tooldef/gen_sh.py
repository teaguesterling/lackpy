"""Stage d: tool IR -> one shell file for each tool (bash 3.2 or later, and zsh 5.9 in ksh mode). Reads the IR only (spec 14.3).

A value is held in shell variables named from the generator, never from data (14.3.6): a record is one variable for each field
(`fit__npu_required`), a list of records is one array for each field with the same index, a dict is a list of key and value rows.
Every value from a service, a store or a caller is decoded by one exact jq call for the type (14.3.7) and checked against the type
before it reaches arithmetic, an index, a printf format or a name (14.3.8). The file uses no eval, no namerefs, no associative arrays.

A settings class (R94) is a record that the entry fills before the tool runs: for each field, the environment variable that the `env=`
hint names, then the JSON object in TOOLDEF_SETTINGS, then the default (14.3.14). `emit_stmt` is `yield value` (R91).
"""
import ast, json, pathlib, re

from .ir import dict_to_node

RT_SH = pathlib.Path(__file__).with_name("rt.sh").read_text()
IDENT = re.compile(r"[A-Za-z][A-Za-z0-9]*(_[A-Za-z0-9]+)*")        # no double underscore: the generator joins names with it
INT_MAX = 2 ** 53 - 1


class Refuse(ValueError):
    """The generator writes nothing for this tool; the message is the reason in the coverage table."""


def sq(s):
    return "'" + str(s).replace("'", "'\\''") + "'"


def qj(s):
    """a JSON string for use inside a shell double-quoted word"""
    return json.dumps(s).replace("\\", "\\\\").replace('"', '\\"').replace("$", "\\$").replace("`", "\\`")


def jlit(s):
    return json.dumps(s)                                  # a jq or JSON string literal; ASCII only


# ---- types: ('str',) ('int',) ('bool',) ('json',) ('rec', N) ('opt', T) ('list', T) ('dict', T) ('stream', T) ('res', T)
#      ('entry', T) ('none',) ('lit',) is str ---------------------------------------------------------------
def parse_ty(s, recs):
    return _pt(ast.parse(s, mode="eval").body, recs)


def _pt(n, recs):
    if isinstance(n, ast.Constant) and n.value is None:
        return ("none",)
    if isinstance(n, ast.Name):
        k = n.id
        if k == "none":
            return ("none",)
        if k in ("str", "Path"):
            return ("str",)
        if k in ("int", "bool"):
            return (k,)
        if k == "Json":
            return ("json",)
        if k == "float":
            raise Refuse("a float (spec 14.3.10)")
        if k == "bytes":
            raise Refuse("bytes (a shell string cannot hold NUL; the spec has no shell form)")
        if k in recs:
            return ("rec", k)
        raise Refuse(f"type {k}")
    if isinstance(n, ast.BinOp) and isinstance(n.op, ast.BitOr):
        l, r = _pt(n.left, recs), _pt(n.right, recs)
        if r == ("none",):
            return ("opt", l)
        if l == ("none",):
            return ("opt", r)
        raise Refuse("a union other than T | None")
    if isinstance(n, ast.Subscript):
        h = n.value.id
        if h == "Literal":
            return ("str",)
        if h == "dict":
            return ("dict", _pt(n.slice.elts[1], recs))
        if h in ("list", "Stream", "Result"):
            return (h.lower(), _pt(n.slice, recs))
    raise Refuse(f"type {ast.unparse(n)}")


def unopt(t):
    return t[1] if t[0] == "opt" else t


def prim_of(t):
    return t[0] if t[0] in ("str", "int", "bool", "json") else None


class Ref:
    """A value in the shell: its type, the base name of its variables, and `idx` when it is one element of a list (the name of the
    shell variable that holds the index). `lit` is a shell word for a constant."""
    def __init__(self, ty, base=None, idx=None, lit=None):
        self.ty, self.base, self.idx, self.lit = ty, base, idx, lit


NONE = Ref(("none",), lit="")
EMPTY = Ref(("list", ("none",)), lit="")
FLAG = "____n"


def pyval_json(v):
    return json.dumps(v)


class Gen:
    def __init__(self, t):
        self.t = t
        self.defs = t["defs"]
        self.recs = {n: d for n, d in self.defs.items() if d["kind"] in ("record", "settings")}     # a settings class has fields like a record
        self.fields = {}
        for n, d in self.recs.items():
            self.fields[n] = None                     # filled after names exist
        for n, d in sorted(self.recs.items(), key=lambda kv: kv[1]["order"]):
            self.fields[n] = [(f["name"], parse_ty(f["type"], self.recs), self.default_of(f["default"])) for f in d["fields"]]
        self.fields["Tick"] = [("elapsed", ("int",), None)]
        self.recs["Tick"] = {"kind": "record", "name": "Tick", "order": -1, "fields": []}
        self.n = 0
        self.o = []
        self.ind = "  "
        self.aux = []                                 # shell functions made while a body is written
        self.efail = "return 1"                       # what the encoder writes after a helper that failed: the function returns; tooldef_main sets its own text
        self.decs = []                                # decode functions
        self.dec_ids = {}
        self.fn = None                                # the shell function being written
        self.with_depth = 0
        self.env = {}
        self.stores_used = {}
        self.rec_defs_done = set()
        self.caller = False                           # True while the decoder of the caller's arguments is written (R98: out of range is kind value)
        self.exitmap = t["exit"] or {}
        self.svc = next((d for d in self.defs.values() if d["kind"] == "service"), None)

    # ---- small helpers ------------------------------------------------------------------------------
    def new(self, p="_t"):
        self.n += 1
        return f"{p}{self.n}"

    def w(self, s):
        self.o.append(self.ind + s)

    def lit_py(self, n):
        """a literal node -> a Python value (for defaults)"""
        if isinstance(n, ast.Constant) and not isinstance(n.value, float) and not isinstance(n.value, bytes):
            return n.value
        if isinstance(n, ast.List):
            return [self.lit_py(x) for x in n.elts]
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in self.recs and not n.args:
            kw = {k.arg: self.lit_py(k.value) for k in n.keywords}
            out = {}
            for fn, ft, fd in self.fields[n.func.id]:
                if fn in kw:
                    out[fn] = kw[fn]
                elif fd is not None:
                    out[fn] = fd[0]
                else:
                    raise Refuse(f"default of {n.func.id} lacks {fn}")
            return out
        raise Refuse(f"a default that is not a plain value: {ast.unparse(n)}")

    def default_of(self, node_dict):
        if node_dict is None:
            return None
        n = dict_to_node(node_dict)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in self.recs:
            return ("call", n)                         # resolved later, when every record has its fields
        return (self.lit_py(n),)

    def rec_default(self, d):
        if d[0] == "call":
            return self.lit_py(d[1])
        return d[0]

    def fields_of(self, ty):
        k = ty[0]
        if k == "rec":
            return self.fields[ty[1]]
        if k == "entry":
            return [("key", ("str",), None), ("value", ty[1], None)]
        if k == "res":
            return [("ok", ("bool",), None), ("failed", ("bool",), None), ("kind", ("str",), None), ("message", ("str",), None),
                    ("status", ("opt", ("int",)), None), ("value", ty[1], None)]
        raise Refuse(f"{ty} has no fields")

    # ---- leaves: (suffix, kind 's' or 'a', prim, jq expression) --------------------------------------------
    def L(self, ty, P, suf="", inlist=False):
        k = ty[0]
        if k in ("str", "int", "bool", "json"):
            cell = {"str": '(if . == null then "" else . end)', "int": '(if . == null then "0" else (floor | tostring) end)',
                    "bool": '(if . == null then "0" elif . then "1" else "0" end)', "json": "tojson"}[k]
            return [(suf, "s", k, f"({P} | {cell})")]
        if k == "opt":
            return self.L(ty[1], P, suf, inlist) + [(suf + FLAG, "s", "flag", f'(if {P} == null then "1" else "0" end)')]
        if k in ("rec", "entry", "res"):
            out = []
            for fn, ft, _d in self.fields_of(ty):
                out += self.L(ft, f'{P}[{jlit(fn)}]', f"{suf}__{fn}", inlist)
            return out
        if k in ("list", "dict"):
            if inlist:
                return []                      # a list inside a list element is checked by the decoder and not kept (no shell form)
            elem = ty[1] if k == "list" else ("entry", ty[1])
            P2 = f"(({P}) // [])" if k == "list" else f"((({P}) // {{}}) | to_entries)"
            out = []
            for s, kd, pr, e in self.L(elem, ".", "", True):
                out.append((suf + s, "a", pr, f"(({P2} | length), ({P2}[] | {e}))"))
            return out
        if k == "none":
            return []
        raise Refuse(f"type {ty} has no shell form")

    def leaves(self, ty, base, inlist=False):
        return [(base + s, kd, pr) for s, kd, pr, _e in self.L(ty, ".", "", inlist)]

    # ---- reading and writing a Ref -------------------------------------------------------------------
    def sv(self, r):
        if r.lit is not None:
            return r.lit
        if r.ty[0] == "opt":
            r = Ref(r.ty[1], r.base, r.idx)
        return f'"${{{r.base}}}"' if r.idx is None else f'"${{{r.base}[${r.idx}]}}"'

    def put(self, name, idx, word):
        self.w(f"{name}={word}" if idx is None else f"{name}[${idx}]={word}")

    def flagref(self, r):
        return Ref(("bool",), r.base + FLAG, r.idx)

    def field(self, r, f):
        ty = unopt(r.ty)
        for fn, ft, _d in self.fields_of(ty):
            if fn == f:
                if r.idx is not None and unopt(ft)[0] in ("list", "dict"):
                    raise Refuse("a list or dict inside a list element has no shell form (14.3.12)")      # decoded and checked, not kept
                return Ref(ft, r.base + "__" + f, r.idx)
        raise Refuse(f"{ty} has no field {f}")

    def default_word(self, prim):
        return {"str": "''", "int": "0", "bool": "0", "json": "null", "flag": "0"}[prim]

    def tmp(self, ty):
        return Ref(ty, self.new())

    def clear(self, r):
        for name, kd, pr in self.leaves(unopt(r.ty), r.base):
            if kd == "a":
                self.w(f"{name}=()")

    def setnone(self, dst):
        for name, kd, pr in self.leaves(dst.ty[1], dst.base):
            if kd == "a":
                self.w(f"{name}=()")
            else:
                self.put(name, dst.idx, self.default_word(pr))
        self.put(dst.base + FLAG, dst.idx, "1")

    def setval(self, dst, val):
        """store a Python value (a default) in the slots of dst"""
        ty = dst.ty
        if ty[0] == "opt":
            if val is None:
                return self.setnone(dst)
            self.setval(Ref(ty[1], dst.base, dst.idx), val)
            return self.put(dst.base + FLAG, dst.idx, "0")
        if ty[0] in ("str", "int", "bool", "json"):
            w = {"str": lambda v: sq(v), "int": lambda v: str(int(v)), "bool": lambda v: "1" if v else "0", "json": lambda v: sq(json.dumps(v))}[ty[0]](val)
            return self.put(dst.base, dst.idx, w)
        if ty[0] == "list":
            if val:
                raise Refuse("a default list that is not empty")
            return self.clear(dst)
        if ty[0] == "rec":
            for fn, ft, fd in self.fields[ty[1]]:
                self.setval(Ref(ft, dst.base + "__" + fn, dst.idx), val[fn])
            return
        raise Refuse(f"a default of type {ty}")

    def assign(self, dst, src):
        dt, st = dst.ty, src.ty
        if st == ("none",):
            if dt[0] != "opt":
                raise Refuse("None where the type is not optional")
            return self.setnone(dst)
        if st == ("list", ("none",)):
            if dt[0] == "opt":
                self.put(dst.base + FLAG, dst.idx, "0")
            return self.clear(dst)
        if dt[0] == "opt":
            inner = Ref(dt[1], dst.base, dst.idx)
            if st[0] == "opt":
                self.assign(inner, Ref(st[1], src.base, src.idx))
                self.put(dst.base + FLAG, dst.idx, self.sv(self.flagref(src)))
            else:
                self.assign(inner, src)
                self.put(dst.base + FLAG, dst.idx, "0")
            return
        if st[0] == "opt":
            src = Ref(st[1], src.base, src.idx)
            st = src.ty
        if src.lit is not None:
            return self.put(dst.base, dst.idx, src.lit)
        if dt[0] == "dict" and st[0] == "dict" or dt[0] == "list" and st[0] == "list":
            if dt[1] != st[1] and dt[1][0] != "opt" and st[1][0] != "opt":
                raise Refuse(f"list of {dt[1]} and list of {st[1]}")
        el = dst.idx is not None or src.idx is not None
        for (dn, dk, dp), (sn, sk, sp) in zip(self.leaves(dt, dst.base, el), self.leaves(st, src.base, el)):
            if dk == "a":
                if src.idx is not None or dst.idx is not None:
                    raise Refuse("a list inside a list element")
                self.w(f'{dn}=("${{{sn}[@]}}")')
            else:
                s = f'"${{{sn}}}"' if src.idx is None else f'"${{{sn}[${src.idx}]}}"'
                self.put(dn, dst.idx, s)

    # ---- encoding to JSON text; returns the name of a shell variable holding it --------------------------
    def enc(self, r, body):
        ty, v = r.ty, self.new("_j")
        k = ty[0]
        if k == "opt":
            inner = Ref(ty[1], r.base, r.idx)
            self.w(f'if [ {self.sv(self.flagref(r))} = 1 ]; then {v}=null; else')
            old = self.ind; self.ind += "  "
            e = self.enc(inner, body)
            self.w(f"{v}=${e}")
            self.ind = old
            self.w("fi")
            return v
        if k in ("str",):
            self.w(f"td_jstr {self.sv(r)} || {self.efail}; {v}=$TD_J")
        elif k == "int":
            self.w(f"{v}={self.sv(r)}")
        elif k == "bool":
            self.w(f'if [ {self.sv(r)} = 1 ]; then {v}=true; else {v}=false; fi')
        elif k == "json":
            self.w(f"{v}={self.sv(r)}")
        elif k in ("rec", "entry"):
            self.w(f"{v}=")
            sep = self.new("_s")
            self.w(f"{sep}=")
            for fn, ft, _d in self.fields_of(ty):
                fr = Ref(ft, r.base + "__" + fn, r.idx)
                skip = body and ft[0] == "opt"
                if skip:
                    self.w(f'if [ {self.sv(self.flagref(fr))} != 1 ]; then')
                    old = self.ind; self.ind += "  "
                e = self.enc(fr, body)
                self.w(f'{v}="${v}${sep}{qj(fn)}:${e}"; {sep}=,')
                if skip:
                    self.ind = old
                    self.w("fi")
            self.w(f'{v}="{{${v}}}"')
        elif k in ("list", "dict"):
            elem = ty[1] if k == "list" else ("entry", ty[1])
            lv = self.leaves(elem, r.base)
            if not lv:
                raise Refuse("a list with no value")
            i, n = self.new("_i"), self.new("_n")
            self.w(f"{v}=[; {n}=${{#{lv[0][0]}[@]}}; {i}=0".replace("=[;", "=;") )
            sep = self.new("_s")
            self.w(f"{sep}=; {i}=0")
            self.w(f"while [ ${i} -lt ${n} ]; do")
            old = self.ind; self.ind += "  "
            er = Ref(elem, r.base, i)
            if k == "dict":
                self.w(f"td_jstr {self.sv(self.field(er, 'key'))} || {self.efail}; _jk=$TD_J")
                e = self.enc(self.field(er, "value"), body)
                self.w(f'{v}="${v}${sep}${{_jk}}:${e}"')
            else:
                e = self.enc(er, body)
                self.w(f'{v}="${v}${sep}${e}"')
            self.w(f"{sep}=,; {i}=$(({i}+1))")
            self.ind = old
            self.w("done")
            self.w(f'{v}="{"[" if k == "list" else "{"}${v}{"]" if k == "list" else "}"}"')
        else:
            raise Refuse(f"cannot encode {ty}")
        return v

    # ---- decoding ----------------------------------------------------------------------------------------
    def jq_dec(self, ty):
        """a jq expression that checks `.` against ty (kind protocol on a mismatch) and returns it normalized"""
        k = ty[0]
        pyt = '(type | if . == "string" then "str" elif . == "number" then "int" elif . == "boolean" then "bool" elif . == "null" then "NoneType" elif . == "array" then "list" else "dict" end)'
        bad = lambda what: f'error($w + ": expected {what}, got " + {pyt})'
        if k == "str":
            return f'(if type == "string" then . else {bad("str")} end)'
        if k == "bool":
            return f'(if type == "boolean" then . else {bad("bool")} end)'
        if k == "int":
            mark = '"@value@" + ' if self.caller else ""                      # the shell turns this marker into kind value; a caller message starts with "params", so it cannot clash
            return (f'(if type == "number" and . == floor and . >= -{INT_MAX} and . <= {INT_MAX} then floor '
                    f'elif type == "number" then error({mark}$w + ": " + tostring + " is not a whole number within 2**53 - 1") else {bad("int")} end)')
        if k == "json":
            return "."
        if k == "opt":
            return f"(if . == null then null else {self.jq_dec(ty[1])} end)"
        if k == "list":
            return f'(if type == "array" then [.[] | ($w + "[]") as $w | {self.jq_dec(ty[1])}] else {bad("a list")} end)'
        if k == "dict":
            return f'(if type == "object" then with_entries(.key as $k | .value |= (($w + "." + $k) as $w | {self.jq_dec(ty[1])})) else {bad("an object")} end)'
        if k == "rec":
            name = ty[1]
            parts = []
            for fn, ft, fd in self.fields[name]:
                dec = f'(($w + ".{fn}") as $w | $o[{jlit(fn)}] | {self.jq_dec(ft)})'
                if fd is not None:
                    dflt = json.dumps(self.rec_default(fd))
                    parts.append(f'{jlit(fn)}: (if $o | has({jlit(fn)}) then {dec} else {dflt} end)')
                else:
                    parts.append(f'{jlit(fn)}: (if $o | has({jlit(fn)}) then {dec} else error($w + ": {name}.{fn} is missing") end)')
            return f'(if type == "object" then . as $o | {{{", ".join(parts)}}} else {bad("an object for " + name)} end)'
        raise Refuse(f"cannot decode {ty}")

    def decoder(self, ty, base, unwrap=None, unwrap_optional=False):
        """a shell function that decodes the JSON text in TD_BODY into the variables of `base`; returns its name"""
        key = (ty, base, unwrap, unwrap_optional)
        if key in self.dec_ids:
            return self.dec_ids[key]
        name = f"td_dec_{len(self.dec_ids) + 1}"
        self.dec_ids[key] = name
        lv = self.L(ty, "$v", "")
        un = "."
        if unwrap is not None:
            keys = [unwrap] if isinstance(unwrap, str) else list(unwrap)
            miss = "." if unwrap_optional else 'error($w + ": none of " + (' + json.dumps(keys) + ' | tojson) + " in the reply")'
            un = (f'(. as $b | ({json.dumps(keys)} | map(select(. as $k | ($b | type) == "object" and ($b | has($k)))) | .[0]) as $hit '
                  f'| if $hit != null then $b[$hit] else {miss} end)')
        prog = (f'try ((if length != 1 then error("the reply is not one JSON value") else .[0] end) | '
                f'(if [.. | (strings, (objects | keys[]))] | any(contains("\\u001f")) then error("a string holds the field separator U+001F") else . end) | '
                f'{un} | {self.jq_dec(ty)} as $v | ["ok", {", ".join(e for _s, _k, _p, e in lv) or "empty"}]) '
                f'catch ["err", ((if type == "string" then . else tojson end) | clean)] | .[] | (., "\\u001f")')
        # name() runs the jq step, opens the reader, runs name_r and closes the reader, so no return of name_r leaves a descriptor open
        L = [f'{name}() {{   # decode TD_BODY as {ty[0]}; TD_WHERE names the path',
             f'  TD_O=$(printf \'%s\' "$TD_BODY" | jq -sj --arg w "$TD_WHERE" "$TD_CLEAN"{sq(prog)} 2>/dev/null) || {{ tooldef_fail protocol "$TD_WHERE: the reply is not JSON"; return 1; }}',
             '  td_open || return 1',
             f'  {name}_r; td_rc=$?; td_close; return $td_rc',
             '}',
             f'{name}_r() {{',
             '  td_get; if [ "$TD_ITEM" != ok ]; then td_get;' + (' case $TD_ITEM in "$TD_VAL"*) td_hard value "${TD_ITEM#"$TD_VAL"}"; return 1 ;; esac;' if self.caller else '')
             + ' tooldef_fail protocol "$TD_ITEM"; return 1; fi']
        END = '{ td_hard value "a decoded reply ended early"; return 1; }'          # every item ends in U+001F, so a read that finds none is a fault (14.3.22)
        for s, kd, pr, _e in lv:
            nm = base + s
            chk = {"int": 'td_isint "$TD_ITEM" || { tooldef_fail protocol "$TD_WHERE: bad int"; return 1; }',
                   "bool": 'td_isbool "$TD_ITEM" || { tooldef_fail protocol "$TD_WHERE: bad bool"; return 1; }',
                   "flag": 'td_isbool "$TD_ITEM" || { tooldef_fail protocol "$TD_WHERE: bad flag"; return 1; }'}.get(pr, ":")
            if kd == "s":
                L.append(f'  td_get || {END}; {chk}; {nm}=$TD_ITEM')
            else:
                L.append(f'  td_get || {END}; td_isint "$TD_ITEM" || {{ tooldef_fail protocol "$TD_WHERE: bad count"; return 1; }}; td_c=$TD_ITEM; {nm}=(); td_k=0')
                L.append(f'  while [ $td_k -lt $td_c ]; do td_get || {END}; {chk}; {nm}[$td_k]=$TD_ITEM; td_k=$((td_k+1)); done')
        L.append("  return 0\n}")
        self.decs.append("\n".join(L))
        return name

    # ---- expressions ---------------------------------------------------------------------------------
    def lit(self, ty, word):
        return Ref(ty, lit=word)

    def ex(self, n):
        m = getattr(self, "x_" + type(n).__name__, None)
        if m is None:
            raise Refuse(f"the construct {type(n).__name__}")
        r = m(n)
        if r.ty[0] in ("list", "dict", "opt") and unopt(r.ty)[0] in ("list", "dict") and unopt(unopt(r.ty)[1])[0] in ("list", "dict"):
            raise Refuse("a list of lists or a dict of dicts has no shell form (14.3.12)")
        return r

    def exn(self, n):
        r = self.ex(n)
        return Ref(r.ty[1], r.base, r.idx) if r.ty[0] == "opt" else r

    def cond(self, n):
        r = self.ex(n)
        if unopt(r.ty) != ("bool",):
            raise Refuse("a condition that is not a bool (R73)")
        return f'[ {self.sv(r)} = 1 ]'

    def x_Constant(self, n):
        v = n.value
        if v is None:
            return NONE
        if isinstance(v, bool):
            return self.lit(("bool",), "1" if v else "0")
        if isinstance(v, int):
            return self.lit(("int",), str(v))
        if isinstance(v, str):
            return self.lit(("str",), sq(v))
        raise Refuse(f"a constant {v!r}")

    def x_Name(self, n):
        if n.id in self.env:
            return self.env[n.id]
        raise Refuse(f"the name {n.id}")

    def x_Attribute(self, n):
        return self.field(self.ex(n.value), n.attr)

    def x_Subscript(self, n):
        xs = self.exn(n.value)
        if xs.ty[0] != "list" or isinstance(n.slice, ast.Slice):
            raise Refuse("a subscript other than a list index")
        ir = self.ex(n.slice)
        lv = self.leaves(xs.ty[1], xs.base)
        i = self.new("_i")
        self.w(f"td_index ${{#{lv[0][0]}[@]}} {self.sv(ir)} || return 1; {i}=$TD_I")
        return Ref(xs.ty[1], xs.base, i)

    def x_List(self, n):
        if not n.elts:
            return EMPTY
        refs = [self.ex(e) for e in n.elts]
        ty = refs[0].ty
        for r in refs[1:]:
            ty = self.unify(ty, r.ty)
        t = self.tmp(("list", ty))
        self.clear(t)
        i = self.new("_i")
        for k, r in enumerate(refs):
            self.assign(Ref(ty, t.base, str(k)), r) if False else None
        c = self.new("_n")
        self.w(f"{c}=0")
        for r in refs:
            self.assign(Ref(ty, t.base, c), r)
            self.w(f"{c}=$(({c}+1))")
        return t

    def unify(self, a, b):
        if a == b:
            return a
        if a == ("none",):
            return ("opt", b) if b[0] != "opt" else b
        if b == ("none",):
            return ("opt", a) if a[0] != "opt" else a
        if unopt(a) == unopt(b):
            return ("opt", unopt(a))
        raise Refuse(f"types {a} and {b} do not agree")

    def x_IfExp(self, n):
        c = self.cond(n.test)
        l1, a = self.capture(lambda: self.ex(n.body))
        l2, b = self.capture(lambda: self.ex(n.orelse))
        t = self.tmp(self.unify(a.ty, b.ty))
        self.w(f"if {c}; then")
        self.o += l1
        self.sub(lambda: self.assign(t, a))
        self.w("else")
        self.o += l2
        self.sub(lambda: self.assign(t, b))
        self.w("fi")
        return t

    def capture(self, f):
        saved, self.o = self.o, []
        old = self.ind
        self.ind += "  "
        try:
            r = f()
            return self.o, r
        finally:
            self.o, self.ind = saved, old

    def sub(self, f):
        old = self.ind
        self.ind += "  "
        try:
            return f()
        finally:
            self.ind = old

    def x_BoolOp(self, n):
        t = self.tmp(("bool",))
        andd = isinstance(n.op, ast.And)
        first = self.cond(n.values[0])
        self.w(f'if {first}; then {t.base}=1; else {t.base}=0; fi')
        for v in n.values[1:]:
            self.w(f'if [ "${{{t.base}}}" = {1 if andd else 0} ]; then')
            def body():
                c = self.cond(v)
                self.w(f"if {c}; then {t.base}=1; else {t.base}=0; fi")
            self.sub(body)
            self.w("fi")
        return t

    def x_UnaryOp(self, n):
        r = self.ex(n.operand)
        if isinstance(n.op, ast.Not):
            t = self.tmp(("bool",))
            self.w(f'if [ {self.sv(r)} = 1 ]; then {t.base}=0; else {t.base}=1; fi')
            return t
        if isinstance(n.op, ast.USub) and unopt(r.ty) == ("int",):
            t = self.tmp(("int",))
            self.w(f"{t.base}=$((-{self.sv(r)}))")
            return t
        raise Refuse("a unary operator")

    def x_Compare(self, n):
        if len(n.ops) != 1:
            raise Refuse("a chained comparison")
        a, op = self.ex(n.left), n.ops[0]
        b = self.ex(n.comparators[0])
        t = self.tmp(("bool",))
        if isinstance(op, (ast.Is, ast.IsNot)):
            if b.ty != ("none",) or a.ty[0] != "opt":
                raise Refuse("is: only `x is None` on an optional")
            want = 1 if isinstance(op, ast.Is) else 0
            self.w(f'if [ {self.sv(self.flagref(a))} = {want} ]; then {t.base}=1; else {t.base}=0; fi')
            return t
        if isinstance(op, (ast.In, ast.NotIn)):
            test = self.membership(a, b, isinstance(op, ast.NotIn))
            self.w(f"if {test}; then {t.base}=1; else {t.base}=0; fi")
            return t
        ta, tb = unopt(a.ty), unopt(b.ty)
        if ta != tb or ta[0] not in ("str", "int", "bool"):
            raise Refuse(f"a comparison of {ta} and {tb}")
        A, B = self.sv(a), self.sv(b)
        if ta[0] == "str":
            test = {ast.Eq: f"[ {A} = {B} ]", ast.NotEq: f"[ {A} != {B} ]", ast.Lt: f"[[ {A} < {B} ]]", ast.Gt: f"[[ {A} > {B} ]]",
                    ast.LtE: f"! [[ {A} > {B} ]]", ast.GtE: f"! [[ {A} < {B} ]]"}[type(op)]
        else:
            cmp = {ast.Eq: "-eq", ast.NotEq: "-ne", ast.Lt: "-lt", ast.Gt: "-gt", ast.LtE: "-le", ast.GtE: "-ge"}[type(op)]
            test = f"[ {A} {cmp} {B} ]"
        self.w(f"if {test}; then {t.base}=1; else {t.base}=0; fi")
        return t

    def membership(self, a, b, negate):
        if unopt(b.ty) == ("str",):
            test = f"[[ {self.sv(b)} == *{self.sv(a)}* ]]"
            return ("! " if negate else "") + test
        if b.ty[0] != "list" or prim_of(b.ty[1]) is None:
            raise Refuse("in: a list of plain values or a string")
        i, f, n = self.new("_i"), self.new("_f"), self.new("_n")
        self.w(f"{f}=0; {i}=0; {n}=${{#{b.base}[@]}}")
        self.w(f'while [ ${i} -lt ${n} ]; do if [ "${{{b.base}[${i}]}}" = {self.sv(a)} ]; then {f}=1; break; fi; {i}=$(({i}+1)); done')
        return f"[ ${f} {'!=' if negate else '='} 1 ]"

    def x_BinOp(self, n):
        a, b = self.ex(n.left), self.ex(n.right)
        ta, tb = unopt(a.ty), unopt(b.ty)
        op = type(n.op)
        if op is ast.Add and (ta[0] == "list" or a.ty == ("list", ("none",))):
            ty = ta if tb[0] != "list" or tb[1] == ("none",) else tb if ta[1] == ("none",) else ("list", self.unify(ta[1], tb[1]))
            t = self.tmp(ty)
            self.clear(t)
            c = self.new("_n")
            self.w(f"{c}=0")
            for src in (a, b):
                if src.ty == ("list", ("none",)):
                    continue
                lv = self.leaves(src.ty[1], src.base)
                i = self.new("_i")
                self.w(f"{i}=0")
                self.w(f"while [ ${i} -lt ${{#{lv[0][0]}[@]}} ]; do")
                self.sub(lambda: (self.assign(Ref(ty[1], t.base, c), Ref(src.ty[1], src.base, i)), self.w(f"{c}=$(({c}+1)); {i}=$(({i}+1))")))
                self.w("done")
            return t
        if op is ast.Add and ta == ("str",) and tb == ("str",):
            t = self.tmp(("str",))
            self.w(f'{t.base}={self.sv(a)}{self.sv(b)}')
            return t
        if ta != ("int",) or tb != ("int",):
            raise Refuse(f"arithmetic on {ta} and {tb}")
        fn = {ast.Add: "td_add", ast.Sub: "td_sub", ast.Mult: "td_mul", ast.FloorDiv: "td_floordiv", ast.Mod: "td_mod"}.get(op)
        if fn is None:
            raise Refuse("the operator " + op.__name__ + (" (a float result)" if op is ast.Div else ""))
        t = self.tmp(("int",))
        self.w(f"{fn} {self.sv(a)} {self.sv(b)} || return 1; {t.base}=$TD_R")
        return t

    def x_JoinedStr(self, n, quote=False):
        t = self.tmp(("str",))
        self.w(f"{t.base}=")
        for v in n.values:
            if isinstance(v, ast.Constant):
                self.w(f"{t.base}=\"${{{t.base}}}\"{sq(v.value)}")
                continue
            r = self.ex(v.value)
            ty = unopt(r.ty)
            if ty[0] == "bool":
                w = self.new("_t")
                self.w(f'if [ {self.sv(r)} = 1 ]; then {w}=True; else {w}=False; fi')
                word = f'"${w}"'
            elif ty[0] in ("str", "int"):
                word = self.sv(r)
            else:
                raise Refuse(f"an f-string value of type {ty}")
            if quote:
                self.w(f"td_q {word} || return 1")
                self.w(f'{t.base}="${{{t.base}}}${{TD_Q}}"')
            else:
                self.w(f'{t.base}="${{{t.base}}}"{word}')
        return t

    def x_ListComp(self, n):
        # each generator is a loop; the loops nest in order; `if` clauses guard the element
        out_lines, res = [], {}
        c = self.new("_n")
        def gens(k):
            if k == len(n.generators):
                r = self.ex(n.elt)
                if "t" not in res:
                    res["t"] = Ref(("list", r.ty), self.new())
                self.assign(Ref(res["t"].ty[1], res["t"].base, c), r)
                self.w(f"{c}=$(({c}+1))")
                return
            g = n.generators[k]
            if not isinstance(g.target, ast.Name):
                raise Refuse("a tuple target in a comprehension")
            def inner():
                for cond in g.ifs:
                    cc = self.cond(cond)
                    self.w(f"if {cc}; then")
                    self.sub(lambda: gens_after(k, 0))
                    self.w("fi")
                    return
                gens(k + 1)
            def gens_after(k, j):
                rest = g.ifs[1:]
                if not rest:
                    return gens(k + 1)
                cc = self.cond(rest[0])
                self.w(f"if {cc}; then")
                g.ifs, saved = rest, g.ifs
                self.sub(lambda: gens_after(k, 0))
                g.ifs = saved
                self.w("fi")
            self.loop(g.target.id, g.iter, inner, True)
        lines, _ = self.capture(lambda: gens(0))
        t = res.get("t")
        if t is None:
            raise Refuse("a comprehension whose element has no type")
        self.clear(t)
        self.w(f"{c}=0")
        self.o += lines
        return t

    def loop(self, var, itn, body, scoped=False):
        """for var in <list>: one shell loop over the index"""
        if isinstance(itn, ast.Call) and isinstance(itn.func, ast.Name) and itn.func.id == "every":
            return self.every_loop(var, itn, body)
        if isinstance(itn, ast.Call) and isinstance(itn.func, ast.Name) and self.defs.get(itn.func.id, {}).get("kind") == "op" and \
                parse_ty(self.defs[itn.func.id]["returns"], self.recs)[0] == "stream":
            return self.stream_loop(var, itn, body)
        xs = self.exn(itn)
        if xs.ty[0] not in ("list", "dict") or xs.ty == ("list", ("none",)):
            if xs.ty == ("list", ("none",)):
                return
            raise Refuse("a for over something that is not a list")
        elem = xs.ty[1] if xs.ty[0] == "list" else ("entry", xs.ty[1])
        lv = self.leaves(elem, xs.base)
        i, n_ = self.new("_i"), self.new("_n")
        self.w(f"{n_}=${{#{lv[0][0]}[@]}}; {i}=0")
        self.w(f"while [ ${i} -lt ${n_} ]; do")
        old_env = dict(self.env)
        self.env[var] = Ref(elem, xs.base, i)
        self.sub(body)
        if scoped:
            self.env = old_env
        self.w(f"  {i}=$(({i}+1))")
        self.w("done")

    def every_loop(self, var, call, body):
        interval = self.ex(call.args[0])
        tmo = self.ex(next(k.value for k in call.keywords if k.arg == "timeout"))
        t0, tk, el, iv, to = self.new("_t"), self.new("_t"), self.new("_t"), self.new("_t"), self.new("_t")
        self.w(f"{iv}={self.sv(interval)}; {to}={self.sv(tmo)}; {t0}=$(tooldef_clock)")
        self.w("while :; do")
        tick = self.new()
        self.env[var] = Ref(("rec", "Tick"), tick)
        def inner():
            self.w(f"{el}=$(( $(tooldef_clock) - {t0} )); {tick}__elapsed=${el}")
            body()
            self.w(f'if [ ${el} -ge ${to} ]; then break; fi')
            self.w(f"tooldef_sleep ${iv}")
        self.sub(inner)
        self.w("done")

    def stream_loop(self, var, call, body):
        d = self.defs[call.func.id]
        item = parse_ty(d["returns"], self.recs)[1]
        pre, cmd = self.call_parts(call)
        self.o += pre
        opts = self.op_stream_opts(d)
        self.w(f"{cmd} || return 1")
        base = self.new()
        dec = self.decoder(item, base)
        self.w(f"while td_stream_next {opts}; do")
        self.env[var] = Ref(item, base)
        def inner():
            self.w(f'TD_WHERE=event; {dec} || {{ exec 7<&-; return 1; }}')
            body()
        self.sub(inner)
        self.w("done")

    def op_stream_opts(self, d):
        o = d["options"]
        mode = ast.literal_eval(ast.unparse(dict_to_node(o["stream"]))) if "stream" in o else "sse"
        done = ast.literal_eval(ast.unparse(dict_to_node(o["done"]))) if "done" in o else "[DONE]"
        return f"{mode} {sq(done)}"

    # ---- calls --------------------------------------------------------------------------------------
    def x_Call(self, n):
        f = n.func
        if isinstance(f, ast.Name):
            nm = f.id
            d = self.defs.get(nm)
            if d is not None and d["kind"] == "record":
                return self.construct(nm, n)
            if d is not None and d["kind"] in ("op", "fn", "adapter", "tool"):
                return self.call_value(n)
            m = getattr(self, "b_" + nm, None)
            if m is None:
                raise Refuse(f"the built-in {nm}" + "")
            return m(n)
        if isinstance(f, ast.Attribute):
            if isinstance(f.value, ast.Name) and self.defs.get(f.value.id, {}).get("kind") == "store":
                return self.store_call(f.value.id, f.attr, n)
            return self.method(n)
        raise Refuse("a call of this form")

    def construct(self, name, n):
        kw = {k.arg: k.value for k in n.keywords}
        t = self.tmp(("rec", name))
        refs = {fn: self.ex(kw[fn]) for fn, _ft, _fd in self.fields[name] if fn in kw}
        extra = set(kw) - {fn for fn, _t, _d in self.fields[name]}
        if extra or n.args:
            raise Refuse(f"{name}: unknown fields or positional arguments")
        for fn, ft, fd in self.fields[name]:
            dst = Ref(ft, t.base + "__" + fn)
            if fn in refs:
                self.assign(dst, refs[fn])
            elif fd is not None:
                self.setval(dst, self.rec_default(fd))
            else:
                raise Refuse(f"{name}: field {fn} is required")
        return t

    def params_of(self, d):
        return d["params"]

    def call_parts(self, n, d=None, name=None):
        """(lines before, the command) of a call of an op, a fn, a tool or an adapter; the arguments are in the callee's slots"""
        name = name or n.func.id
        d = d or self.defs[name]
        sname = self.shname(name, d)
        ps = d["params"]
        if len(n.args) > len(ps):
            raise Refuse(f"{name}: too many arguments")
        given = {}
        for p, a in zip(ps, n.args):
            given[p["name"]] = a
        for k in n.keywords:
            given[k.arg] = k.value
        saved, self.o = self.o, []
        try:
            refs = {pn: self.ex(a) for pn, a in given.items()}
            for p in ps:
                pn = p["name"]
                if d["kind"] == "adapter":
                    continue
                ty = parse_ty(p["type"], self.recs)
                dst = Ref(ty, f"{sname}__{pn}")
                if pn in refs:
                    self.assign(dst, refs[pn])
                elif not p["required"]:
                    self.setval(dst, p["default"])
                else:
                    raise Refuse(f"{name}: argument {pn} is missing")
            if d["kind"] == "adapter":
                words = " ".join(self.sv(refs[p["name"]]) for p in ps if p["name"] in refs)
                kinds = ",".join(sorted(self.adapter_errors(d)))
                cmd = f"td_adapter {name} {sq(kinds)} adapter__{name} {words}".rstrip()
            else:
                cmd = sname
            return self.o, cmd
        finally:
            self.o = saved

    def setting_line(self, dst, f):
        """the shell lines that fill one field of a settings class: environment, then TOOLDEF_SETTINGS, then the default (14.3.14, R100)"""
        ty = parse_ty(f["type"], self.recs)
        if ty not in (("str",), ("int",), ("bool",)):
            raise Refuse(f"a settings field of type {f['type']}")
        env = f["env"]
        if env is not None and not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", env):
            raise Refuse("an environment variable name")
        default = self.lit_py(dict_to_node(f["default"]))
        ev = f'"${{{env}+1}}" "${{{env}-}}"' if env else '"" ""'           # set or not, then the value: no indirect expansion
        return (f"  if ! td_setting {sq(f['setting'])} {ty[0]} {sq(json.dumps(default))} {ev}; then td_fail_json; printf '%s\\n' \"$TD_J\" >&2; return 2; fi\n"
                f"  {dst}=$TD_R")

    def adapter_errors(self, d):
        e = d.get("opts", {}).get("errors")
        if not e:
            return set()
        v = ast.literal_eval(e)
        return set(v) if not isinstance(v, dict) else set(v)

    def shname(self, name, d):
        return {"op": "op__", "fn": "fn__", "tool": "tool__", "adapter": "adapter__", "scope": "scope__"}[d["kind"]] + name

    def ret_ref(self, name, d):
        rt = parse_ty(d["returns"], self.recs) if d.get("returns") else ("none",)
        return Ref(rt, self.shname(name, d) + "____ret"), rt

    def call_value(self, n, attempt=False):
        name = n.func.id
        d = self.defs[name]
        pre, cmd = self.call_parts(n)
        self.o += pre
        self.w(f"{cmd} || return 1")
        return self.result_of(name, d)

    def result_of(self, name, d):
        if d["kind"] == "adapter":
            rt = parse_ty(d["returns"], self.recs)
            t = self.tmp(rt)
            if rt == ("none",):
                return NONE
            if rt == ("bool",):
                self.w(f'case $TOOLDEF_RESULT in true) {t.base}=1;; false) {t.base}=0;; *) tooldef_fail adapter "adapter {name} gave a bool that is not true or false"; return 1;; esac')
            elif rt == ("int",):
                self.w(f'td_isint "$TOOLDEF_RESULT" || {{ tooldef_fail adapter "adapter {name} gave an int that is not digits"; return 1; }}; {t.base}=$TOOLDEF_RESULT')
            elif rt == ("str",):
                self.w(f'td_nous "$TOOLDEF_RESULT" || return 1; {t.base}=$TOOLDEF_RESULT')
            elif rt == ("list", ("str",)):
                self.w(f'td_nous "${{TOOLDEF_RESULT_LIST[*]}}" || return 1; {t.base}=("${{TOOLDEF_RESULT_LIST[@]}}")')
            else:
                raise Refuse(f"adapter {name} returns {rt}")
            return t
        src, rt = self.ret_ref(name, d)
        if rt == ("none",):
            return NONE
        if rt[0] == "stream":
            raise Refuse("a stream used as a value")
        t = self.tmp(rt)
        self.assign(t, src)
        return t

    def b_attempt(self, n):
        f = n.args[0]
        if not isinstance(f, ast.Name):
            raise Refuse("attempt of a call form")
        d = self.defs.get(f.id)
        if d is None or d["kind"] not in ("op", "fn", "adapter", "tool"):
            raise Refuse("attempt of this callee")
        call = ast.Call(func=f, args=n.args[1:], keywords=n.keywords)
        pre, cmd = self.call_parts(call, d, f.id)
        self.o += pre
        rt = parse_ty(d["returns"], self.recs) if d.get("returns") else ("none",)
        r = self.tmp(("res", rt))
        self.w(f"if {cmd}; then")
        def ok():
            self.put(r.base + "__ok", None, "1"); self.put(r.base + "__failed", None, "0")
            self.put(r.base + "__kind", None, "''"); self.put(r.base + "__message", None, "''")
            self.put(r.base + "__status" + FLAG, None, "1"); self.put(r.base + "__status", None, "0")
            if rt != ("none",):
                val = self.result_of(f.id, d)
                self.assign(Ref(rt, r.base + "__value"), val)
        self.sub(ok)
        self.w("else")
        def bad():
            self.w('if [ "$TD_HARD" = 1 ]; then return 1; fi')           # index and value pass attempt (8.3.6)
            self.put(r.base + "__ok", None, "0"); self.put(r.base + "__failed", None, "1")
            self.put(r.base + "__kind", None, '"$TOOLDEF_FAIL_KIND"'); self.put(r.base + "__message", None, '"$TOOLDEF_FAIL_MESSAGE"')
            self.w(f'if [ -n "$TOOLDEF_FAIL_STATUS" ]; then {r.base}__status=$TOOLDEF_FAIL_STATUS; {r.base}__status{FLAG}=0; else {r.base}__status=0; {r.base}__status{FLAG}=1; fi')
        self.sub(bad)
        self.w("fi")
        return r

    # ---- built-ins -----------------------------------------------------------------------------------
    def b_len(self, n):
        a = self.exn(n.args[0])
        t = self.tmp(("int",))
        if a.ty[0] in ("list", "dict"):
            elem = a.ty[1] if a.ty[0] == "list" else ("entry", a.ty[1])
            if a.ty == ("list", ("none",)):
                return self.lit(("int",), "0")
            self.w(f"{t.base}=${{#{self.leaves(elem, a.base)[0][0]}[@]}}")
        elif unopt(a.ty) == ("str",):
            self.w(f"td_len {self.sv(a)} || return 1; {t.base}=$TD_R")
        else:
            raise Refuse("len of this type")
        return t

    def b_sum(self, n):
        a = self.exn(n.args[0])
        if a.ty == ("list", ("int",)) or a.ty == ("list", ("none",)):
            t = self.tmp(("int",))
            self.w(f"{t.base}=0")
            if a.ty[1] == ("none",):
                return t
            i = self.new("_i")
            self.w(f"{i}=0")
            self.w(f'while [ ${i} -lt ${{#{a.base}[@]}} ]; do td_sumstep "${t.base}" "${{{a.base}[${i}]}}" || return 1; {t.base}=$TD_R; {i}=$(({i}+1)); done')   # a partial sum is checked after each addition (14.3.17)
            self.w(f'TD_R=${t.base}; td_range || return 1')
            return t
        raise Refuse("sum of this type")

    def b_max(self, n):
        a = self.exn(n.args[0])
        if a.ty != ("list", ("int",)):
            raise Refuse("max of this type")
        t, i = self.tmp(("int",)), self.new("_i")
        self.w(f'{t.base}="${{{a.base}[0]}}"; {i}=1')
        self.w(f'while [ ${i} -lt ${{#{a.base}[@]}} ]; do if [ "${{{a.base}[${i}]}}" -gt "${t.base}" ]; then {t.base}="${{{a.base}[${i}]}}"; fi; {i}=$(({i}+1)); done')
        return t

    def b_coalesce(self, n):
        a, b = self.ex(n.args[0]), self.ex(n.args[1])
        if a.ty[0] != "opt":
            raise Refuse("coalesce of a value that is not optional")
        ty = a.ty[1]
        t = self.tmp(ty)
        self.w(f'if [ {self.sv(self.flagref(a))} = 1 ]; then')
        self.sub(lambda: self.assign(t, b))
        self.w("else")
        self.sub(lambda: self.assign(t, Ref(ty, a.base, a.idx)))
        self.w("fi")
        return t

    def b_entries(self, n):
        a = self.exn(n.args[0])
        if a.ty[0] != "dict":
            raise Refuse("entries of a value that is not a dict")
        return Ref(("list", ("entry", a.ty[1])), a.base)

    def b_json_int(self, n):
        a = self.ex(n.args[0])
        if unopt(a.ty) != ("json",):
            raise Refuse("json_int of a value that is not Json")
        t = self.tmp(("opt", ("int",)))
        self.w(f"td_jsonint {self.sv(a)} || return 1; {t.base}=$TD_R; {t.base}{FLAG}=$TD_NONE")
        return t

    def b_iso_date(self, n):
        """the date `days_ago` days before today, from the date functions of jq, never `date` (14.3.16)"""
        given = list(n.args) + [k.value for k in n.keywords if k.arg == "days_ago"]
        if len(given) > 1 or any(k.arg != "days_ago" for k in n.keywords):
            raise Refuse("iso_date with arguments other than days_ago")
        d = self.exn(given[0]) if given else self.lit(("int",), "0")
        if unopt(d.ty) != ("int",):
            raise Refuse("iso_date of a days_ago that is not an int")
        t = self.tmp(("str",))
        self.w(f"td_isodate {self.sv(d)} || return 1; {t.base}=$TD_R")
        return t

    def b_pad(self, n):
        a, w = self.ex(n.args[0]), self.ex(n.args[1])
        t = self.tmp(("str",))
        self.w(f"td_pad {self.sv(a)} {self.sv(w)} || return 1; {t.base}=$TD_R")
        return t

    def b_unique(self, n):
        a = self.exn(n.args[0])
        if a.ty != ("list", ("str",)):
            raise Refuse("unique of a list that is not list[str]")
        t = self.tmp(a.ty)
        i, j, c, f = self.new("_i"), self.new("_j"), self.new("_n"), self.new("_f")
        self.w(f"{t.base}=(); {c}=0; {i}=0")
        self.w(f'while [ ${i} -lt ${{#{a.base}[@]}} ]; do')
        self.w(f'  {f}=0; {j}=0')
        self.w(f'  while [ ${j} -lt ${c} ]; do if [ "${{{t.base}[${j}]}}" = "${{{a.base}[${i}]}}" ]; then {f}=1; break; fi; {j}=$(({j}+1)); done')
        self.w(f'  if [ ${f} = 0 ]; then {t.base}[${c}]="${{{a.base}[${i}]}}"; {c}=$(({c}+1)); fi; {i}=$(({i}+1))')
        self.w("done")
        return t

    def b_sort_by(self, n):
        a = self.exn(n.args[0])
        fname = n.args[1].value
        rev = any(k.arg == "reverse" and isinstance(k.value, ast.Constant) and k.value.value for k in n.keywords)
        if a.ty[0] != "list":
            raise Refuse("sort_by of a value that is not a list")
        elem = a.ty[1]
        o, i, j, k, p, m = (self.new("_o"), self.new("_i"), self.new("_j"), self.new("_k"), self.new("_p"), self.new("_m"))
        ki = self.field(Ref(elem, a.base, i), fname)
        kp = self.field(Ref(elem, a.base, p), fname)
        if unopt(ki.ty)[0] not in ("str", "int"):
            raise Refuse("sort_by a field that is not str or int")
        isint = unopt(ki.ty)[0] == "int"
        # p's key comes after i's key: ascending p > i, descending p < i
        A, B = self.sv(kp), self.sv(ki)
        if isint:
            after = f"[ {A} {'-lt' if rev else '-gt'} {B} ]"
        else:
            after = f"[[ {A} {'<' if rev else '>'} {B} ]]"
        lv = self.leaves(elem, a.base)
        self.w(f"{o}=(); {i}=0")
        self.w(f"while [ ${i} -lt ${{#{lv[0][0]}[@]}} ]; do")
        self.w(f"  {j}=${{#{o}[@]}}")
        self.w(f"  while [ ${j} -gt 0 ]; do {p}=${{{o}[$(({j}-1))]}}; if {after}; then {j}=$(({j}-1)); else break; fi; done")
        self.w(f"  {k}=${{#{o}[@]}}; while [ ${k} -gt ${j} ]; do {o}[${k}]=${{{o}[$(({k}-1))]}}; {k}=$(({k}-1)); done")
        self.w(f"  {o}[${j}]=${i}; {i}=$(({i}+1))")
        self.w("done")
        t = self.tmp(a.ty)
        self.clear(t)
        self.w(f"{m}=0")
        self.w(f"while [ ${m} -lt ${{#{o}[@]}} ]; do {p}=${{{o}[${m}]}}")
        self.sub(lambda: self.assign(Ref(elem, t.base, m), Ref(elem, a.base, p)))
        self.w(f"  {m}=$(({m}+1))")
        self.w("done")
        return t

    def method(self, n):
        f = n.func
        recv = self.ex(f.value)
        args = [self.ex(a) for a in n.args]
        m = f.attr
        if unopt(recv.ty) == ("str",):
            if m == "strip" and not args:
                t = self.tmp(("str",)); self.w(f"td_strip {self.sv(recv)} || return 1; {t.base}=$TD_R"); return t
            if m in ("endswith", "startswith") and len(args) == 1:
                t = self.tmp(("bool",))
                pat = f"*{self.sv(args[0])}" if m == "endswith" else f"{self.sv(args[0])}*"
                self.w(f"if [[ {self.sv(recv)} == {pat} ]]; then {t.base}=1; else {t.base}=0; fi")
                return t
            if m == "split" and len(args) == 1:
                t = self.tmp(("list", ("str",)))
                self.w(f"td_split {self.sv(recv)} {self.sv(args[0])} || return 1; {t.base}=(\"${{TD_L[@]}}\")")
                return t
            if m == "join" and len(args) == 1 and args[0].ty == ("list", ("str",)):
                t, i = self.tmp(("str",)), self.new("_i")
                self.w(f"{t.base}=; {i}=0")
                self.w(f'while [ ${i} -lt ${{#{args[0].base}[@]}} ]; do if [ ${i} -gt 0 ]; then {t.base}="${t.base}"{self.sv(recv)}; fi; {t.base}="${t.base}${{{args[0].base}[${i}]}}"; {i}=$(({i}+1)); done')
                return t
        raise Refuse(f"the method {m}")

    # ---- stores ----------------------------------------------------------------------------------------
    def store_call(self, var, op, n):
        d = self.defs[var]
        ty = parse_ty(d["type"], self.recs)
        is_list = ty[0] == "list"
        sname = f"store__{var}__{op}"
        self.stores_used.setdefault(var, set()).add(op)
        if op == "get":
            self.w(f"{sname} || return 1")
            t = self.tmp(ty)
            self.assign(t, Ref(ty, f"store__{var}__item"))
            return t
        if op in ("set", "append"):
            if op == "append" and not is_list:
                raise Refuse("append on a store that is not a list")
            a = self.ex(n.args[0])
            self.assign(Ref(ty if op == "set" else ty[1], f"store__{var}__item"), a)
            self.w(f"{sname} || return 1")
            return NONE
        raise Refuse(f"the store method {op}")

    def gen_store_fns(self, var, ops):
        d = self.defs[var]
        ty = parse_ty(d["type"], self.recs)
        is_list = ty[0] == "list"
        per = d["per"] or ""
        nm, item = d["store"], f"store__{var}__item"
        out = []
        if "get" in ops:
            dec = self.decoder(ty, item)
            default = json.dumps(self.lit_py(dict_to_node(d["default"]))) if d["default"] is not None else "null"
            out.append(f"store__{var}__get() {{\n  tooldef_store_get {sq(nm)} {sq(per)} {1 if is_list else 0} || {{ td_clean_fail; return 1; }}\n"
                       f"  [ -n \"$TD_BODY\" ] || TD_BODY={sq(default)}\n  TD_WHERE={sq(nm)}; {dec}\n}}")
        if "set" in ops:
            r = Ref(ty, item)
            saved, self.o = self.o, []
            e = self.enc(r, False)
            lines = self.o; self.o = saved
            out.append(f"store__{var}__set() {{\n" + "\n".join(lines) + f"\n  tooldef_store_set {sq(nm)} {sq(per)} {1 if is_list else 0} \"${e}\" || {{ td_clean_fail; return 1; }}\n}}")
        if "append" in ops:
            r = Ref(ty[1], item)
            saved, self.o = self.o, []
            e = self.enc(r, False)
            lines = self.o; self.o = saved
            tail = (f'  if ! tooldef_store_append {sq(nm)} {sq(per)} "${e}"; then\n'
                    f'    td_clean_fail || return 1; td_note "{nm}: append failed ($TOOLDEF_FAIL_KIND), the tool continues: $TOOLDEF_FAIL_MESSAGE"; return 0\n  fi' if d["best_effort"] else
                    f'  tooldef_store_append {sq(nm)} {sq(per)} "${e}" || {{ td_clean_fail; return 1; }}')
            out.append(f"store__{var}__append() {{\n" + "\n".join(lines) + "\n" + tail + "\n}")
        return out

    # ---- statements ------------------------------------------------------------------------------------
    def stmts(self, body):
        for st in body:
            self.stmt(dict_to_node(st) if isinstance(st, dict) else st)

    def stmt(self, s):
        m = getattr(self, "s_" + type(s).__name__, None)
        if m is None:
            raise Refuse(f"the statement {type(s).__name__}")
        m(s)

    def s_Pass(self, s):
        self.w(":")

    def s_Assign(self, s):
        if len(s.targets) != 1 or not isinstance(s.targets[0], ast.Name):
            raise Refuse("an assignment target that is not a name")
        r = self.ex(s.value)
        name = s.targets[0].id
        if name in self.env:
            dst = self.env[name]
            if dst.ty != r.ty and dst.ty[0] == "opt" or dst.ty == r.ty:
                self.assign(dst, r)
            else:
                raise Refuse(f"{name} changes type")
        else:
            if r.ty in (("none",), ("list", ("none",))):
                raise Refuse("a variable that starts as None or []")
            dst = Ref(r.ty, f"{self.fn}__{name}")
            self.env[name] = dst
            self.assign(dst, r)

    def s_AnnAssign(self, s):
        ty = parse_ty(ast.unparse(s.annotation), self.recs)
        dst = Ref(ty, f"{self.fn}__{s.target.id}")
        self.env[s.target.id] = dst
        if s.value is not None:
            self.assign(dst, self.ex(s.value))
        elif ty[0] == "list":
            self.clear(dst)

    def s_Expr(self, s):
        v = s.value
        if isinstance(v, ast.Yield):
            return self.emit_stmt(v.value)
        if isinstance(v, ast.Call) and isinstance(v.func, ast.Name):
            nm = v.func.id
            if nm == "fail":
                return self.s_fail(v)
            if nm in ("flag", "note"):
                a = [self.ex(x) for x in v.args]
                words = " ".join(self.sv(x) for x in a)
                return self.w(f"td_{nm} {words}")
            if nm == "emit":
                return self.emit_stmt(v.args[0])
        self.ex(v)

    def s_fail(self, v):
        kind = self.ex(v.args[0])
        msg = self.ex(v.args[1])
        st = next((k.value for k in v.keywords if k.arg == "status"), None)
        words = f"{self.sv(kind)} {self.sv(msg)}"
        if st is not None:
            sr = self.ex(st)
            if sr.ty[0] == "opt":
                self.w(f'if [ {self.sv(self.flagref(sr))} = 1 ]; then tooldef_fail {words}; else tooldef_fail {words} {self.sv(Ref(("int",), sr.base, sr.idx))}; fi')
            else:
                self.w(f"tooldef_fail {words} {self.sv(sr)}")
        else:
            self.w(f"tooldef_fail {words}")
        self.w("return 1")

    def emit_stmt(self, node):
        """a stream item: print one JSON line (10.4). One small function, for the merge with `yield x`."""
        r = self.ex(node)
        e = self.enc(r, False)
        self.w(f'printf \'%s\\n\' "${e}"')

    def s_Return(self, s):
        if s.value is not None:
            r = self.ex(s.value)
            if self.rettype != ("none",):
                self.assign(Ref(self.rettype, self.retbase), r)
        self.w("return 2" if self.with_depth else "return 0")

    def s_If(self, s):
        c = self.cond(s.test)
        self.w(f"if {c}; then")
        self.sub(lambda: self.stmts(s.body) or self.w(":"))
        if s.orelse:
            self.w("else")
            self.sub(lambda: self.stmts(s.orelse) or self.w(":"))
        self.w("fi")

    def s_For(self, s):
        if not isinstance(s.target, ast.Name):
            raise Refuse("a tuple target in a for")
        self.loop(s.target.id, s.iter, lambda: self.stmts(s.body) or self.w(":"))

    def s_With(self, s):
        if len(s.items) != 1 or s.items[0].optional_vars is not None:
            raise Refuse("a with of this form")
        call = s.items[0].context_expr
        name = call.func.id
        d = self.defs[name]
        if d["kind"] == "scope":
            pre, _c = self.call_parts(call)
            enter, exit_ = f"scope__{name}__enter", f"scope__{name}__exit"
        elif d["kind"] == "adapter" and d.get("opts", {}).get("scope") in ("True", True):
            pre, _c = self.call_parts(call)
            ads = " ".join(self.sv(self.ex(a)) for a in call.args)
            kinds = sq(",".join(sorted(self.adapter_errors(d))))
            enter, exit_ = f"td_adapter {name} {kinds} adapter__{name}__enter {ads}".rstrip(), f"td_adapter {name} {kinds} adapter__{name}__exit"
        else:
            raise Refuse("with: not a scope")
        self.o += pre
        self.w(f"{enter} || return 1")
        bf = self.new("_w")
        # the body is a function of its own; a return inside it ends with 2 and the value is in the enclosing function's slot
        saved = (self.o, self.ind)
        self.o, self.ind = [], "  "
        self.with_depth += 1
        self.stmts(s.body)
        self.with_depth -= 1
        body_lines = self.o
        self.o, self.ind = saved
        self.aux.append(f"{bf}() {{\n" + "\n".join(body_lines) + "\n  return 0\n}")
        rc, sk, sm, ss = self.new("_r"), self.new("_s"), self.new("_s"), self.new("_s")
        self.w(f"{bf}; {rc}=$?")
        self.w(f'{sk}=$TOOLDEF_FAIL_KIND; {sm}=$TOOLDEF_FAIL_MESSAGE; {ss}=$TOOLDEF_FAIL_STATUS; {sk}h=$TD_HARD')
        self.w(f"if ! {exit_}; then")
        self.w(f'  if [ ${rc} != 1 ]; then td_flag "$TOOLDEF_FAIL_KIND" "$TOOLDEF_FAIL_MESSAGE"; fi')      # 9.2.4: the failure after the body is a flag
        self.w("fi")
        self.w(f"if [ ${rc} = 1 ]; then TOOLDEF_FAIL_KIND=${sk}; TOOLDEF_FAIL_MESSAGE=${sm}; TOOLDEF_FAIL_STATUS=${ss}; TD_HARD=${sk}h; return 1; fi")
        self.w(f"if [ ${rc} = 2 ]; then return {2 if self.with_depth else 0}; fi")

    # ---- definitions -----------------------------------------------------------------------------------
    def begin_fn(self, shname, params, rettype, retbase=None):
        self.fn, self.env, self.o = shname, {}, []
        self.rettype, self.retbase = rettype, retbase or shname + "____ret"
        self.with_depth = 0
        for p in params:
            self.env[p["name"]] = Ref(parse_ty(p["type"], self.recs), f"{shname}__{p['name']}")

    def end_fn(self, header):
        body = "\n".join(self.o)
        return f"{header}() {{\n{body}\n  return 0\n}}"

    def gen_fn(self, name, d):
        sn = f"fn__{name}"
        rt = parse_ty(d["returns"], self.recs)
        self.begin_fn(sn, d["params"], rt)
        self.stmts(d["body"])
        return self.end_fn(sn)

    def gen_scope(self, name, d):
        sn = f"scope__{name}"
        self.begin_fn(sn, d["params"], ("none",))
        body = [dict_to_node(x) for x in d["body"]]
        k = next(i for i, s in enumerate(body) if isinstance(s, ast.Expr) and isinstance(s.value, ast.Yield))
        for s in body[:k]:
            self.stmt(s)
        pre = self.end_fn(sn + "__enter")
        env = self.env
        self.o = []
        self.env = env
        for s in body[k + 1:]:
            self.stmt(s)
        return pre, self.end_fn(sn + "__exit")

    def path_word(self, d):
        node = dict_to_node(d["path_node"])
        if isinstance(node, ast.Constant):
            return sq(node.value)
        if isinstance(node, ast.JoinedStr):
            return self.sv(self.x_JoinedStr(node, quote=True))
        raise Refuse("an op path that is not text")

    def gen_op(self, name, d):
        sn = f"op__{name}"
        rt = parse_ty(d["returns"], self.recs)
        self.begin_fn(sn, d["params"], rt)
        o = d["options"]
        opt = lambda k: dict_to_node(o[k]) if k in o else None
        path = self.path_word(d)
        pv = self.new("_t")
        self.w(f"{pv}={path}")
        qn = opt("query")
        query = "''"
        if qn is not None:
            query = f'"${self.json_node(qn, True)}"'
        bn = opt("json")
        body = "''"
        if bn is not None:
            body = f'"${self.json_node(bn, True)}"'
        if opt("multipart") is not None or opt("headers") is not None:
            raise Refuse("an op with multipart or headers")
        tm = ast.literal_eval(ast.unparse(opt("timeout"))) if opt("timeout") is not None else self.svc_timeout()
        args = f'{d["method"]} {d["base"]} "${pv}" {query} {body} {tm}'
        stream = rt[0] == "stream"
        if stream:
            self.w(f"td_stream_open {args} {self.op_stream_opts(d).split()[0]} || return 1")
            return self.end_fn(sn)
        self.w(f"td_request {args} || return 1")
        if rt == ("none",):
            return self.end_fn(sn)
        un = ast.literal_eval(ast.unparse(opt("unwrap"))) if opt("unwrap") is not None else None
        uo = bool(ast.literal_eval(ast.unparse(opt("unwrap_optional")))) if opt("unwrap_optional") is not None else False
        dec = self.decoder(rt, sn + "____ret", un, uo)
        self.w(f'td_clean "${pv}" || return 1; TD_WHERE=$TD_R; {dec} || return 1')       # the real path, as rt.py quotes it; the decoder cuts and cleans it
        return self.end_fn(sn)

    def json_node(self, node, body):
        """a JSON text for a query or body expression: a dict literal of values, or any value"""
        if isinstance(node, ast.Dict):
            v, sep = self.new("_j"), self.new("_s")
            self.w(f"{v}=; {sep}=")
            for k, val in zip(node.keys, node.values):
                if not isinstance(k, ast.Constant) or not isinstance(k.value, str):
                    raise Refuse("a dict literal with a key that is not text")
                e = self.enc(self.ex(val), body)
                self.w(f'{v}="${v}${sep}{qj(k.value)}:${e}"; {sep}=,')
            self.w(f'{v}="{{${v}}}"')
            return v
        return self.enc(self.ex(node), body)

    def svc_timeout(self):
        if not self.svc:
            return 10
        kw = {k["arg"]: k["value"] for k in self.svc["node"]["keywords"]}
        return ast.literal_eval(ast.unparse(dict_to_node(kw["timeout"]))) if "timeout" in kw else 10

    def service_fns(self):
        out = []
        if not self.svc:
            return out
        kw = {k["arg"]: dict_to_node(k["value"]) for k in self.svc["node"]["keywords"]}
        bases = ast.literal_eval(ast.unparse(kw["bases"])) if "bases" in kw else {}
        errors = ast.literal_eval(ast.unparse(kw["errors"])) if "errors" in kw else {}
        et = ast.literal_eval(ast.unparse(kw["error_text"])) if "error_text" in kw else None
        cases = []
        for b, tpl in bases.items():
            if not IDENT.fullmatch(b) and not re.fullmatch(r"[A-Za-z][A-Za-z0-9]*", b):
                raise Refuse(f"base name {b}")
            parts = re.split(r"\{([A-Za-z][A-Za-z0-9]*)\}", tpl)
            word = "".join(sq(p) if i % 2 == 0 else f"${{TOOLDEF_CONFIG_{p}:-}}" for i, p in enumerate(parts))
            cases.append(f'    {b}) TD_BASE="{word}" ;;'.replace("'", "'"))
        out.append("td_base() {\n  case $1 in\n" + "\n".join(f"    {b}) TD_BASE=" + "".join(sq(p) if i % 2 == 0 else f'"${{TOOLDEF_CONFIG_{p}:-}}"' for i, p in enumerate(re.split(r"\{([A-Za-z][A-Za-z0-9]*)\}", tpl))) + " ;;" for b, tpl in bases.items())
                   + "\n    *) return 1 ;;\n  esac\n}")
        out.append("td_errmap() {\n  TD_KIND=\n  case $1 in\n" + "\n".join(f"    {int(k)}) TD_KIND={sq(v)} ;;" for k, v in errors.items()) + "\n  esac\n}")
        out.append("td_errtext() {\n  " + (f"td_errtext_key {sq(et)}" if et else "TD_TEXT=") + "\n}")
        auth = kw.get("auth")
        sec = None
        if auth is not None:
            for x in ast.walk(auth):
                if isinstance(x, ast.Call) and getattr(x.func, "id", "") == "secret":
                    sec = x.args[0].value
        if sec:
            if not re.fullmatch(r"[A-Za-z][A-Za-z0-9]*", sec):
                raise Refuse("a secret name")
            out.append("td_auth() {\n  TD_SECRET=\n"
                       f'  if [ -n "${{TOOLDEF_SECRET_{sec}_FILE:-}}" ]; then TD_SECRET=$(cat "$TOOLDEF_SECRET_{sec}_FILE") || return 1\n'
                       f'  else TD_SECRET=${{TOOLDEF_SECRET_{sec}:-}}; fi\n}}')
        else:
            out.append("td_auth() {\n  TD_SECRET=\n}")
        return out

    def per_fn(self):
        names = sorted({d["per"] for d in self.defs.values() if d["kind"] == "store" and d["per"]})
        for nm in names:
            if not re.fullmatch(r"[A-Za-z][A-Za-z0-9]*", nm):
                raise Refuse("a per= name")
        return "td_per() {\n  TD_PER=\n  case $1 in\n" + "".join(f"    {nm}) TD_PER=${{TOOLDEF_PER_{nm}:-}} ;;\n" for nm in names) + "  esac\n}"


def check_names(t):
    def ok(n, what):
        if not (isinstance(n, str) and IDENT.fullmatch(n)):
            raise Refuse(f"{what} name {n!r} is not a plain identifier without a double underscore")
    ok(t["name"], "tool")
    for p in t["params"]:
        ok(p["name"], "parameter")
    for k, d in t["defs"].items():
        ok(k, d["kind"])
        for p in d.get("params", ()):
            ok(p["name"], "parameter")
        for f in d.get("fields", ()):
            ok(f["name"], "field")


def generate_sh(t, adapters=None):
    """tool IR -> the text of one shell file. `adapters`: the names that have a shell body (None: do not check).
    Raises Refuse, with the reason for the coverage table, when it writes nothing."""
    if t.get("targets") is not None and "shell" not in t["targets"]:
        raise Refuse(f"the tool does not list the target 'shell' (its targets: {sorted(t['targets'])}) (spec 6.6.2)")
    if t.get("native"):
        raise Refuse("a header-only (native) tool: its body is hand-written for each target")
    if t.get("check") != []:
        raise Refuse(f"the check failed: {t.get('check')}")
    check_names(t)
    for n, d in t["defs"].items():
        if d["kind"] == "adapter" and adapters is not None and n not in adapters:
            raise Refuse(f"the tool calls the adapter {n}, which has no shell body (9.1.3)")
    try:
        return _generate(t)
    except (IndexError, KeyError) as e:
        raise Refuse(f"reads a list nested in a list element, which has no shell form ({type(e).__name__})")


def _generate(t):
    g = Gen(t)
    parts = []
    name = t["name"]
    rt = parse_ty(t["returns"], g.recs)
    stream = rt[0] == "stream"
    # records of the tool's parameters: one synthetic record
    pfields = []
    for p in t["params"]:
        ty = parse_ty(p["type"], g.recs)
        d = ("none_",) if False else None
        if "settings" in p:
            pfields.append((p["name"], ("opt", ty), (None,)))      # a class value may be given (R94); without one the entry fills it from the settings
        elif p["required"]:
            pfields.append((p["name"], ty, None))
        else:
            pfields.append((p["name"], ty, (p["default"],)))
    g.fields["_Params"] = pfields
    g.recs["_Params"] = {"kind": "record", "order": 10 ** 6, "fields": [], "name": "_Params"}
    fns = []
    for n, d in t["defs"].items():
        if d["kind"] == "fn":
            fns.append(g.gen_fn(n, d))
        elif d["kind"] == "scope":
            fns += list(g.gen_scope(n, d))
        elif d["kind"] == "op":
            fns.append(g.gen_op(n, d))
    tsn = f"tool__{name}"
    g.begin_fn(tsn, t["params"], rt)
    g.stmts(t["body"])
    fns.append(g.end_fn(tsn))
    for var, ops in g.stores_used.items():
        fns += g.gen_store_fns(var, ops)
    g.caller = True
    pdec = g.decoder(("rec", "_Params"), tsn)
    g.caller = False
    settings = []
    for p in t["params"]:
        if "settings" in p:
            lines = [g.setting_line(f"{tsn}__{p['name']}__{f['name']}", f).replace("\n  ", "\n    ").replace("  if", "    if", 1)
                     for f in t["defs"][p["settings"]]["fields"]]
            settings.append(f'  if [ "${{{tsn}__{p["name"]}{FLAG}}}" = 1 ]; then\n' + "\n".join(lines) + "\n  fi")
    # output
    g.o, g.ind = [], "  "
    if stream:
        outp = ['  td_flags_json || { td_fail_json; printf \'%s\\n\' "$TD_J" >&2; return 2; }; printf \'%s\\n\' "$TD_J" >&2']
    else:
        g.fn = tsn
        # the encoder runs in tooldef_main, not in a function: a failed helper there ends the run with the fail JSON, status 2
        g.efail = "{ td_fail_json; printf '%s\\n' \"$TD_J\" >&2; return 2; }"
        e = g.enc(Ref(rt, tsn + "____ret"), False) if rt != ("none",) else None
        g.efail = "return 1"
        enc_lines = "\n".join(g.o)
        jv = "${" + e + "}" if e else "null"
        outp = [enc_lines, "  td_flags_json || { td_fail_json; printf '%s\\n' \"$TD_J\" >&2; return 2; }; printf '%s\\n' \"{\\\"json\\\":" + jv + ",${TD_J#\\{}\""]
    exits = "\n".join(f"    {sq(k)}) TD_EX=$((TD_EX > {int(v)} ? TD_EX : {int(v)})) ;;" for k, v in g.exitmap.items())
    main = f'''tooldef_main() {{
  case ${{1-}} in --check) shift; tooldef_requirements "$@"; return $? ;; esac
  td_need_jq || return 127
  TD_BODY=${{1-}}; [ -n "$TD_BODY" ] || TD_BODY='{{}}'
  TD_WHERE=params
  if ! {pdec}; then td_fail_json; printf '%s\\n' "$TD_J" >&2; return 2; fi
{chr(10).join(settings)}
  if ! {tsn}; then td_fail_json; printf '%s\\n' "$TD_J" >&2; return 2; fi
{chr(10).join(outp)}
  TD_EX=0; local_i=0
  while [ $local_i -lt ${{#TD_FK[@]}} ]; do
    case ${{TD_FK[$local_i]}} in
{exits}
    esac
    local_i=$((local_i+1))
  done
  return $TD_EX
}}'''
    if not stream:
        pass
    out = ["#!/usr/bin/env bash", f"# generated from the tool IR of {name} by tooldef.gen_sh. bash 3.2 or later, zsh 5.9.", RT_SH]
    out += g.service_fns() or ["td_base() { return 1; }\ntd_errmap() { TD_KIND=; }\ntd_errtext() { TD_TEXT=; }\ntd_auth() { TD_SECRET=; }"]
    out.append(g.per_fn())
    out += fns + g.aux + g.decs + [main]
    out.append('[ "${TOOLDEF_NO_MAIN:-}" = 1 ] || { tooldef_main "$@"; exit $?; }')
    return "\n\n".join(out) + "\n"


def coverage(tools, adapters=None):
    """tools: [(name, ir)]. -> rows (name, 'generated' or 'refused', reason, text or None)"""
    rows = []
    for name, ir in tools:
        try:
            rows.append((name, "generated", "", generate_sh(ir, adapters)))
        except Refuse as e:
            rows.append((name, "refused", str(e), None))
    return rows


def render_coverage(rows):
    w = max(len(r[0]) for r in rows)
    return "\n".join(f"{r[0]:<{w}}  {r[1]:<9}  {r[2]}".rstrip() for r in rows)


def main(argv=None):
    """python -m tooldef.gen_sh [--adapters a,b] [--out DIR] FILE.py...  Writes DIR/<tool>.sh for each tool it accepts and prints the coverage table."""
    import argparse, sys
    from .ir import build_tool_ir, tools_of_file
    from .source import load_file
    ap = argparse.ArgumentParser(prog="tooldef.gen_sh")
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", default=".")
    ap.add_argument("--adapters", default=None, help="comma list of the adapters that have a shell body; default: do not check")
    a = ap.parse_args(argv)
    ads = None if a.adapters is None else {x for x in a.adapters.split(",") if x}
    tools = []
    for f in a.files:
        p = pathlib.Path(f)
        defs = load_file(p)
        tools += [(t, build_tool_ir(defs, t)) for t in tools_of_file(defs, p.stem)]
    rows = coverage(tools, ads)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, status, _r, text in rows:
        if text:
            (out / f"{name}.sh").write_text(text)
    print(render_coverage(rows))
    return 0 if all(r[1] == "generated" for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
