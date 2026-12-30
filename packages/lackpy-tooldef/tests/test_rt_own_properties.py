"""The TypeScript runtime reads data with an own-property test, never `in`: `in` also reads the prototype chain, so a name such
as `valueOf` would look present in an empty object. Each case runs the committed no-build `rt.js` under node."""
import json, shutil, subprocess

import pytest
from tooldef.gen_ts import RT_JS

NODE = shutil.which("node")
SCRIPT = r"""
import * as rt from "./rt.js";
const out = {};
const T = async (name, f) => { try { out[name] = await f(); } catch (e) { out[name] = "throws: " + e.constructor.name; } };
const field = (name, req, def) => ({ name, schema: { k: "json" }, req, def });
const own = (o, k) => Object.prototype.hasOwnProperty.call(o, k);
const svcReply = (body) => ({ request: async () => ({ status: 200, body }) });
const ctxFor = (body, settings = {}) => new rt.Ctx(svcReply(body), null, { settings }, {}, 10);

for (const n of ["valueOf", "toString", "constructor", "hasOwnProperty"]) {
  // a missing required field is an error, an optional one takes its default as an own value
  await T(`mkRec-required-${n}`, () => rt.mkRec({ name: "R", fields: [field(n, true)] }, {}));
  await T(`mkRec-default-${n}`, () => { const r = rt.mkRec({ name: "R", fields: [field(n, false, 5)] }, {}); return [own(r, n), r[n]]; });
  await T(`mkRec-given-${n}`, () => { const r = rt.mkRec({ name: "R", fields: [field(n, true)] }, { [n]: 7 }); return [own(r, n), r[n]]; });
  const rec = { k: "rec", rec: () => ({ name: "R", fields: [field(n, true)] }) };
  await T(`decode-missing-${n}`, () => rt.decode(rec, JSON.parse("{}")));
  await T(`decode-given-${n}`, () => { const r = rt.decode(rec, JSON.parse(`{"${n}": 3}`)); return [own(r, n), r[n]]; });
  await T(`setting-${n}`, () => ctxFor(null).setting(n, "dflt"));
  await T(`setting-given-${n}`, () => ctxFor(null, { [n]: "set" }).setting(n, "dflt"));
  await T(`unwrap-${n}`, () => ctxFor({ other: 1 }).op("GET", "b", "/p", { k: "json" }, { unwrap: n }));
  await T(`unwrap-given-${n}`, () => ctxFor({ [n]: 9 }).op("GET", "b", "/p", { k: "json" }, { unwrap: n }));
}
await T("eq-valueOf", () => rt.eq({ valueOf: 1 }, { toString: 1 }));
await T("eq-same", () => rt.eq({ valueOf: 1 }, { valueOf: 1 }));
// __proto__ is a name like any other: it becomes an own property, and the prototype stays untouched
const pj = JSON.parse('{"__proto__": 4}');
const prec = { k: "rec", rec: () => ({ name: "R", fields: [field("__proto__", true)] }) };
await T("proto-default", () => { const r = rt.mkRec({ name: "R", fields: [field("__proto__", false, 5)] }, {}); return [own(r, "__proto__"), r["__proto__"], Object.getPrototypeOf(r) === Object.prototype]; });
await T("proto-decode", () => { const r = rt.decode(prec, pj); return [own(r, "__proto__"), r["__proto__"], Object.getPrototypeOf(r) === Object.prototype]; });
await T("proto-decode-missing", () => rt.decode(prec, JSON.parse("{}")));
console.log(JSON.stringify(out, (k, v) => (typeof v === "function" ? "<function>" : v === undefined ? "<undefined>" : v)));
"""


@pytest.fixture(scope="module")
def got(tmp_path_factory):
    if not NODE:
        pytest.skip("needs node")
    d = tmp_path_factory.mktemp("rtown")
    shutil.copy(RT_JS, d / "rt.js")
    (d / "package.json").write_text('{"type": "module"}')
    (d / "t.mjs").write_text(SCRIPT)
    done = subprocess.run([NODE, "t.mjs"], cwd=d, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    return json.loads(done.stdout)


NAMES = ["valueOf", "toString", "constructor", "hasOwnProperty"]


@pytest.mark.parametrize("n", NAMES)
def test_a_name_on_the_prototype_chain_is_not_a_present_field(got, n):
    assert got[f"mkRec-required-{n}"] == "throws: TypeError"
    assert got[f"mkRec-default-{n}"] == [True, 5]
    assert got[f"mkRec-given-{n}"] == [True, 7]
    assert got[f"decode-missing-{n}"] == "throws: ToolFail"
    assert got[f"decode-given-{n}"] == [True, 3]


@pytest.mark.parametrize("n", NAMES)
def test_a_setting_or_unwrap_key_on_the_prototype_chain_is_absent(got, n):
    assert got[f"setting-{n}"] == "dflt"
    assert got[f"setting-given-{n}"] == "set"
    assert got[f"unwrap-{n}"] == "throws: ToolFail"
    assert got[f"unwrap-given-{n}"] == 9


def test_object_equality_compares_own_keys_only(got):
    assert got["eq-valueOf"] is False and got["eq-same"] is True


def test_a_field_named_proto_is_an_own_value_and_the_prototype_is_untouched(got):
    assert got["proto-default"] == [True, 5, True]
    assert got["proto-decode"] == [True, 4, True]
    assert got["proto-decode-missing"] == "throws: ToolFail"
