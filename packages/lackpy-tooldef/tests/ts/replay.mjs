// Replay the recorded examples against the compiled TypeScript modules. Usage: node replay.mjs MODULE_DIR EXAMPLE_DIR
// Prints one JSON object: example name -> the same result dict that tests/replay.py builds.
import { readdirSync, readFileSync } from "node:fs";
import { pathToFileURL } from "node:url";
import path from "node:path";

const [modDir, exDir] = process.argv.slice(2);

const dec = (v) => {
  if (Array.isArray(v)) return v.map(dec);
  if (v && typeof v === "object") {
    const ks = Object.keys(v);
    if (ks.length === 1 && ks[0] === "$bytes") return Uint8Array.from(v.$bytes, (c) => c.charCodeAt(0));
    return Object.fromEntries(ks.map((k) => [k, dec(v[k])]));
  }
  return v;
};
const enc = (v) => {
  if (v instanceof Uint8Array) return { $bytes: String.fromCharCode(...v) };
  if (Array.isArray(v)) return v.map(enc);
  if (v && typeof v === "object") return Object.fromEntries(Object.entries(v).map(([k, x]) => [k, enc(x)]));
  return v;
};
const copy = (v) => JSON.parse(JSON.stringify(v));

class ReplaySvc {
  constructor(routes, log) {
    this.routes = new Map(routes.map((r) => [`${r.method} ${r.path}`, r.replies]));
    this.count = new Map();
    this.log = log;
  }
  async request(req) {
    const entry = { method: req.method, path: req.path };
    if (req.query !== null && req.query !== undefined) entry.query = req.query;
    if (req.json !== null && req.json !== undefined) entry.json = req.json;
    this.log.push(entry);
    const key = `${req.method} ${req.path}`;
    const replies = this.routes.get(key);
    if (!replies) return { status: 404, body: { error: "no route" } };
    const n = (this.count.get(key) ?? 0) + 1;
    this.count.set(key, n);
    const r = replies[Math.min(n, replies.length) - 1];
    if (r.error) {
      const e = new Error(r.message ?? `${req.method} ${req.path}`);
      e.name = r.error === "timeout" ? "TimeoutError" : "Error";
      throw e;
    }
    return { status: r.status, body: dec(r.body) };
  }
}

const rt = await import(pathToFileURL(path.join(modDir, "rt.js")).href);

class MemStore {
  constructor(before, fail) { this.data = copy(before); this.fail = fail; }
  down(op) { if (this.fail && this.fail.ops.includes(op)) throw new rt.StoreError(this.fail.kind, this.fail.message ?? "down"); }
  get(name) { this.down("get"); return this.data[name] ?? null; }
  set(name, per, value) { this.down("set"); this.data[name] = copy(value); }
  append(name, per, item) { this.down("append"); (this.data[name] ??= []).push(copy(item)); }
}

function adapter(spec, log) {
  if (spec.scope) {
    return () => {
      if (spec.enter_raises) throw new Error(spec.enter_raises);
      log.push("lock");
      return () => { log.push("unlock"); if (spec.exit_raises) throw new Error(spec.exit_raises); };
    };
  }
  if (spec.fails) return () => { throw new rt.ToolFail(spec.fails.kind, spec.fails.message); };
  if (spec.raises) return () => { throw new Error(spec.raises); };
  if ("returns" in spec) return () => dec(spec.returns);
  return (...a) => dec(spec.by_arg[String(a[0])] ?? spec.default);
}

const out = {};
for (const file of readdirSync(exDir).filter((f) => f.endsWith(".json")).sort()) {
  const ex = JSON.parse(readFileSync(path.join(exDir, file), "utf8"));
  if (ex.targets && !ex.targets.includes("typescript")) continue;
  const mod = await import(pathToFileURL(path.join(modDir, `${ex.tool}.js`)).href);
  const log = [];
  const svc = new ReplaySvc(ex.replies, log);
  const ad = Object.fromEntries(Object.entries(ex.adapters).map(([n, s]) => [n, adapter(s, log)]));
  const store = ex.no_store ? null : new MemStore(ex.store_before ?? {}, ex.store_fail);
  let t = 0;
  const opts = { params: dec(ex.params), settings: ex.settings, stores: store, today: ex.today };
  if (ex.clock === "fake") { opts.clock = () => t; opts.sleep = (s) => { t += s; }; }
  const res = {};
  try {
    const r = await mod.run(svc, ad, opts);
    Object.assign(res, { json: enc(r.json), flags: r.flags, notes: r.notes });
  } catch (e) {
    if (!(e instanceof mod.ToolFail)) throw e;
    res.fail = { kind: e.kind, message: e.message, ...(e.status !== null ? { status: e.status } : {}) };
  }
  res.log = log;
  if (store) res.store_after = store.data;
  if (ex.clock === "fake") res.elapsed = t;
  out[ex.name] = res;
}
process.stdout.write(JSON.stringify(out));
