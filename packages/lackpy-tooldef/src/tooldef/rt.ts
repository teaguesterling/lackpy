// Runtime for generated TypeScript tool modules. No dependency: ES2022 and the platform only.
// Python is the reference. Each helper here means what the Python of src/tooldef/rt.py means.
/* eslint-disable @typescript-eslint/no-explicit-any */

// ---- failures ------------------------------------------------------------------------------------
export class ToolFail extends Error {
  kind: string;
  status: number | null;
  constructor(kind: string, message = "", status: number | null = null) {
    super(`${kind}: ${message}`);
    this.name = "ToolFail";
    this.kind = kind;
    this.message = message;
    this.status = status;
  }
}

/** Thrown by a store binding. `tooldefKind` becomes the kind of the ToolFail (store, locked, conflict, offline). */
export class StoreError extends Error {
  tooldefKind: string;
  constructor(kind: string, message = "") {
    super(message);
    this.tooldefKind = kind;
  }
}

/** The analogue of Python's IndexError: run() turns it into a ToolFail of kind `index`. attempt() does not catch it. */
export class PyIndexError extends Error {}
/** The analogue of Python's ZeroDivisionError (R79) and of a result out of range (R80): run() turns it into a ToolFail of kind `value`. */
export class PyValueError extends Error {}

// ---- the service object --------------------------------------------------------------------------
export interface Part { data: Uint8Array; filename: string | null; content_type: string | null }
export interface Request {
  method: string;
  base: string;
  path: string;
  query: Record<string, unknown> | null;
  json: unknown;
  multipart: Record<string, Part> | null;
  headers: Record<string, string> | null;
  timeout: number;
  stream: string | null;
}
/** For a stream, `body` is an iterable or async iterable of decoded events. Otherwise it is the decoded body (bytes: Uint8Array). */
export interface Reply { status: number; body: unknown }
/** One call. Reject with a TimeoutError or AbortError for a timeout; any other rejection means unreachable. */
export interface Svc { request(req: Request): Promise<Reply> }

export interface Flag { kind: string; message: string }
export interface Outcome<T> { value: T; json: unknown; flags: Flag[]; notes: string[] }
export type Release = (failed: boolean) => void | Promise<void>;
export interface StoreBinding {
  get(name: string, per: string | null, isList: boolean): unknown | Promise<unknown>;       // null or undefined: not stored yet
  set(name: string, per: string | null, value: unknown, isList: boolean): void | Promise<void>;
  append(name: string, per: string | null, item: unknown): void | Promise<void>;
}
export interface RunOptions {
  settings?: Record<string, unknown>;
  clock?: () => number;                                    // seconds
  sleep?: (seconds: number) => void | Promise<void>;
  stores?: StoreBinding | null;
  today?: string;                                          // YYYY-MM-DD: pins iso_date
}

// Data is read with an own-property test, never `in` (which also reads the prototype chain: `valueOf`, `toString`, ...), and a
// key is written with `put` (a plain `o["__proto__"] = v` sets the prototype, not a value).
const has = (o: object, k: string): boolean => Object.prototype.hasOwnProperty.call(o, k);
const put = (o: Record<string, any>, k: string, v: any): void => {
  Object.defineProperty(o, k, { value: v, writable: true, enumerable: true, configurable: true });
};

// ---- Python meaning: equality, order, truth, text -------------------------------------------------
export function pyType(v: unknown): string {
  if (v === null || v === undefined) return "NoneType";
  if (typeof v === "boolean") return "bool";
  if (typeof v === "number") return Number.isInteger(v) ? "int" : "float";
  if (typeof v === "string") return "str";
  if (Array.isArray(v)) return "list";
  if (v instanceof Uint8Array) return "bytes";
  return "dict";
}

export function eq(a: any, b: any): boolean {
  if (a === undefined) a = null;
  if (b === undefined) b = null;
  if (a === b) return true;
  if (Array.isArray(a)) return Array.isArray(b) && a.length === b.length && a.every((x, i) => eq(x, b[i]));
  if (a instanceof Uint8Array) return b instanceof Uint8Array && a.length === b.length && a.every((x, i) => x === b[i]);
  if (a !== null && b !== null && typeof a === "object" && typeof b === "object" && !Array.isArray(b)) {
    const ka = Object.keys(a), kb = Object.keys(b);
    return ka.length === kb.length && ka.every((k) => has(b, k) && eq(a[k], b[k]));
  }
  return false;
}

export function T(v: any): boolean {                         // Python truth
  if (v === null || v === undefined || v === false || v === 0 || v === "") return false;
  if (Array.isArray(v) || v instanceof Uint8Array) return v.length > 0;
  if (typeof v === "object") return Object.keys(v).length > 0;
  return true;
}

function cps(s: string): number[] {
  return Array.from(s, (c) => c.codePointAt(0) as number);
}

/** Python order: numbers by value, strings and lists by code point, anything else is a TypeError. */
export function cmp(a: any, b: any): number {
  const num = (x: any) => typeof x === "number" || typeof x === "boolean";
  if (num(a) && num(b)) return Number(a) < Number(b) ? -1 : Number(a) > Number(b) ? 1 : 0;
  if (typeof a === "string" && typeof b === "string") {
    const x = cps(a), y = cps(b);
    for (let i = 0; i < Math.min(x.length, y.length); i++) if (x[i] !== y[i]) return x[i] < y[i] ? -1 : 1;
    return x.length - y.length < 0 ? -1 : x.length > y.length ? 1 : 0;
  }
  if (Array.isArray(a) && Array.isArray(b)) {
    for (let i = 0; i < Math.min(a.length, b.length); i++) {
      if (!eq(a[i], b[i])) return cmp(a[i], b[i]);
    }
    return a.length < b.length ? -1 : a.length > b.length ? 1 : 0;
  }
  throw new TypeError(`'<' not supported between ${pyType(a)} and ${pyType(b)}`);
}
export const lt = (a: any, b: any) => cmp(a, b) < 0;
export const le = (a: any, b: any) => cmp(a, b) <= 0;
export const gt = (a: any, b: any) => cmp(a, b) > 0;
export const ge = (a: any, b: any) => cmp(a, b) >= 0;

export function contains(c: any, x: any): boolean {
  if (typeof c === "string") {
    if (typeof x !== "string") throw new TypeError("'in <string>' requires string as left operand");
    return c.includes(x);
  }
  if (Array.isArray(c)) return c.some((y) => eq(x, y));
  if (c !== null && typeof c === "object") return typeof x === "string" && Object.prototype.hasOwnProperty.call(c, x);
  throw new TypeError(`argument of type '${pyType(c)}' is not iterable`);
}

export function repr(v: any): string {
  if (v === null || v === undefined) return "None";
  if (typeof v === "boolean") return v ? "True" : "False";
  if (typeof v === "number") return String(v);
  if (typeof v === "string") {
    const q = v.includes("'") && !v.includes('"') ? '"' : "'";
    const body = v.replace(/\\/g, "\\\\").replace(/\n/g, "\\n").replace(/\r/g, "\\r").replace(/\t/g, "\\t");
    return q + (q === "'" ? body.replace(/'/g, "\\'") : body) + q;
  }
  if (Array.isArray(v)) return "[" + v.map(repr).join(", ") + "]";
  if (v instanceof Uint8Array) return "b" + repr(String.fromCharCode(...v));
  return "{" + Object.entries(v).map(([k, x]) => `${repr(k)}: ${repr(x)}`).join(", ") + "}";
}

export function str(v: any): string {                        // Python str()
  return typeof v === "string" ? v : repr(v);
}

export function len(x: any): number {
  if (typeof x === "string") return Array.from(x).length;     // code points, as Python
  if (Array.isArray(x) || x instanceof Uint8Array) return x.length;
  if (x !== null && typeof x === "object") return Object.keys(x).length;
  throw new TypeError(`object of type '${pyType(x)}' has no len()`);
}

// ---- Python meaning: arithmetic -------------------------------------------------------------------
// An int result stays in the safe range (R80). A JavaScript number cannot tell an int from a float, so two whole numbers in the
// range are taken as ints and computed exactly, as Python does; the result of magnitude above 2**53 - 1 fails with kind `value`.
const LIM = 2n ** 53n - 1n;                    // R88: the safe range is a magnitude of at most 2**53 - 1
const isInt = (a: any, b: any): boolean =>
  typeof a === "number" && typeof b === "number" && Number.isInteger(a) && Number.isInteger(b) &&
  Math.abs(a) <= 2 ** 53 - 1 && Math.abs(b) <= 2 ** 53 - 1;
function exact(r: bigint): number {
  if (r > LIM || r < -LIM) throw new PyValueError(`${r} is beyond 2**53 - 1`);
  return Number(r);
}
const fin = (r: number): number => {                       // R85.7: a float result that is not finite fails
  if (!Number.isFinite(r)) throw new PyValueError(`the result ${r} is not finite`);
  return r;
};
export function div(a: number, b: number): number {         // R85.7: a float
  if (b === 0) throw new PyValueError("division by zero");
  return fin(a / b);
}
export function sqrt(x: number): number {
  if (x < 0) throw new PyValueError(`sqrt of a negative number: ${x}`);
  return fin(Math.sqrt(x));
}
export function add(a: any, b: any): any {
  if (Array.isArray(a) && Array.isArray(b)) return a.concat(b);
  if (typeof a === "string" && typeof b === "string") return a + b;
  if (isInt(a, b)) return exact(BigInt(a) + BigInt(b));
  if (typeof a === "number" && typeof b === "number") return fin(a + b);
  throw new TypeError(`unsupported operand type(s) for +: '${pyType(a)}' and '${pyType(b)}'`);
}
// R98 F5: the typed forms. The generator picks one from the declared types of the operands, never from the value. The int form
// takes a whole number in the safe range and gives an exact result in the range; the float form is plain float arithmetic.
function whole(a: any): bigint {
  if (typeof a !== "number" || !Number.isInteger(a) || Math.abs(a) > 2 ** 53 - 1) throw new PyValueError(`${a} is not an int in the range 2**53 - 1`);
  return BigInt(a);
}
/** R98 F4: each int argument of a tool, and each item of a list[int] argument, is a magnitude of at most 2**53 - 1. `spec` is [index, form]. */
export function checkArgs(kw: any[], spec: [number, string][]): void {
  for (const [i, form] of spec) {
    const v = kw[i];
    for (const x of form === "list[int]" && Array.isArray(v) ? v : form === "int" ? [v] : []) {
      if (typeof x === "number" && Number.isInteger(x) && Math.abs(x) > 2 ** 53 - 1) throw new PyValueError(`argument ${i + 1}: ${x} is beyond 2**53 - 1`);
    }
  }
}
export const iadd = (a: number, b: number): number => exact(whole(a) + whole(b));
export const iminus = (a: number, b: number): number => exact(whole(a) - whole(b));
export const imul = (a: number, b: number): number => exact(whole(a) * whole(b));
export const isum = (xs: number[]): number => exact(xs.reduce((s, x) => s + whole(x), 0n));
export const fadd = (a: number, b: number): number => fin(a + b);
export const fminus = (a: number, b: number): number => fin(a - b);
export const fmul = (a: number, b: number): number => fin(a * b);
export const fsum = (xs: number[]): number => fin(xs.reduce((s, x) => s + x, 0));
export function minus(a: number, b: number): number {
  return isInt(a, b) ? exact(BigInt(a) - BigInt(b)) : fin(a - b);
}
export function mul(a: any, b: any): any {
  if (isInt(a, b)) return exact(BigInt(a) * BigInt(b));
  if (typeof a === "number" && typeof b === "number") return fin(a * b);
  const [s, n] = typeof b === "number" ? [a, b] : [b, a];
  if (typeof n === "number" && typeof s === "string") return n > 0 ? s.repeat(n) : "";
  if (typeof n === "number" && Array.isArray(s)) return Array.from({ length: Math.max(0, n) }, () => s).flat();
  throw new TypeError(`unsupported operand type(s) for *: '${pyType(a)}' and '${pyType(b)}'`);
}
export function floordiv(a: number, b: number): number {      // rounds toward minus infinity
  if (b === 0) throw new PyValueError("integer division or modulo by zero");
  if (isInt(a, b)) {
    const x = BigInt(a), y = BigInt(b);
    const q = x / y;
    return exact(x % y !== 0n && (x < 0n) !== (y < 0n) ? q - 1n : q);
  }
  return fin(Math.floor(a / b));
}
export function mod(a: number, b: number): number {           // the sign follows the divisor
  if (b === 0) throw new PyValueError("integer division or modulo by zero");
  if (isInt(a, b)) {
    const y = BigInt(b);
    const r = BigInt(a) % y;
    return exact(r !== 0n && (r < 0n) !== (y < 0n) ? r + y : r);
  }
  return fin(a - b * Math.floor(a / b));
}
export function sub(c: any, i: any): any {                    // c[i]
  if (Array.isArray(c) || typeof c === "string") {
    const items = typeof c === "string" ? Array.from(c) : c;
    const k = i < 0 ? items.length + i : i;
    if (!Number.isInteger(k) || k < 0 || k >= items.length) throw new PyIndexError(`${pyType(c)} index out of range`);
    return items[k];
  }
  if (c !== null && typeof c === "object" && !(c instanceof Uint8Array)) {
    if (!Object.prototype.hasOwnProperty.call(c, i)) throw new RangeError(`KeyError: ${repr(i)}`);
    return c[i];
  }
  throw new TypeError(`'${pyType(c)}' object is not subscriptable`);
}

// ---- built-ins of the subset ----------------------------------------------------------------------
export function coalesce(a: any, b: any): any {
  return a !== null && a !== undefined ? a : b;
}

export function unique(xs: any[]): any[] {
  const out: any[] = [];
  for (const x of xs) if (!out.some((y) => eq(x, y))) out.push(x);
  return out;
}

export function sort_by(xs: any[], field: string, reverse = false): any[] {
  // Array.prototype.sort is stable. With reverse, equal items keep their order, as Python's sorted(reverse=True).
  return [...xs].sort((a, b) => (reverse ? -cmp(a[field], b[field]) : cmp(a[field], b[field])));
}

export function sorted(xs: any[], reverse = false): any[] {
  return [...xs].sort((a, b) => (reverse ? -cmp(a, b) : cmp(a, b)));
}

export function ints(text: string): number[] {
  const runs = text.match(/[0-9]+/g) ?? [];
  if (runs.some((r) => r.length > 15)) throw new ToolFail("value", "a run of more than 15 digits");
  return runs.map((r) => parseInt(r, 10));
}

export function pad(n: any, width: number): string {          // str(n).zfill(width)
  const s = str(n);
  if (s.length >= width) return s;
  const sign = s[0] === "+" || s[0] === "-" ? s[0] : "";
  return sign + "0".repeat(width - s.length) + s.slice(sign.length);
}

/** The local date, minus daysAgo, as YYYY-MM-DD. `today` pins the date. */
export function isoDate(daysAgo = 0, today: string | null = null): string {
  const now = new Date();
  const base = today ? new Date(`${today}T00:00:00Z`) : new Date(Date.UTC(now.getFullYear(), now.getMonth(), now.getDate()));
  base.setUTCDate(base.getUTCDate() - daysAgo);
  return base.toISOString().slice(0, 10);
}

export interface Entry { key: string; value: any }
export function entries(d: Record<string, any>): Entry[] {
  return Object.entries(d).map(([key, value]) => ({ key, value }));
}

/** R98 F7, R104, R105: text that a service sent is untrusted. At most 500 code points; each code point of the clean set (spec 3.3.2.1:
 *  controls, line and paragraph separators, surrogates, private use, noncharacters, format characters, fillers) is replaced by U+FFFD.
 *  The cut counts code points, as Python does, not UTF-16 units. The set is a fixed list of ranges, not a Unicode category. */
export function untrustedText(s: string): string {
  return Array.from(s).slice(0, 500).join("").replace(/[\u0000-\u001f\u007f-\u009f\u00ad\u034f\u0600-\u0605\u061c\u06dd\u070f\u0890-\u0891\u08e2\u115f-\u1160\u180e\u200b-\u200f\u2028-\u202e\u2060-\u206f\u3164\ud800-\uf8ff\ufdd0-\ufdef\ufe0f\ufeff\ufff9-\ufffb\ufffe-\uffff\u{110bd}\u{110cd}\u{13430}-\u{1343f}\u{1bca0}-\u{1bca3}\u{1d173}-\u{1d17a}\u{1fffe}-\u{1ffff}\u{2fffe}-\u{2ffff}\u{3fffe}-\u{3ffff}\u{4fffe}-\u{4ffff}\u{5fffe}-\u{5ffff}\u{6fffe}-\u{6ffff}\u{7fffe}-\u{7ffff}\u{8fffe}-\u{8ffff}\u{9fffe}-\u{9ffff}\u{afffe}-\u{affff}\u{bfffe}-\u{bffff}\u{cfffe}-\u{cffff}\u{dfffe}-\u{dffff}\u{e0001}\u{e0020}-\u{e007f}\u{efffe}-\u{10ffff}]/gu, "\ufffd");
}

export function json_int(v: any): number | null {      // R85.6
  return typeof v === "number" && Number.isInteger(v) && Math.abs(v) <= 2 ** 53 - 1 ? v : null;
}

export function enumerate(xs: any[]): [number, any][] {
  return xs.map((x, i) => [i, x]);
}
export function zip(...xs: any[][]): any[][] {
  const n = Math.min(...xs.map((x) => x.length));
  return Array.from({ length: n }, (_, i) => xs.map((x) => x[i]));
}
export function range(a: number, b?: number, step = 1): number[] {
  const [lo, hi] = b === undefined ? [0, a] : [a, b];
  const out: number[] = [];
  for (let i = lo; step > 0 ? i < hi : i > hi; i += step) out.push(i);
  return out;
}
export function min(...xs: any[]): any {
  const items = xs.length === 1 && Array.isArray(xs[0]) ? xs[0] : xs;
  if (items.length === 0) throw new RangeError("min() arg is an empty sequence");
  return items.reduce((a: any, b: any) => (cmp(b, a) < 0 ? b : a));
}
export function max(...xs: any[]): any {
  const items = xs.length === 1 && Array.isArray(xs[0]) ? xs[0] : xs;
  if (items.length === 0) throw new RangeError("max() arg is an empty sequence");
  return items.reduce((a: any, b: any) => (cmp(b, a) > 0 ? b : a));
}
export function sum(xs: number[]): number {
  if (xs.every((x) => isInt(x, 0))) return exact(xs.reduce((a, b) => a + BigInt(b), 0n));
  return fin(xs.reduce((a, b) => a + b, 0));
}
export const any = (xs: any[]): boolean => xs.some(T);
export const all = (xs: any[]): boolean => xs.every(T);
export const abs = (x: number): number => Math.abs(x);
export function round(x: number, digits?: number): number {  // half to even, as Python
  const f = 10 ** (digits ?? 0);
  const y = x * f, r = Math.round(y);
  const v = Math.abs(y % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r;
  return v / f;
}
export function int(x: any): number {
  if (typeof x === "boolean") return x ? 1 : 0;
  if (typeof x === "number") return Math.trunc(x);
  if (typeof x === "string" && /^\s*[+-]?[0-9]+\s*$/.test(x)) return parseInt(x, 10);
  throw new RangeError(`invalid literal for int(): ${repr(x)}`);
}
export const float = (x: any): number => (typeof x === "string" ? Number(x) : Number(x));
export const bool = (x: any): boolean => T(x);
export const list = (xs: any): any[] => (typeof xs === "string" ? Array.from(xs) : Array.from(xs));

// str methods. Whitespace is Python's set, not JavaScript's.
const WS = "\\t\\n\\v\\f\\r\\x1c-\\x20\\x85\\xa0\\u1680\\u2000-\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000";
const WS_RUN = new RegExp(`[${WS}]+`);
const isWs = (c: number): boolean => (c >= 9 && c <= 13) || (c >= 0x1c && c <= 0x20) || c === 0x85 || c === 0xa0 || c === 0x1680 || (c >= 0x2000 && c <= 0x200a)
  || c === 0x2028 || c === 0x2029 || c === 0x202f || c === 0x205f || c === 0x3000;     // the set of WS above
/** Python str.strip. By index steps, not by an end-anchored regex: that is quadratic on a long run of white space (rule 3.3.2.3). */
export const strip = (s: string): string => {
  let a = 0, b = s.length;
  while (a < b && isWs(s.charCodeAt(a))) a++;
  while (b > a && isWs(s.charCodeAt(b - 1))) b--;
  return s.slice(a, b);
};
export const lower = (s: string): string => s.toLowerCase();
export const startswith = (s: string, p: string): boolean => s.startsWith(p);
export const endswith = (s: string, p: string): boolean => s.endsWith(p);
export function split(s: string, sep?: string | null): string[] {
  if (sep === undefined || sep === null) return strip(s) === "" ? [] : strip(s).split(WS_RUN);
  if (sep === "") throw new PyValueError("empty separator");
  return s.split(sep);
}
export const join = (sep: string, xs: string[]): string => xs.join(sep);

export function part(data: Uint8Array, filename: string | null = null, content_type: string | null = null): Part {
  return { data, filename, content_type };
}

/** urllib.parse.quote(str(v), safe=""): keeps A-Z a-z 0-9 _ . - ~ and encodes everything else as UTF-8 percent bytes. */
export function q(v: any): string {
  return encodeURIComponent(str(v)).replace(/[!'()*]/g, (c) => "%" + c.charCodeAt(0).toString(16).toUpperCase());
}

export function toJson(v: any): any {
  if (Array.isArray(v)) return v.map(toJson);
  if (v instanceof Uint8Array || v === null || typeof v !== "object") return v === undefined ? null : v;
  return Object.fromEntries(Object.entries(v).map(([k, x]) => [k, toJson(x)]));
}

// ---- records and decoding -------------------------------------------------------------------------
export type Schema =
  | { k: "str" | "int" | "float" | "bool" | "bytes" | "json" }
  | { k: "list" | "dict" | "opt"; of: Schema }
  | { k: "lit"; of: unknown[] }
  | { k: "rec"; rec: () => RecDef };
export interface FieldDef { name: string; schema: Schema; req: boolean; def?: unknown }
export interface RecDef { name: string; fields: FieldDef[] }

const clone = (v: any): any => (v === undefined ? null : JSON.parse(JSON.stringify(v)));

const records = new WeakSet<object>();      // what mkRec made: a record is a plain object, and a request body must tell it from a dict

/** The request body: as toJson, but a record field whose value is null is not sent (R85.4). A dict keeps its null values. */
export function toBody(v: any): any {
  if (Array.isArray(v)) return v.map(toBody);
  if (typeof v === "number") {                                           // R98 F8: a number that JSON cannot carry
    if (!Number.isFinite(v)) throw new PyValueError(`the request holds ${v}, which is not finite`);
    if (Number.isInteger(v) && Math.abs(v) > 2 ** 53 - 1) throw new PyValueError(`the request holds ${v}, a whole number beyond 2**53 - 1`);
  }
  if (v instanceof Uint8Array || v === null || typeof v !== "object") return v === undefined ? null : v;
  const isRec = records.has(v);
  return Object.fromEntries(Object.entries(v).filter(([, x]) => !(isRec && (x === null || x === undefined))).map(([k, x]) => [k, toBody(x)]));
}

/** A record: every declared field, defaults applied. A missing required field is a TypeError, as in Python. */
export function mkRec(def: RecDef, kw: Record<string, any>): any {
  const out: Record<string, any> = {};
  for (const f of def.fields) {
    if (has(kw, f.name)) put(out, f.name, kw[f.name]);
    else if (f.req) throw new TypeError(`${def.name}: field '${f.name}' is required`);
    else put(out, f.name, clone(f.def));
  }
  const extra = Object.keys(kw).filter((k) => !def.fields.some((f) => f.name === k));
  if (extra.length) throw new TypeError(`${def.name}: unknown fields ${repr(extra.sort())}`);
  records.add(out);
  return out;
}

/** Check the shape of a decoded reply once, at the op boundary. A mismatch is kind `protocol`. */
export function decode(s: Schema, v: any, where = "reply"): any {
  const bad = (why: string): never => {
    throw new ToolFail("protocol", untrustedText(`${where}: ${why}`));
  };
  switch (s.k) {
    case "json":
      return v;
    case "opt":
      return v === null || v === undefined ? null : decode(s.of, v, where);
    case "list":
      if (!Array.isArray(v)) bad(`expected a list, got ${pyType(v)}`);
      return v.map((x: any) => decode(s.of, x, `${where}[]`));
    case "dict":
      if (v === null || typeof v !== "object" || Array.isArray(v) || v instanceof Uint8Array) bad(`expected an object, got ${pyType(v)}`);
      return Object.fromEntries(Object.entries(v).map(([k, x]) => [k, decode(s.of, x, `${where}.${k}`)]));
    case "lit":
      if (!s.of.some((x) => x === v)) bad(`${repr(v)} is not one of ${repr(s.of)}`);
      return v;
    case "rec": {
      const rec = s.rec();
      if (v === null || typeof v !== "object" || Array.isArray(v) || v instanceof Uint8Array) {
        bad(`expected an object for ${rec.name}, got ${pyType(v)}`);
      }
      const kw: Record<string, any> = {};
      for (const f of rec.fields) {
        if (has(v, f.name)) put(kw, f.name, decode(f.schema, v[f.name], `${where}.${f.name}`));
        else if (f.req) bad(`${rec.name}.${f.name} is missing`);
      }
      return mkRec(rec, kw);
    }
    case "int":
      if (typeof v === "boolean") bad("expected int, got bool");
      if (typeof v !== "number") bad(`expected int, got ${pyType(v)}`);
      if (!Number.isInteger(v)) bad(`expected a whole number, got ${v}`);       // R72
      if (Math.abs(v) > 2 ** 53 - 1) bad(`${v} is beyond 2**53 - 1`);       // R88
      return v;
    case "float":
      if (typeof v !== "number") bad(`expected float, got ${pyType(v)}`);
      return v;
    case "bool":
      if (typeof v !== "boolean") bad(`expected bool, got ${pyType(v)}`);
      return v;
    case "str":
      if (typeof v !== "string") bad(`expected str, got ${pyType(v)}`);
      return v;
    case "bytes":
      if (!(v instanceof Uint8Array)) bad(`expected bytes, got ${pyType(v)}`);
      return v;
  }
}

// ---- attempt, stores -----------------------------------------------------------------------------
export interface Res { ok: boolean; failed: boolean; value: any; kind: string | null; message: string | null; status: number | null }

export async function attempt(thunk: () => Promise<any>): Promise<Res> {
  try {
    return { ok: true, failed: false, value: await thunk(), kind: null, message: null, status: null };
  } catch (e) {
    if (e instanceof ToolFail) return { ok: false, failed: true, value: null, kind: e.kind, message: e.message, status: e.status };
    throw e;
  }
}

/** What a tool file says about one store. */
export class StoreDecl {
  isList: boolean;
  constructor(public name: string, public schema: Schema, public def: unknown, public per: string | null,
              public bestEffort: boolean = false) {
    this.isList = schema.k === "list";
  }
}

export class Bound {
  constructor(private decl: StoreDecl, private binding: StoreBinding | null | undefined, private note?: (text: string) => void) {}

  private async run<T>(fn: (b: StoreBinding) => T | Promise<T>): Promise<T> {
    if (!this.binding) throw new ToolFail("store", `no store binding was given for ${repr(this.decl.name)}`);
    try {
      return await fn(this.binding);
    } catch (e) {
      if (e instanceof ToolFail) throw e;
      if (e instanceof StoreError) throw new ToolFail(e.tooldefKind, untrustedText(`${this.decl.name}: ${e.message}`));
      throw e;
    }
  }
  async get(): Promise<any> {
    const raw = await this.run((b) => b.get(this.decl.name, this.decl.per, this.decl.isList));
    return raw === null || raw === undefined ? clone(this.decl.def) : decode(this.decl.schema, raw, this.decl.name);
  }
  async set(value: any): Promise<void> {
    await this.run((b) => b.set(this.decl.name, this.decl.per, toJson(value), this.decl.isList));
  }
  async append(item: any): Promise<void> {
    try {
      await this.run((b) => b.append(this.decl.name, this.decl.per, toJson(item)));
    } catch (e) {
      if (!(e instanceof ToolFail) || !this.decl.bestEffort) throw e;      // best_effort covers append only: set and get always fail
      this.note?.(`${this.decl.name}: append failed (${e.kind}), the tool continues: ${e.message}`);
    }
  }
}

// ---- context -------------------------------------------------------------------------------------
/** What an adapter's failure becomes (R95, spec 8.4.4): a declared kind stays; an undeclared kind and any other exception are `adapter`. */
const isTrim = (c: number): boolean => (c >= 9 && c <= 13) || c === 32;       // U+0009 to U+000D and U+0020 (R107)
const firstLine = (t: unknown): string => {          // trim by index, never by an end-anchored regex: that is quadratic on a long run of white space
  const s = String(t ?? "");
  let a = 0, b = s.length;
  while (a < b && isTrim(s.charCodeAt(a))) a++;
  while (b > a && isTrim(s.charCodeAt(b - 1))) b--;
  const line = s.slice(a, b), nl = line.indexOf("\n");
  return Array.from(nl < 0 ? line : line.slice(0, nl)).slice(0, 200).join("");     // 200 code points, not UTF-16 units (3.3.2.2)
};
export function adapterFail(name: string, declared: string[], e: unknown): ToolFail {
  if (e instanceof ToolFail) {
    return declared.includes(e.kind) ? e
      : new ToolFail("adapter", untrustedText(`adapter ${name} failed with the undeclared kind '${e.kind}': ${firstLine(e.message)}`));
  }
  return new ToolFail("adapter", untrustedText(`adapter ${name} failed: ${firstLine(e instanceof Error ? e.message : e)}`));
}

export type AdapterSpec = Record<string, [string[], boolean]>;      // adapter name -> [declared error kinds, is a scope]

export class Ctx {
  flags: Flag[] = [];
  notes: string[] = [];
  settings: Record<string, unknown>;
  clock: () => number;
  sleep: (s: number) => void | Promise<void>;
  stores: StoreBinding | null | undefined;
  today: string | null;

  constructor(public svc: Svc, public adapters: any, opts: RunOptions, public errors: Record<number, string>, public timeout: number,
              public errorText: string | null = null, public adapterSpec: AdapterSpec = {}) {
    this.settings = opts.settings ?? {};
    this.clock = opts.clock ?? (() => performance.now() / 1000);
    this.sleep = opts.sleep ?? ((s) => new Promise<void>((r) => setTimeout(r, s * 1000)));
    this.stores = opts.stores;
    this.today = opts.today ?? null;
  }

  /** The call of one adapter, guarded (R95). A scope adapter gives back its release function, guarded as a scope: a failure after a body
   * that gave a result is kept as a flag, and dropped after a body that failed (rule 9.2.4). */
  adapter(name: string): (...a: any[]) => Promise<any> {
    const [declared, scope] = this.adapterSpec[name] ?? [[], false];
    return async (...a: any[]) => {
      let out: any;
      try {
        out = await this.adapters[name](...a);
      } catch (e) {
        throw adapterFail(name, declared, e);
      }
      if (!scope) return out;
      return async (failed: boolean) => {
        try {
          await out(failed);
        } catch (e) {
          if (!failed) {
            const f = adapterFail(name, declared, e);
            this.flag(f.kind, f.message);
          }
        }
      };
    };
  }

  iso_date(daysAgo = 0): string {
    return isoDate(daysAgo, this.today);
  }

  flag(kind: string, message: string): void {
    this.flags.push({ kind, message });
  }
  note(text: string): void {
    this.notes.push(text);
  }
  store(decl: StoreDecl): Bound {
    return new Bound(decl, this.stores, (t) => this.note(t));
  }
  setting(name: string, dflt: unknown): any {
    return has(this.settings, name) ? this.settings[name] : dflt;
  }

  async *every(interval: number, timeout: number): AsyncGenerator<{ elapsed: number }> {
    const start = this.clock();
    for (;;) {
      const elapsed = Math.trunc(this.clock() - start);
      yield { elapsed };
      if (elapsed >= timeout) return;
      await this.sleep(interval);
    }
  }

  async op(method: string, base: string, path: string, returns: Schema, o: {
    query?: any; json?: any; multipart?: any; headers?: any; timeout?: number | null;
    unwrap?: string | string[] | null; unwrap_optional?: boolean; stream?: string | null; done?: unknown;
  } = {}): Promise<any> {
    const req: Request = {
      method, base, path, query: o.query ?? null, json: toBody(o.json ?? null), multipart: o.multipart ?? null,
      headers: o.headers ?? null, timeout: o.timeout || this.timeout, stream: o.stream ?? null,
    };
    let reply: Reply;
    try {
      reply = await this.svc.request(req);
    } catch (e: any) {
      if (e && (e.name === "TimeoutError" || e.name === "AbortError")) throw new ToolFail("timeout", untrustedText(String(e.message ?? e)));
      throw new ToolFail("unreachable", untrustedText(String(e?.message ?? e)));
    }
    let body: any = reply.body;
    if (!(reply.status >= 200 && reply.status < 300)) {
      const text = this.errorText !== null && body !== null && typeof body === "object" && !Array.isArray(body) ? body[this.errorText] : null;   // R85.1
      throw new ToolFail(this.errors[reply.status] ?? "http", typeof text === "string" ? untrustedText(text) : `${method} ${path}: HTTP ${reply.status}`, reply.status);
    }
    if (o.stream) return this.events(body, returns, o.done, o.stream);
    if (returns.k === "bytes") return body;
    if (o.unwrap !== undefined && o.unwrap !== null) {
      const keys = typeof o.unwrap === "string" ? [o.unwrap] : o.unwrap;
      const hit = keys.find((k) => body !== null && typeof body === "object" && !Array.isArray(body) && has(body, k));
      if (hit !== undefined) body = body[hit];
      else if (!o.unwrap_optional) throw new ToolFail("protocol", untrustedText(`${path}: none of ${repr(keys)} in the reply`));
    }
    return decode(returns, body, path);
  }

  private async *events(events: any, item: Schema, done: unknown, stream: string): AsyncGenerator<any> {
    for await (const ev of events) {
      if (stream !== "ndjson" && eq(ev, done ?? "[DONE]")) return;      // R85.3: an ndjson stream ends when the body ends
      yield decode(item, ev, "event");
    }
  }
}
