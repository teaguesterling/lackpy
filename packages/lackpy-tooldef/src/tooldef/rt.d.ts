export declare class ToolFail extends Error {
    kind: string;
    status: number | null;
    constructor(kind: string, message?: string, status?: number | null);
}
/** Thrown by a store binding. `tooldefKind` becomes the kind of the ToolFail (store, locked, conflict, offline). */
export declare class StoreError extends Error {
    tooldefKind: string;
    constructor(kind: string, message?: string);
}
/** The analogue of Python's IndexError: run() turns it into a ToolFail of kind `index`. attempt() does not catch it. */
export declare class PyIndexError extends Error {
}
/** The analogue of Python's ZeroDivisionError (R79) and of a result out of range (R80): run() turns it into a ToolFail of kind `value`. */
export declare class PyValueError extends Error {
}
export interface Part {
    data: Uint8Array;
    filename: string | null;
    content_type: string | null;
}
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
export interface Reply {
    status: number;
    body: unknown;
}
/** One call. Reject with a TimeoutError or AbortError for a timeout; any other rejection means unreachable. */
export interface Svc {
    request(req: Request): Promise<Reply>;
}
export interface Flag {
    kind: string;
    message: string;
}
export interface Outcome<T> {
    value: T;
    json: unknown;
    flags: Flag[];
    notes: string[];
}
export type Release = (failed: boolean) => void | Promise<void>;
export interface StoreBinding {
    get(name: string, per: string | null, isList: boolean): unknown | Promise<unknown>;
    set(name: string, per: string | null, value: unknown, isList: boolean): void | Promise<void>;
    append(name: string, per: string | null, item: unknown): void | Promise<void>;
}
export interface RunOptions {
    settings?: Record<string, unknown>;
    clock?: () => number;
    sleep?: (seconds: number) => void | Promise<void>;
    stores?: StoreBinding | null;
    today?: string;
}
export declare function pyType(v: unknown): string;
export declare function eq(a: any, b: any): boolean;
export declare function T(v: any): boolean;
/** Python order: numbers by value, strings and lists by code point, anything else is a TypeError. */
export declare function cmp(a: any, b: any): number;
export declare const lt: (a: any, b: any) => boolean;
export declare const le: (a: any, b: any) => boolean;
export declare const gt: (a: any, b: any) => boolean;
export declare const ge: (a: any, b: any) => boolean;
export declare function contains(c: any, x: any): boolean;
export declare function repr(v: any): string;
export declare function str(v: any): string;
export declare function len(x: any): number;
export declare function div(a: number, b: number): number;
export declare function sqrt(x: number): number;
export declare function add(a: any, b: any): any;
/** R98 F4: each int argument of a tool, and each item of a list[int] argument, is a magnitude of at most 2**53 - 1. `spec` is [index, form]. */
export declare function checkArgs(kw: any[], spec: [number, string][]): void;
export declare const iadd: (a: number, b: number) => number;
export declare const iminus: (a: number, b: number) => number;
export declare const imul: (a: number, b: number) => number;
export declare const isum: (xs: number[]) => number;
export declare const fadd: (a: number, b: number) => number;
export declare const fminus: (a: number, b: number) => number;
export declare const fmul: (a: number, b: number) => number;
export declare const fsum: (xs: number[]) => number;
export declare function minus(a: number, b: number): number;
export declare function mul(a: any, b: any): any;
export declare function floordiv(a: number, b: number): number;
export declare function mod(a: number, b: number): number;
export declare function sub(c: any, i: any): any;
export declare function coalesce(a: any, b: any): any;
export declare function unique(xs: any[]): any[];
export declare function sort_by(xs: any[], field: string, reverse?: boolean): any[];
export declare function sorted(xs: any[], reverse?: boolean): any[];
export declare function ints(text: string): number[];
export declare function pad(n: any, width: number): string;
/** The local date, minus daysAgo, as YYYY-MM-DD. `today` pins the date. */
export declare function isoDate(daysAgo?: number, today?: string | null): string;
export interface Entry {
    key: string;
    value: any;
}
export declare function entries(d: Record<string, any>): Entry[];
/** R98 F7, R104, R105: text that a service sent is untrusted. At most 500 code points; each code point of the clean set (spec 3.3.2.1:
 *  controls, line and paragraph separators, surrogates, private use, noncharacters, format characters, fillers) is replaced by U+FFFD.
 *  The cut counts code points, as Python does, not UTF-16 units. The set is a fixed list of ranges, not a Unicode category. */
export declare function untrustedText(s: string): string;
export declare function json_int(v: any): number | null;
export declare function enumerate(xs: any[]): [number, any][];
export declare function zip(...xs: any[][]): any[][];
export declare function range(a: number, b?: number, step?: number): number[];
export declare function min(...xs: any[]): any;
export declare function max(...xs: any[]): any;
export declare function sum(xs: number[]): number;
export declare const any: (xs: any[]) => boolean;
export declare const all: (xs: any[]) => boolean;
export declare const abs: (x: number) => number;
export declare function round(x: number, digits?: number): number;
export declare function int(x: any): number;
export declare const float: (x: any) => number;
export declare const bool: (x: any) => boolean;
export declare const list: (xs: any) => any[];
/** Python str.strip. By index steps, not by an end-anchored regex: that is quadratic on a long run of white space (rule 3.3.2.3). */
export declare const strip: (s: string) => string;
export declare const lower: (s: string) => string;
export declare const startswith: (s: string, p: string) => boolean;
export declare const endswith: (s: string, p: string) => boolean;
export declare function split(s: string, sep?: string | null): string[];
export declare const join: (sep: string, xs: string[]) => string;
export declare function part(data: Uint8Array, filename?: string | null, content_type?: string | null): Part;
/** urllib.parse.quote(str(v), safe=""): keeps A-Z a-z 0-9 _ . - ~ and encodes everything else as UTF-8 percent bytes. */
export declare function q(v: any): string;
export declare function toJson(v: any): any;
export type Schema = {
    k: "str" | "int" | "float" | "bool" | "bytes" | "json";
} | {
    k: "list" | "dict" | "opt";
    of: Schema;
} | {
    k: "lit";
    of: unknown[];
} | {
    k: "rec";
    rec: () => RecDef;
};
export interface FieldDef {
    name: string;
    schema: Schema;
    req: boolean;
    def?: unknown;
}
export interface RecDef {
    name: string;
    fields: FieldDef[];
}
/** The request body: as toJson, but a record field whose value is null is not sent (R85.4). A dict keeps its null values. */
export declare function toBody(v: any): any;
/** A record: every declared field, defaults applied. A missing required field is a TypeError, as in Python. */
export declare function mkRec(def: RecDef, kw: Record<string, any>): any;
/** Check the shape of a decoded reply once, at the op boundary. A mismatch is kind `protocol`. */
export declare function decode(s: Schema, v: any, where?: string): any;
export interface Res {
    ok: boolean;
    failed: boolean;
    value: any;
    kind: string | null;
    message: string | null;
    status: number | null;
}
export declare function attempt(thunk: () => Promise<any>): Promise<Res>;
/** What a tool file says about one store. */
export declare class StoreDecl {
    name: string;
    schema: Schema;
    def: unknown;
    per: string | null;
    bestEffort: boolean;
    isList: boolean;
    constructor(name: string, schema: Schema, def: unknown, per: string | null, bestEffort?: boolean);
}
export declare class Bound {
    private decl;
    private binding;
    private note?;
    constructor(decl: StoreDecl, binding: StoreBinding | null | undefined, note?: ((text: string) => void) | undefined);
    private run;
    get(): Promise<any>;
    set(value: any): Promise<void>;
    append(item: any): Promise<void>;
}
export declare function adapterFail(name: string, declared: string[], e: unknown): ToolFail;
export type AdapterSpec = Record<string, [string[], boolean]>;
export declare class Ctx {
    svc: Svc;
    adapters: any;
    errors: Record<number, string>;
    timeout: number;
    errorText: string | null;
    adapterSpec: AdapterSpec;
    flags: Flag[];
    notes: string[];
    settings: Record<string, unknown>;
    clock: () => number;
    sleep: (s: number) => void | Promise<void>;
    stores: StoreBinding | null | undefined;
    today: string | null;
    constructor(svc: Svc, adapters: any, opts: RunOptions, errors: Record<number, string>, timeout: number, errorText?: string | null, adapterSpec?: AdapterSpec);
    /** The call of one adapter, guarded (R95). A scope adapter gives back its release function, guarded as a scope: a failure after a body
     * that gave a result is kept as a flag, and dropped after a body that failed (rule 9.2.4). */
    adapter(name: string): (...a: any[]) => Promise<any>;
    iso_date(daysAgo?: number): string;
    flag(kind: string, message: string): void;
    note(text: string): void;
    store(decl: StoreDecl): Bound;
    setting(name: string, dflt: unknown): any;
    every(interval: number, timeout: number): AsyncGenerator<{
        elapsed: number;
    }>;
    op(method: string, base: string, path: string, returns: Schema, o?: {
        query?: any;
        json?: any;
        multipart?: any;
        headers?: any;
        timeout?: number | null;
        unwrap?: string | string[] | null;
        unwrap_optional?: boolean;
        stream?: string | null;
        done?: unknown;
    }): Promise<any>;
    private events;
}
