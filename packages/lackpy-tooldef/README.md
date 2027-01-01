# lackpy-tooldef

## Status

**Alpha (`0.1.0a1`).** The language can change between releases, and a change can break a tool file. What is built: the parse and
check front end, the IR, `describe`, and three targets: Python (standard library only), TypeScript (no dependency) and shell
(bash 3.2 or later, zsh 5.9, with `jq`). Every target replays the recorded examples in `tests/examples/` and must give the recorded
result. What is not built: a regular-expression form, a store kind other than `store(...)`, and a lock that holds across hosts.

`tooldef` is a restricted Python language for defining a tool once. A tool file declares a service, its ops, records and
tools. The front end reads the file with `ast`, never imports or runs it, and checks it with
[`lackpy-lang`](../lackpy-lang) plus a tooldef tier. It then produces:

| Stage | Module | Output |
|---|---|---|
| a. parse and check | `tooldef.source`, `tooldef.check` | definitions, and diagnostics |
| b. IR | `tooldef.ir` | one JSON-able dict for each tool |
| c. describe | `tooldef.describe` | a tool record: parameters, calls, effect, state, display hints |
| d. generate | `tooldef.gen`, `tooldef.rt` | one runnable Python module for each tool, standard library only |
| d. generate | `tooldef.gen_ts`, `src/tooldef/rt.ts` | one TypeScript module for each tool, and a hand-written runtime, no dependency |
| d. generate | `tooldef.gen_sh`, `src/tooldef/rt.sh` | one shell file for each tool (bash 3.2 or later, zsh 5.9), with `jq` |

`generate()` takes the IR that `build_tool_ir` made in the same process. It checks every name it writes, and refuses a body that binds a name the generated module uses or has an annotation without a value, but it does not check bodies otherwise, so an IR from an untrusted source is out of scope.

## What a tool file can say

- **Display hints.** A record field may carry `H(label="...", unit="...")` inside `Annotated`. A tool may carry
  `columns=[...]`, a list of fields of its returned record. A surface may ignore every hint. `describe` emits them under `display`.
- **Settings (R94).** `class X(Settings)` with fields `Annotated[T, S("name", env="NAME")] = literal`; a tool, helper or scope
  takes one as a parameter of that class. `setting(...)` is withdrawn. The `env` value is a hint that names a source. The language
  has no environment access. A surface that has an environment does a plain lookup. A host that resolves an `env=` hint needs an
  allowlist of the names it may read: tooldef reads no environment, and a hint is only a name that a source file wrote.
- **State.** One kind: `store("name", T, default=..., per=service)`, with `get()`, `set(v)` and, on a list type,
  `append(x)`. `describe` lists each store a tool uses, and the ops it calls.
- **`best_effort=True`** is for a list store only. A failed `append` then becomes a note and the tool continues. A failed
  `set` or `get` always fails. The checker refuses it on a store that is not a list.
- **Json is opaque.** A tool passes a `Json` value on, but it does not read a field of it or index it. To read a field, declare a
  record with the few fields the tool needs.
- **Error kinds.** `unreachable`, `timeout`, `protocol`, `index`, `value`, `store`, `sealed`, `conflict` and `offline` belong to
  the runtime. A service map or an adapter may not use one of them for another meaning; a tool may still raise one with `fail`.
  `locked` is not reserved: a service map may use it as its own name.
- **No regular expressions.** A tool uses the narrow built-ins. A regular-expression form is not in the language yet.

## Stores and bindings

The generated module defines each store, and a binding does the I/O. `run(svc, adapters, stores=binding, ...)` takes it.
`tooldef.files.FileStore(root, per={...})` is the file binding for Python:

- a value store is one JSON file. `set` writes a temp file in the same folder, then renames it;
- a list store is JSON lines. `append` is one write on a file opened for append, and `set` rewrites it through a temp file.

One `set` and one `append` at once on a list store have no promise: the value is never torn, but the `append` can be lost. A tool
that needs both holds the lock scope.

`FileStore.runtime_root()` is the folder for run-time files (`<root>/.run`; no store can use a name that starts with a dot).
`tooldef.files.file_lock(store.runtime_root(), "device")` builds a lock adapter that holds `<runtime_root>/device.lock` with
`flock`. Pass it to `run(adapters=...)` under the adapter's name. The lock holds on one host only.

## Examples

A tool's runs are recorded as data, one JSON file each, in `tests/examples/`. A target replays a file and must give the
recorded result, so every target is held to the same cases. The file holds no Python.

```json
{
 "name": "usage-tie-keeps-first-seen-order",          // the file stem
 "file": "usage", "tool": "usage",                    // the tool file in tests/tools, and the tool in it
 "params": {"limit": 3},                              // arguments; {"$bytes": "text"} is bytes, one byte for each character
 "settings": {"load.timeout": 6},                     // optional: setting values, by setting name (the surface fills the class)
 "today": "2026-01-07",                               // optional: pins iso_date
 "targets": ["python"],                              // optional: the targets the example is for (default: all)
 "clock": "fake",                                     // optional: a clock at 0 that sleep() moves, and nothing else
 "store_before": {"saved-models": ["b"]},             // optional: values by store name
 "no_store": true,                                    // optional: give run() no store binding
 "replies": [{"method": "GET", "path": "/models/running",
              "replies": [{"status": 200, "body": {"running": []}},   // the k-th request to the route gets the k-th reply,
                          {"error": "unreachable"}]}],                //   the last one repeats; "error" is unreachable or timeout.
                                                      // A body that is a list is the events of a stream. No route: 404.
 "adapters": {"is_role": {"by_arg": {"tts": true}, "default": false},   // result by first argument
              "pcm16_windows": {"returns": []},                         // or one result for every call
              "device_lock": {"scope": true}},                          // a scope: its entry and exit go in the log
 "expect": {
   "json": [], "flags": [{"kind": "cut", "message": "..."}], "notes": [],  // the answer, or instead of json:
   "fail": {"kind": "auth", "status": 401, "message": "..."},              // status and message are optional
   "log": [{"method": "GET", "path": "/x", "query": {}, "json": {}}, "lock", "unlock"],  // every request in order
   "store_after": {}, "elapsed": 3                                         // optional
 }
}
```

A request in `log` has `method`, the percent-encoded `path`, and `query` and `json` when the request had them. The
comment text above is for reading only; a real file has no comments. An example for a tool that sorts holds a tie (R25),
and a header-only tool has an example with no replies (R15).

## The direct run

The tool file is also Python. `from tooldef import tool, fn, Record, ...` gives real objects (`tooldef.lang`), and
`tooldef.direct` runs a file with them, as the reference for the other targets (spec 13.6):

```python
from tooldef import direct
mod = direct.load("tests/tools/load.py")        # runs the check first; a file with a diagnostic raises CheckFailed
out = direct.run(mod.load, svc, adapters, stores=binding, settings={}, model="fast", cfg=mod.LoadSettings(wait=6))   # the contract of a generated run()
```

The built-ins and the run time are the functions in `rt.py`, imported, not copied. A construct in a tool file means what it
means in Python, with **two exceptions**: `load` rewrites the f-string path of an op, so each value in it is quoted
(`q()`), as the generated modules quote it (R77); and `load` instruments `+ - * / // %` and `sum` with the checked functions of
`rt.py`, so an int result beyond 2**53 - 1 fails (R80, R87). That never changes a result in range. Nothing else is rewritten. `attempt(f, args)` takes the function, then its
arguments (R75); a scope marks its body with one bare `yield` (R76). `tests/test_examples_direct.py` replays every example
through the direct run.

## Language rules from the second-service fit (R78 to R85)

- **Effect (R78).** A store `get`, `set` or `append` does not raise the computed effect: a store is not a device.
- **Value failures (R79, R80, R85.7).** `//` and `%` by zero, `/` by zero, `sqrt` of a negative number, a float result that
  is not finite, and an int result of `+ - * // %` or `sum` with a magnitude above 2**53 - 1 fail with kind `value`, in every
  target. `attempt` does not catch them, as it does not catch `index`. TypeScript computes whole numbers in the range with
  `BigInt`, so the result is exact as in Python. The checker refuses `//` and `%` with a `float` operand (R98).
- **Int and float forms (R98).** The TypeScript target picks the int form or the float form of `+ - *` and `sum` from the
  declared types of the operands, never from the value. A whole-valued float of 2**52 stays a float. An operand of unknown
  type keeps the form chosen by value. Each target checks each `int` argument of a tool, and each item of a `list[int]`
  argument, against 2**53 - 1 at the call; outside the range fails with kind `value`.
- **The checker (R81).** It refuses a union other than `T | None`, a list or comprehension as the element of a comprehension,
  and a `stream=` value other than `"sse"` and `"ndjson"`. A float is refused in an f-string and as an index. A string in a
  type annotation is refused, except as a constant inside `Literal[...]`; the run time reads annotations without `eval`.
- **Service errors (R85.1).** `service(..., error_text="error")`: an error reply whose body is a JSON object with a string at
  that key has that string as the failure message, cut to 500 code points, with each control character and each bidirectional
  override replaced by U+FFFD (R98). `error_text` is a string literal; the checker refuses any other form.
- **`fail(kind, message, status=)` (R85.2).** Passes a status on; without it a failure has no status (R74). `status` is an
  `int` or `None` (R98).
- **`stream="ndjson"` (R85.3).** Each line of the body is one JSON object; the stream ends with the body. `done=` is for
  `"sse"` only. `tests/tools/chat_stream.py` is an example.
- **A `None` field is not sent (R85.4).** In a request body a record field whose value is `None` is left out; a dict keeps its
  `None` values, and so does a `Json` value (R85.5, which goes into the body unchanged). A number in a request that is not
  finite, or a whole number beyond 2**53 - 1, at any depth, fails with kind `value` before the request is sent (R98).
- **`json_int(v)` (R85.6).** The whole number in the range of R72 inside a `Json` value, or `None`. `entries()` works over
  `dict[str, Json]`.
- **Floats (R85.7).** `/` gives a float and `sqrt(x)` is a built-in. An example compares numbers with a relative tolerance of
  1e-9 (`tests/replay.py: same`); two whole numbers in the range compare exactly (R98). A JavaScript number cannot tell `3` from `3.0`, so a float with a whole value is taken as an
  int in the range of 2**53 - 1. The shell generator refuses a float.

The direct run executes only a tree that the checker passed whole (R90). The checker holds a closed list of top-level forms
(`tooldef/toplevel.py`): imports, `name = service|store|secret|bearer(...)`, `class X(Record)` or `class X(Settings)` (R94), and decorated defs, with
literal and type forms only; it applies to the file and to each sibling. `load` runs the parsed trees the checker saw and reads no
file twice. As a second barrier, the tree runs with no `open`, `eval`, `exec`, `compile`, `getattr` and an `__import__` that serves
only tooldef, typing and the checked siblings.

## Rulings of spec v1.1 (R91 to R96)

- **Streams (R91).** A tool whose result is `Stream[T]` sends each item with `yield value`; `emit` is no longer a name. The body is
  a plain generator in all three runs (an async generator in TypeScript), so a failure in it arrives when the stream is read, not
  when the tool is called. `yield value` is allowed only as a statement in the body of such a tool. It is refused in a helper, in a
  scope and in a tool with another result; `yield from`, a bare `yield` in a tool, and a stream tool with no `yield value` are
  refused. `return` in a stream tool only ends it.

- **Settings (R94).** The surface fills a settings parameter: the caller of `run` gives `settings={"tts.voice": "M2"}`, by setting name,
  or passes the class as a value (`cfg=Tts(voice="M2")`, or a plain object `{"voice": "M2"}`); a field with neither takes its literal
  default. A tool only reads the fields. `describe` has `requires` (the classes that the tool takes) and `settings` (each class, its
  fields, setting names, defaults and env hints); a settings parameter is not in `params`, as it is not for the person. A settings
  class is a parameter type only: not a result, a record field, a store type or a list item, and no tool builds one. Two classes may
  name one setting only with the same type and default.

- **The failure contract for adapters (R95).** The runtime guards each adapter call (`ctx.adapter("name")` in the generated runs, the
  same guard in the direct run). A failure with a kind that the adapter did not declare in `errors=`, and any other exception, becomes
  a failure of the reserved kind `adapter`, with the message `adapter NAME failed with the undeclared kind 'K': TEXT` or
  `adapter NAME failed: TEXT` (the first line of the cause, 200 characters at most). `attempt` catches it. A scope adapter that fails
  before the body ends the call and the body does not run; one that fails after a body that gave a result keeps the result and the
  failure becomes a flag; after a body that failed the failure is dropped (rule 9.2.4). An example may give an adapter `fails`
  (`{"kind", "message"}`), `raises` (a foreign exception), or, for a scope, `enter_raises` and `exit_raises`: see `tests/examples/adapter-*`.
  `attempt` on a function whose result is `Stream[T]` is refused. The reserved kinds are the table of spec 8.5.2 (`http`, `unreachable`,
  `timeout`, `protocol`, `adapter`, `store`, `sealed`, `conflict`, `offline`, `index`, `value`); a service map or an adapter may not
  name one. `rt.js` and `rt.d.ts` are `rt.ts` compiled again (tsc 5.4.5; the same flags give the old files from the old source).

- **`Result[T]` is closed (R96).** `attempt` makes a `Result`, a local value with two states: `value` in the ok state, and `kind`, `message`
  and `status` in the failed state. The checker narrows by `r.ok` or `r.failed` in an `if`, a conditional expression and the left side
  of `and`, and refuses a read in the other state. It also refuses `Result` as a parameter, return, record-field, list-item or store
  type or a local annotation, and a call that constructs one. Before this change the checker enforced the read of `value` only.
  A helper returns a value or fails; its caller uses `attempt`. No fitted tool file broke a new rule.

## The TypeScript target

`generate_ts_files(ir)` writes the forms of one tool, with no compiler call (R71): `ts`, the checked module; `js`, the
no-build ES module; and `d.ts`, the declarations of the `js` form. Each imports `./rt.js`. Copy `rt.ts` beside the `ts` form,
and `rt.js` with `rt.d.ts` beside the `js` form. `rt.ts` is the source; `rt.js` and `rt.d.ts` are its build and are committed
(a test fails when they differ from the compiler's output). `generate_ts(ir)` gives the `ts` text.

A tool whose `targets` does not list `typescript` is refused with a diagnostic, and no stub is written (R70). The Python
generator does the same for `python`. An example may carry `"targets": [...]`; the header-only native example is Python only.

The module exports the record types, `Params`, `Adapters` and

```ts
run(svc: Svc, adapters: Adapters | null, opts: { params: Params, settings?, clock?, sleep?, stores?, today? })
  : Promise<{ value, json, flags, notes }>      // a failure rejects with ToolFail: kind, message, status
```

`svc.request(req)` answers `{status, body}`; a browser binds it to `fetch`. A stream reply is an iterable or async iterable
of events. `stores` is `{get, set, append}`. A scope adapter returns a function that takes `failed` and releases it.
Python is the reference: `rt.ts` gives `//`, `%`, `==`, `in`, `+` on lists, `len`, `sort_by`, string order, `str()` and
`urllib.parse.quote` the Python meaning. An `int` from a service is a whole number of magnitude at most 2**53 - 1 in every target (R88)
(R72): `3.0` is accepted as `3`, anything else fails with kind `protocol`. A condition is a `bool` (R73), so JavaScript truth is
Python truth. The two languages still differ here:

- A dict with integer-like keys is re-ordered by the JavaScript engine.
- A float with a whole value prints as an int (`str(3.0)` gives `3`).
- A record is a plain object: `repr` of a record has no class name.
- `fail(kind, message)` makes a new failure with no status (R74); both targets agree.

The tests need `node` and a TypeScript compiler, for the tests only: put `tsc` on `PATH`, or set `TOOLDEF_TSC`. The `ts` form is
type-checked, the examples replay on the `js` form, and a small consumer checks the `d.ts`. Without the tools the TypeScript
tests skip with that reason.

## The shell target

`python -m tooldef.gen_sh [--adapters a,b] [--out DIR] FILE.py...` writes `DIR/<tool>.sh` for each tool it accepts and prints a
coverage table: each tool, `generated` or `refused`, and the reason. `generate_sh(ir, adapters=None)` is the function. A generated
file is self-contained (the runtime `rt.sh` is pasted into it), runs under bash 3.2 or later and zsh 5.9, and needs `jq`.

```sh
./fits.sh '{"model": "fast"}'                     # parameters: one JSON object (default {})
TOOLDEF_SETTINGS='{"load.timeout": 60}' ./load.sh '{"model": "m"}'
./fits.sh --check [--install]                     # names each requirement (jq, curl, the shell), the install command, installs only with --install
```

A host passes exactly one argument, the parameters as JSON, and never forwards words from a model. `--check --install` needs
`TOOLDEF_ALLOW_INSTALL=1`: it installs a missing program only when that variable is set, and otherwise prints the command and does not run it.
A request address over about 128 KB fails with kind `unreachable` in the shell target (the kernel refuses one argument that long). A text value over 128 KB is handled.

Long lists: the time grows a little faster than the item count in bash 3.2, bash 4.3 and zsh. A list of 60,000 items takes some seconds.
Each string that is not plain ASCII starts one `jq`. That costs a few milliseconds with `jq` 1.7 and about 50 ms with `jq` 1.6, so a list of thousands of such strings takes minutes with `jq` 1.6.

Output. A whole-answer tool prints one line on stdout, `{"json": <answer>, "flags": [...], "notes": [...]}`. A stream tool prints one JSON
line for each item on stdout, and the flags and notes as one JSON line on stderr at the end. A failure prints `{"fail": {kind, message,
status?}}` on stderr and exits 2; a flag with an `exit` code gives that exit code (the largest wins).

How a value is held (spec 14.3): a record is one variable for each field (`fits__...`), a list of records is one array for each field with
the same index, a dict is a list of key and value rows, and an optional value has a flag variable. No variable name comes from data: every name
is a generator literal. Each value from a service, a store or the caller is decoded by one `jq` call written for its type, and checked against
that type (an `int` is an optional `-` and digits, at most 2**53 - 1; a string or key that holds U+001F is kind `protocol`) before it reaches
arithmetic, an index, a `printf` format or a name. Values enter `jq` through `--arg`. The file uses no `eval`, no namerefs and no associative
arrays; `tests/test_shell_security.py` checks that.

Failures (8.1.3): `tooldef_fail kind message [status]` sets `TOOLDEF_FAIL_KIND`, `TOOLDEF_FAIL_MESSAGE` and `TOOLDEF_FAIL_STATUS` and returns 1;
each generated call checks the return code and passes the failure up. `attempt` is `if ! f ...; then` with a read of the three variables.
`index` and `value` are not caught. A list inside a list element is checked by the decoder but not kept; a tool that reads one is refused.

Adapters. A hand-written body is the function `adapter__<name>`, with the arguments as `$1...`. It returns its result in `TOOLDEF_RESULT`
(`true` or `false` for a bool) or `TOOLDEF_RESULT_LIST` (a list of strings), and fails with `tooldef_fail`. The generated call guards it:
a non-zero return with no kind, or a kind the adapter did not declare, becomes kind `adapter`. A scope adapter is the pair
`adapter__<name>__enter` and `adapter__<name>__exit`; the generated `with` runs the exit part on every way out.

Transport. `tooldef_http method base path query-json body-json timeout [stream-mode]` is one function; define it again to replace it. It prints
`S <status>` (or `E timeout [text]`, `E unreachable [text]`; the text is the cause) and then the body. The default uses `curl`, takes the base from `TOOLDEF_CONFIG_<name>`, and
reads a secret from `TOOLDEF_SECRET_<name>_FILE` (a path) or `TOOLDEF_SECRET_<name>`. The secret reaches `curl` through a `-K` config on a
descriptor, never in argv. A stream is read whole by the default function, then printed line by line.

Messages from outside text (3.3.2). The error text of a service reply, the cause text of a transport failure and a decode message that
quotes a key are cut to 500 code points; then each C0, DEL and C1 character, each bidirectional override and mark, and each zero-width
character becomes U+FFFD. It is one `jq` filter (`TD_CLEAN` in `rt.sh`), the same set as `untrusted_text` in `rt.py`.

Settings (R94, 14.3.14). A settings class is a record that the entry fills before the tool runs. A class value given in the parameters
(`{"cfg": {"model": "m"}}`) is used as it is; a field it leaves out takes its default. Otherwise each field is read in this order: the
environment variable that the `env=` hint names (when it is set), the JSON object in `TOOLDEF_SETTINGS`, the default. A value from the
environment or the object is checked against the field type (`str`, `int` or `bool`; an environment bool is `true` or `false`), and a
wrong one is kind `protocol`.

Dates and sums. `iso_date` uses the date functions of `jq`, never `date`; a test pins the day by replacing `tooldef_today`. `sum` checks
each partial sum against 2**62 and the result against 2**53 - 1, so a 64-bit wrap cannot pass the final check.

Stores. The file binding is `tooldef_store_get|set|append`, under `$TOOLDEF_STATE` or `${XDG_STATE_HOME:-~/.local/state}/tooldef`: `set` writes
a temp file and renames it, `append` is one write, a list store is one JSON value on each line, folders are 0700 and files 0600. A store
kept `per=` a service reads the key part from `TOOLDEF_PER_<service>`.

Refused (and listed in the coverage table): a tool that uses a `float` anywhere in its closure (14.3.10), a tool whose `targets` lacks
`shell`, a tool that calls an adapter with no shell body (pass `adapters=`), a header-only tool, `bytes` (a shell string cannot hold NUL), a
list nested in a list element that the tool reads.

The example replay has a fourth column, `tests/test_examples_sh.py`: each example of each accepted tool becomes a case folder, a shell runs it
with a replay transport, and the result is compared with the recorded one. `TOOLDEF_SHELLS="label=command;..."` names the shells (default the host
`bash`; a command may be `podman run ... bash`); the run prints each shell's version. Needs `jq`. `shellcheck` runs on a generated file when present.

## Tests

```bash
pip install -e ../lackpy-lang -e ".[dev]"
pytest
```

The fitted example tools are in `tests/tools/`. They are fixtures: the tests run each one through every stage, and replay
the examples in `tests/examples/` against the generated module with a fake service. No test calls a device.
