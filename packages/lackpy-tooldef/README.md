# lackpy-tooldef

**Unpublished.** This package has no release and no PyPI upload. Its metadata carries `Private :: Do Not Upload`, and the
repository has no release workflow for it. A release waits for a second target and a second service that is not the
device service used in the examples here.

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
- **Settings.** `setting("name", default, env="NAME")`. The `env` value is a hint that names a source. The language has
  no environment access. A surface that has an environment does a plain lookup.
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
 "settings": {"load.timeout": 6},                     // optional: setting values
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
out = direct.run(mod.load, svc, adapters, stores=binding, settings={}, model="fast")   # the contract of a generated run()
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
  `BigInt`, so the result is exact as in Python.
- **The checker (R81).** It refuses a union other than `T | None`, a list or comprehension as the element of a comprehension,
  and a `stream=` value other than `"sse"` and `"ndjson"`. A float is refused in an f-string and as an index.
- **Service errors (R85.1).** `service(..., error_text="error")`: an error reply whose body is a JSON object with a string at
  that key has that string as the failure message.
- **`fail(kind, message, status=)` (R85.2).** Passes a status on; without it a failure has no status (R74).
- **`stream="ndjson"` (R85.3).** Each line of the body is one JSON object; the stream ends with the body. `done=` is for
  `"sse"` only. `tests/tools/chat_stream.py` is an example.
- **A `None` field is not sent (R85.4).** In a request body a record field whose value is `None` is left out; a dict keeps its
  `None` values, and so does a `Json` value (R85.5, which goes into the body unchanged).
- **`json_int(v)` (R85.6).** The whole number in the range of R72 inside a `Json` value, or `None`. `entries()` works over
  `dict[str, Json]`.
- **Floats (R85.7).** `/` gives a float and `sqrt(x)` is a built-in. An example compares numbers with a relative tolerance of
  1e-9 (`tests/replay.py: same`). A JavaScript number cannot tell `3` from `3.0`, so a float with a whole value is taken as an
  int in the range of 2**53 - 1. The shell generator refuses a float.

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
`S <status>` (or `E timeout`, `E unreachable`) and then the body. The default uses `curl`, takes the base from `TOOLDEF_CONFIG_<name>`, and
reads a secret from `TOOLDEF_SECRET_<name>_FILE` (a path) or `TOOLDEF_SECRET_<name>`. The secret reaches `curl` through a `-K` config on a
descriptor, never in argv. A stream is read whole by the default function, then printed line by line.

Stores. The file binding is `tooldef_store_get|set|append`, under `$TOOLDEF_STATE` or `${XDG_STATE_HOME:-~/.local/state}/tooldef`: `set` writes
a temp file and renames it, `append` is one write, a list store is one JSON value on each line, folders are 0700 and files 0600. A store
kept `per=` a service reads the key part from `TOOLDEF_PER_<service>`.

Refused (and listed in the coverage table): a tool that uses a `float` anywhere in its closure (14.3.10), a tool whose `targets` lacks
`shell`, a tool that calls an adapter with no shell body (pass `adapters=`), a header-only tool, `bytes` (a shell string cannot hold NUL), a
list nested in a list element that the tool reads, and a built-in with no shell form yet (`iso_date`).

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
