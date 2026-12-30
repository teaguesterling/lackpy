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

`generate()` takes the IR that `build_tool_ir` made in the same process. It checks every name it writes, and refuses a body that binds a name the generated module uses or has an annotation without a value, but it does not check bodies otherwise, so an IR from an untrusted source is out of scope.

## What a tool file can say

- **Display hints.** A record field may carry `H(label="...", unit="...")` inside `Annotated`. A tool may carry
  `columns=[...]`, a list of fields of its returned record. A surface may ignore every hint. `describe` emits them under `display`.
- **Settings.** `setting("name", default, env="NAME")`. The `env` value is a hint that names a source. The language has
  no environment access. A surface that has an environment does a plain lookup.
- **State.** One kind: `store("name", T, default=..., per=service)`, with `get()`, `set(v)` and, on a list type,
  `append(x)`. `describe` lists each store a tool uses, and the ops it calls.
- **No regular expressions.** A tool uses the narrow built-ins. A regular-expression form is not in the language yet.

## Stores and bindings

The generated module defines each store, and a binding does the I/O. `run(svc, adapters, stores=binding, ...)` takes it.
`tooldef.files.FileStore(root, per={...})` is the file binding for Python:

- a value store is one JSON file. `set` writes a temp file in the same folder, then renames it;
- a list store is JSON lines. `append` is one write on a file opened for append, and `set` rewrites it through a temp file.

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

## Tests

```bash
pip install -e ../lackpy-lang -e ".[dev]"
pytest
```

The fitted example tools are in `tests/tools/`. They are fixtures: the tests run each one through every stage, and replay
the examples in `tests/examples/` against the generated module with a fake service. No test calls a device.
