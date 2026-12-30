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

## Tests

```bash
pip install -e ../lackpy-lang -e ".[dev]"
pytest
```

The fitted example tools are in `tests/tools/`. They are fixtures: the tests run each one through every stage, and run the
generated module against a fake service object. No test calls a device.
