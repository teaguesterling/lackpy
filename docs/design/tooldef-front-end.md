# tooldef: lackpy-lang as the front end of a tool definition language

Status: design note, 2026-12-29. Draft direction, nothing built. Written by Claude (Fable) for Teague.

## The idea

Tool code that calls an HTTP API (build the request, send it, read the answer, pass it on) gets written again in Python, bash, Rust and TypeScript. `tooldef` (a working name) is a way to write each tool once, as valid Python in a small fixed subset, and generate the other forms from it.

A tool file has five kinds of definition:

| Kind | What it is | Logic |
|---|---|---|
| service | addresses, auth, timeouts, error map of one API | none |
| record | a typed data shape (a class with fields only) | none |
| op | one HTTP exchange: a single `return get(...)` or `post(...)` | none |
| tool | a function that composes ops and adapters | the subset |
| adapter | a signature whose body is hand-written in each target | none |

The source is parsed with `ast`, checked, and turned into a JSON form. Back ends read that form and emit Python (standard library only), TypeScript, Rust and bash. The source also runs directly under Python, which is the reference. All forms must agree on recorded examples.

## What lackpy-lang already gives (v0.14.0)

- `grammar.py`: the allowed and forbidden AST node sets.
- `registry.py`: `Rule`, `Violation`, `Waiver`, `Context`.
- `validator.py`: `validate(program, allowed_names, extra_rules)`. `extra_rules` is the hook for a stricter tier.
- `tools/toolbox.py` in lackpy: `ToolSpec` and `ArgSpec`, close to a tool header.

## What tooldef needs from lackpy-lang

1. A "translatable" rule tier, narrower than the safety subset. It refuses `try`, `lambda`, `with` on anything but a scope adapter, generators, sets, slices, `/`, mutation of a list or dict, and truthiness of a value that is not a `bool`. It allows one list comprehension form.
2. A restricted `ClassDef`: a record class with annotated fields and defaults, and no methods. `ClassDef` is forbidden today.
3. A type-check pass: all tool parameters and results are annotated, and response data is typed at the op boundary.
4. A static rule for secrets: a secret value cannot enter an f-string, a result or a message.

## Rule for growth

A construct enters the translatable tier only with a lowering in every target, a recorded example, and a real tool that needs it.
