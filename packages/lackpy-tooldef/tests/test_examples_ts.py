"""The TypeScript target: every example file runs against the generated module under Node and gives the recorded result.

Needs `node` and `tsc` (a test-only tool: set TOOLDEF_TSC to a typescript compiler, or put `tsc` on PATH). Node 18 cannot strip
types, so each generated module is compiled to JavaScript first. Without either tool the tests skip, with the reason.
The package has no run-time dependency on either.
"""
import json, os, pathlib, shutil, subprocess

import pytest
from conftest import FIT
from replay import EXAMPLES, check, example_files, load_example
from tooldef.gen_ts import RT_TS, generate_ts
from tooldef.ir import build_tool_ir
from tooldef.source import load_file

HERE = pathlib.Path(__file__).resolve().parent
TSC = os.environ.get("TOOLDEF_TSC") or shutil.which("tsc")
NODE = shutil.which("node")
FILES = example_files()


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    if not NODE or not TSC:
        pytest.skip(f"needs node and tsc: node={NODE}, tsc={TSC} (set TOOLDEF_TSC)")
    root = tmp_path_factory.mktemp("ts")
    src, js = root / "src", root / "js"
    src.mkdir()
    shutil.copy(RT_TS, src / "rt.ts")
    for f in FILES:
        ex = load_example(f)
        if not (src / f"{ex['tool']}.ts").exists():
            (src / f"{ex['tool']}.ts").write_text(generate_ts(build_tool_ir(load_file(FIT / f"{ex['file']}.py"), ex["tool"])))
    cfg = json.loads((HERE / "ts" / "tsconfig.json").read_text())
    cfg["include"] = ["src/*.ts"]
    (root / "tsconfig.json").write_text(json.dumps(cfg))
    typed = subprocess.run([TSC, "-p", str(root), "--noEmit"], capture_output=True, text=True)
    emitted = subprocess.run([TSC, "-p", str(root), "--outDir", str(js)], capture_output=True, text=True)
    (js / "package.json").write_text('{"type": "module"}')
    ran = subprocess.run([NODE, str(HERE / "ts" / "replay.mjs"), str(js), str(EXAMPLES)], capture_output=True, text=True)
    return {"typed": typed, "emitted": emitted, "ran": ran, "out": json.loads(ran.stdout) if ran.returncode == 0 else {}}


def test_generated_modules_type_check(built):
    assert built["typed"].returncode == 0, built["typed"].stdout + built["typed"].stderr


def test_the_replay_ran(built):
    assert built["ran"].returncode == 0, built["ran"].stderr[-2000:]
    assert len(built["out"]) == len(FILES)


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_typescript_replays_the_example(built, path):
    ex = load_example(path)
    assert ex["name"] in built["out"], built["ran"].stderr[-2000:]
    assert check(ex, built["out"][ex["name"]]) == []
