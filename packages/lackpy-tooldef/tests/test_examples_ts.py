"""The TypeScript target (R71): the checked `.ts` module is type-checked; the examples replay on the no-build `.js` module,
whose `.d.ts` is checked by a small consumer. The generator writes all three itself.

Needs `node` and `tsc` (a test-only tool: set TOOLDEF_TSC to a typescript compiler, or put `tsc` on PATH). Without either the
tests skip, with the reason. The package has no run-time dependency on either.
"""
import json, os, pathlib, shutil, subprocess

import pytest
from conftest import FIT
from replay import EXAMPLES, applies, check, example_files, load_example
from tooldef.gen_ts import RT_DTS, RT_JS, RT_TS, generate_ts_files
from tooldef.ir import build_tool_ir
from tooldef.source import load_file

HERE = pathlib.Path(__file__).resolve().parent
TSC = os.environ.get("TOOLDEF_TSC") or shutil.which("tsc")
NODE = shutil.which("node")
FILES = example_files()
RT_FLAGS = ["--target", "ES2022", "--module", "ES2022", "--moduleResolution", "Bundler", "--lib", "ES2022,DOM", "--strict",
            "--skipLibCheck", "--declaration"]


def need_tools():
    if not NODE or not TSC:
        pytest.skip(f"needs node and tsc: node={NODE}, tsc={TSC} (set TOOLDEF_TSC)")


def tsc(*args):
    return subprocess.run([TSC, *map(str, args)], capture_output=True, text=True)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    need_tools()
    root = tmp_path_factory.mktemp("ts")
    ts, nb = root / "ts", root / "nobuild"                      # the checked form, and the no-build form
    ts.mkdir()
    nb.mkdir()
    for f in (RT_TS,):
        shutil.copy(f, ts / f.name)
    for f in (RT_JS, RT_DTS):
        shutil.copy(f, nb / f.name)
    (nb / "package.json").write_text('{"type": "module"}')
    for f in FILES:
        ex = load_example(f)
        if not applies(ex, "typescript") or (nb / f"{ex['tool']}.js").exists():
            continue
        forms = generate_ts_files(build_tool_ir(load_file(FIT / f"{ex['file']}.py"), ex["tool"]))
        (ts / f"{ex['tool']}.ts").write_text(forms["ts"])
        (nb / f"{ex['tool']}.js").write_text(forms["js"])
        (nb / f"{ex['tool']}.d.ts").write_text(forms["d.ts"])
    cfg = json.loads((HERE / "ts" / "tsconfig.json").read_text())
    cfg["include"] = ["*.ts"]
    (ts / "tsconfig.json").write_text(json.dumps(cfg))
    typed = tsc("-p", ts, "--noEmit")
    ran = subprocess.run([NODE, str(HERE / "ts" / "replay.mjs"), str(nb), str(EXAMPLES)], capture_output=True, text=True)
    return {"typed": typed, "ran": ran, "nb": nb, "out": json.loads(ran.stdout) if ran.returncode == 0 else {}}


def test_the_checked_form_type_checks(built):
    assert built["typed"].returncode == 0, built["typed"].stdout + built["typed"].stderr


def test_the_declarations_of_the_no_build_form_type_check(built, tmp_path):
    """A consumer of the .js module through its .d.ts: the types name the real shapes, and a wrong call is refused."""
    nb = built["nb"]
    (nb / "use.ts").write_text(
        'import { run, FitAnswer, Params, ToolFail } from "./fits.js";\n'
        'const ok: Params = { model: "m" };\n'
        'async function go(svc: any): Promise<void> {\n'
        '  const r = await run(svc, { is_role: () => false, model_roles: () => [] }, { params: ok });\n'
        '  const a: FitAnswer = r.value;\n  const n: number = a.need;\n  void n;\n  void ToolFail;\n}\n'
        'void go;\n')
    cfg = {"compilerOptions": {"target": "ES2022", "module": "ES2022", "moduleResolution": "Bundler", "lib": ["ES2022", "DOM"],
                               "strict": True, "skipLibCheck": True, "noEmit": True}, "files": ["use.ts"]}
    (nb / "tsconfig.json").write_text(json.dumps(cfg))
    good = tsc("-p", nb)
    assert good.returncode == 0, good.stdout
    (nb / "use.ts").write_text(
        'import { run } from "./fits.js";\nconst bad: number = run;\nvoid bad;\n'
        'run(null as any, null, { params: { model: 1 } });\n')
    assert tsc("-p", nb).returncode != 0


def test_the_replay_ran(built):
    assert built["ran"].returncode == 0, built["ran"].stderr[-2000:]
    assert len(built["out"]) == len([f for f in FILES if applies(load_example(f), "typescript")])


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_typescript_replays_the_example(built, path):
    ex = load_example(path)
    if not applies(ex, "typescript"):
        pytest.skip("the example is not for the typescript target")
    assert ex["name"] in built["out"], built["ran"].stderr[-2000:]
    assert check(ex, built["out"][ex["name"]]) == []


def test_rt_js_and_rt_d_ts_are_the_build_of_rt_ts(tmp_path):
    """rt.js and rt.d.ts are committed; they must be what the compiler makes of rt.ts."""
    need_tools()
    shutil.copy(RT_TS, tmp_path / "rt.ts")
    done = tsc(tmp_path / "rt.ts", *RT_FLAGS, "--outDir", tmp_path / "out")
    assert done.returncode == 0, done.stdout
    assert (tmp_path / "out" / "rt.js").read_text() == RT_JS.read_text()
    assert (tmp_path / "out" / "rt.d.ts").read_text() == RT_DTS.read_text()
