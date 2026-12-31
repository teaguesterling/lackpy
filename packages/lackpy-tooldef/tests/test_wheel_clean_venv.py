"""The built wheel works alone (release prep).

Builds the sdist and the wheel, installs the wheel in an empty venv, and runs from a folder that holds no source tree:
the check, the three generators, and the runtime files the generators read must all be there. The dependency
`lackpy-lang` comes from the package index, not from this repository.
"""
import json, pathlib, shutil, subprocess, sys, tarfile, venv, zipfile

import pytest

from conftest import FIT

PKG = pathlib.Path(__file__).resolve().parents[1]
RUNTIME = ["rt.ts", "rt.js", "rt.d.ts", "rt.sh", "rt.py"]

SCRIPT = r'''
import json, pathlib, sys
import tooldef
from tooldef.check import check_report
from tooldef.gen import generate, load_module
from tooldef.gen_sh import generate_sh
from tooldef.gen_ts import generate_ts_files, RT_TS, RT_JS, RT_DTS
from tooldef.ir import build_tool_ir, tools_of_file
from tooldef.source import load_file

pkg = pathlib.Path(tooldef.__file__).resolve().parent
src = pathlib.Path(sys.argv[1])
assert "src" not in pkg.parts[-3:], pkg                 # the installed copy, not the source tree
defs = load_file(src)
report = check_report(defs)
assert not report.diagnostics, [str(d) for d in report.diagnostics]
tool = tools_of_file(defs, src.stem)[0]
ir = build_tool_ir(defs, tool)
py = generate(ir)
load_module(py)
ts = generate_ts_files(ir)
sh = generate_sh(ir)
assert py and ts["ts"] and ts["js"] and ts["d.ts"] and sh
files = sorted(p.name for p in pkg.iterdir() if p.is_file())
for p in (RT_TS, RT_JS, RT_DTS):
    assert p.is_file() and p.stat().st_size > 0, p
print(json.dumps({"pkg": str(pkg), "files": files, "tool": tool}))
'''


def run(cmd, **kw):
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, **kw)
    assert r.returncode == 0, f"{cmd}\n{r.stdout}\n{r.stderr}"
    return r.stdout


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp("wheel")
    dist = root / "dist"
    run([sys.executable, "-m", "build", "--outdir", dist, PKG])
    return dist


def test_sdist_and_wheel_hold_the_runtime_files(built):
    wheel, = built.glob("*.whl")
    sdist, = built.glob("*.tar.gz")
    with zipfile.ZipFile(wheel) as z:
        names = {pathlib.PurePosixPath(n).name for n in z.namelist() if n.startswith("tooldef/")}
    assert set(RUNTIME) <= names, sorted(set(RUNTIME) - names)
    with tarfile.open(sdist) as t:
        names = {pathlib.PurePosixPath(n).name for n in t.getnames()}
    assert set(RUNTIME) <= names, sorted(set(RUNTIME) - names)


def test_wheel_installed_in_a_clean_venv_checks_and_generates_all_three_targets(built, tmp_path):
    wheel, = built.glob("*.whl")
    env = tmp_path / "venv"
    venv.create(env, with_pip=True)
    py = env / "bin" / "python"
    run([py, "-m", "pip", "install", "--quiet", wheel])           # lackpy-lang comes from the index
    work = tmp_path / "work"
    shutil.copytree(FIT, work, ignore=shutil.ignore_patterns("__pycache__"))   # a tool file may import its siblings
    tool_file = work / "disk.py"
    out = json.loads(run([py, "-I", "-c", SCRIPT, tool_file], cwd=work))
    assert set(RUNTIME) <= set(out["files"]), out["files"]
    assert str(PKG) not in out["pkg"]
