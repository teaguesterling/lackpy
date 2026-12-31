"""The shell column of the example replay (R71 style): each example becomes a case folder, a shell runs it, and the result has the
same shape as the Python replay, so `replay.check` compares it with the recorded expectation."""
import json, pathlib, re, shlex, shutil, subprocess

from conftest import FIT
from replay import EXAMPLES, applies, example_files, load_example
from tooldef.gen_sh import Refuse, generate_sh
from tooldef.ir import build_tool_ir
from tooldef.source import load_file

HERE = pathlib.Path(__file__).resolve().parent
_cache = {}


def tool_ir(ex):
    return build_tool_ir(load_file(pathlib.Path(ex.get("dir", FIT)) / f"{ex['file']}.py"), ex["tool"])


def tool_text(ex):
    key = (str(ex.get("dir", "")), ex["file"], ex["tool"])
    if key not in _cache:
        try:
            _cache[key] = generate_sh(tool_ir(ex))
        except Refuse as e:
            _cache[key] = e
    return _cache[key]


def _res(v):
    if isinstance(v, bool):
        return f"TOOLDEF_RESULT={'true' if v else 'false'}"
    if isinstance(v, list):
        return "TOOLDEF_RESULT_LIST=(" + " ".join(shlex.quote(str(x)) for x in v) + ")"
    return f"TOOLDEF_RESULT={shlex.quote(str(v))}"


def adapters_sh(ad):
    out = []
    for name, spec in ad.items():
        if spec.get("scope"):
            out += [f"adapter__{name}__enter() {{ echo '\"lock\"' >> \"$LOG\"; }}", f"adapter__{name}__exit() {{ echo '\"unlock\"' >> \"$LOG\"; }}"]
        elif "fails" in spec:      # the adapter fails with a kind (a declared kind passes through; another becomes `adapter`)
            out.append(f"adapter__{name}() {{ tooldef_fail {shlex.quote(spec['fails']['kind'])} {shlex.quote(spec['fails']['message'])}; }}")
        elif "raises" in spec:     # a foreign exception: no kind, only text
            out.append(f"adapter__{name}() {{ tooldef_fail '' {shlex.quote(spec['raises'])}; }}")
        elif "returns" in spec:
            out.append(f"adapter__{name}() {{ {_res(spec['returns'])}; }}")
        else:
            cases = "".join(f"{shlex.quote(k)}) {_res(v)};; " for k, v in spec["by_arg"].items())
            out.append(f"adapter__{name}() {{ case \"$1\" in {cases}*) {_res(spec['default'])};; esac; }}")
    return "\n".join(out) + "\n"


def _no_surrogates(v):
    if isinstance(v, str):
        return re.sub("[\ud800-\udfff]", "\ufffd", v)
    if isinstance(v, dict):
        return {k: _no_surrogates(x) for k, x in v.items()}
    return [_no_surrogates(x) for x in v] if isinstance(v, list) else v


def prepare(ex, root):
    """write the case folder of one example; returns it, or the Refuse that explains why the tool has no shell file"""
    text = tool_text(ex)
    if isinstance(text, Refuse):
        return text
    d = pathlib.Path(root) / ex["name"]
    d.mkdir(parents=True)
    (d / "tool.sh").write_text(text)
    (d / "params.json").write_text(json.dumps(ex["params"]))
    (d / "settings.json").write_text(json.dumps(ex.get("settings") or {}))
    # jq 1.7 refuses a lone surrogate escape, and a shell string cannot hold one; the clean set turns it into U+FFFD, so the text
    # arrives as U+FFFD (the result of the example is the same)
    (d / "routes.json").write_text(json.dumps(_no_surrogates(ex["replies"])))
    (d / "adapters.sh").write_text(adapters_sh(ex["adapters"]))
    (d / "store").mkdir()
    for name, v in (ex.get("store_before") or {}).items():
        (d / "store" / name).write_text(json.dumps(v))
    if ex.get("no_store"):
        (d / "no_store").write_text("")
    if ex.get("store_fail"):
        (d / "store_fail.json").write_text(json.dumps(ex["store_fail"]))
    if ex.get("env"):
        (d / "env.json").write_text(json.dumps(ex["env"]))
    if ex.get("today"):
        (d / "today").write_text(ex["today"])
    if ex.get("clock") == "fake":
        (d / "fake_clock").write_text("")
    if tool_ir(ex)["stream"]:
        (d / "stream").write_text("")
    return d


def run_cases(root, shell_cmd):
    """run every case folder of root with the shell command (a list); returns the shell version line"""
    subprocess.run(["bash", str(HERE / "sh" / "run_all.sh"), str(root), *shell_cmd], check=True, timeout=3000)
    return (pathlib.Path(root) / "version.txt").read_text().strip()


def result(root, ex):
    p = pathlib.Path(root) / ex["name"] / "result.json"
    return json.loads(p.read_text()) if p.exists() else None
