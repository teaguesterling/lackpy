"""The shell target: every example of every tool the generator accepts gives the recorded result, in the shell the test is given.

TOOLDEF_SHELLS names the shells, as `label=command` separated by `;` (a command may be a `podman run ... bash` line). The default is the
host `bash`. Each run prints the shell version it ran under (the `# shell:` line, with -s). A shell that cannot run gives a skip with
the reason, never a pass.
"""
import os, shlex, shutil

import pytest
from replay import applies, check, example_files, load_example
from replay_sh import prepare, result, run_cases

FILES = example_files()
SHELLS = [s.split("=", 1) for s in os.environ.get("TOOLDEF_SHELLS", "host=bash").split(";") if s.strip()]


@pytest.fixture(scope="module", params=SHELLS, ids=lambda s: s[0])
def ran(request, tmp_path_factory):
    label, cmd = request.param
    if not shutil.which("jq"):
        pytest.skip("needs jq")
    root = tmp_path_factory.mktemp("sh")
    cases, refused = {}, {}
    for f in FILES:
        ex = load_example(f)
        if not applies(ex, "shell"):
            continue
        d = prepare(ex, root)
        (refused if not hasattr(d, "name") or isinstance(d, Exception) else cases)[ex["name"]] = d
    version = run_cases(root, shlex.split(cmd))
    print(f"# shell: {label}: {version}")
    return {"root": root, "cases": cases, "refused": refused, "version": version}


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_shell_replays_the_example(ran, path):
    ex = load_example(path)
    if not applies(ex, "shell"):
        pytest.skip("the example is not for the shell target")
    if ex["name"] in ran["refused"]:
        pytest.skip(f"the generator refuses this tool: {ran['refused'][ex['name']]}")
    got = result(ran["root"], ex)
    assert got is not None, "the shell wrote no result"
    assert check(ex, got) == [], f"{ran['version']}"
