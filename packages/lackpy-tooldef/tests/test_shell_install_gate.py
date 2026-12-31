"""R110 (low 3, rule 14.3.23): `--check --install` runs the package installer only when TOOLDEF_ALLOW_INSTALL=1. Without it, the tool prints the command and
does not run it. Stubs stand in for `sudo` and `apt-get`; no real install is run. PATH holds only the stub folder, so `jq` and `curl` are missing."""
import os, pathlib, stat, subprocess

import pytest
from test_shell_large_values import RT_SH


def run(tmp_path, allow):
    d = tmp_path / "bin"
    d.mkdir(parents=True, exist_ok=True)
    for name in ("sudo", "apt-get"):
        p = d / name
        p.write_text(f'#!/bin/sh\necho "$0 $*" >> "{tmp_path}/called"\n')
        p.chmod(p.stat().st_mode | stat.S_IEXEC)
    env = {"PATH": str(d), "HOME": str(tmp_path)}
    if allow:
        env["TOOLDEF_ALLOW_INSTALL"] = "1"
    done = subprocess.run(["/usr/bin/bash", "-c", f'. "{RT_SH}"; tooldef_requirements --install'], capture_output=True, text=True, env=env, timeout=60)
    called = (tmp_path / "called").read_text() if (tmp_path / "called").exists() else ""
    return done, called


@pytest.mark.skipif(not os.path.exists("/usr/bin/bash"), reason="needs /usr/bin/bash")
def test_install_runs_only_with_the_allow_variable(tmp_path):
    done, called = run(tmp_path / "off", False)
    assert called == "", called                                                  # the sudo stub was never called
    assert "sudo apt-get install jq" in done.stdout and "sudo apt-get install curl" in done.stdout, done.stdout   # the command is printed
    assert "TOOLDEF_ALLOW_INSTALL=1" in done.stdout
    done, called = run(tmp_path / "on", True)
    assert called.count("sudo") == 2 and "apt-get install jq" in called and "apt-get install curl" in called, called
