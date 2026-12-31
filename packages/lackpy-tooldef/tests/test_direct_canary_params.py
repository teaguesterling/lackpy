"""R97 item C(2): keyword-only parameters and bare-name defaults. Same matrix as test_direct_canary: the checker must refuse the
file, `direct.load` must raise CheckFailed, and the canary must not exist."""
import pytest
from test_direct_canary import BASE, ev, refused

ROWS = {
    "keyword-only default is a call": ("def t(k: str)", "def t(k: str, *, z: int = EV)"),
    "keyword-only annotation is a call": ("def t(k: str)", "def t(k: str, *, z: EV = 1)"),
    "positional-only default is a call": ("def t(k: str)", "def t(k: str = EV, /)"),
    "vararg annotation is a call": ("def t(k: str)", "def t(k: str, *a: EV)"),
    "kwarg annotation is a call": ("def t(k: str)", "def t(k: str, **a: EV)"),
    "default is an attribute": ("def t(k: str)", "def t(k: str = __import__('os').sep)"),
    "default is a bare name": ("def t(k: str)", "def t(k: str = Out)"),
    "keyword-only default is a bare name": ("def t(k: str)", "def t(k: str, *, z: str = Out)"),
}


@pytest.mark.parametrize("row", ROWS)
def test_the_checker_refuses_the_file_and_nothing_runs(row, tmp_path):
    old, new = ROWS[row]
    p = tmp_path / "tool_main.py"
    p.write_text(BASE.replace(old, new.replace("EV", ev(tmp_path))))
    refused(p, tmp_path)
