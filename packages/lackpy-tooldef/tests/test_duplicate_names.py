"""R97 item C(3): a second top-level definition of one name is refused, not a silent replace. The test is in the style of
test_direct_canary: the checker refuses the file, `direct.load` raises CheckFailed, the canary is never made."""
import pytest
from test_direct_canary import BASE, ev, refused
from tooldef.check import check
from tooldef.source import load_file

DUP = {
    "a second tool": '@tool\ndef t(k: str) -> Out:\n    """Two."""\n    return read(k)\n',
    "a second record": "class Out(Record):\n    m: int\n",
    "a second service": 'svc = service("svc", bases={"a": "{addr}"}, config={"addr": str}, errors={}, timeout=10)\n',
    "a record over a function": "class read(Record):\n    m: int\n",
}


@pytest.mark.parametrize("row", DUP)
def test_a_second_definition_of_a_name_is_refused(row, tmp_path):
    p = tmp_path / "tool_main.py"
    p.write_text(BASE + DUP[row])
    refused(p, tmp_path)
    assert any("already defined" in d.message for d in check(load_file(p))), row


def test_a_sibling_that_defines_a_name_of_the_main_file_is_refused(tmp_path):
    (tmp_path / "helper.py").write_text("from tooldef import Record\nclass Out(Record):\n    m: int\n")
    p = tmp_path / "tool_main.py"
    p.write_text("from helper import Out\n" + BASE)
    refused(p, tmp_path)


def test_one_definition_of_each_name_is_still_accepted(tmp_path):
    p = tmp_path / "tool_main.py"
    p.write_text(BASE)
    assert check(load_file(p)) == []
