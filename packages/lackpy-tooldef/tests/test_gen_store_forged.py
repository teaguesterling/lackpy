"""A generator writes the best_effort of a store into source. A forged IR must not put code there."""
import copy

import pytest
from tooldef.gen import generate
from tooldef.gen_ts import generate_ts_files
from tooldef.ir import build_tool_ir
from tooldef.source import load_source

SRC = ('from tooldef import tool, store\n'
       'log = store("log", list[str], default=[], best_effort=True)\n'
       '@tool\ndef t() -> int:\n    log.append("x")\n    return 1\n')
CODE = "False)\nimport os\nos.system('x')\n#"


def ir(best_effort):
    t = copy.deepcopy(build_tool_ir(load_source(SRC), "t"))
    t["defs"]["log"]["best_effort"] = best_effort
    return t


def test_a_real_bool_is_written_as_a_bool_in_both_generators():
    assert "StoreDecl('log', list[str], [], None, True)" in generate(ir(True))
    assert "null, true)" not in generate_ts_files(ir(False))["js"] and "[], null, false)" in generate_ts_files(ir(False))["js"]


@pytest.mark.parametrize("bad", [CODE, "True", 1, None, ["x"]])
def test_a_best_effort_that_is_not_a_bool_is_refused_and_no_code_is_written(bad):
    with pytest.raises(ValueError, match="best_effort"):
        generate(ir(bad))
    with pytest.raises(ValueError, match="best_effort"):
        generate_ts_files(ir(bad))
