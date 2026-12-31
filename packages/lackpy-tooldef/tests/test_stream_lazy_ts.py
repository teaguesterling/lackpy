"""R97 case 6: the TypeScript stream tool is an async generator, so its body runs on read, not on call (spec 10.3).

The test runs the no-build `.js` form under node. The generated module does not export the tool function, so the test appends
one export line to the generated text; the body is untouched. Needs node (tsc is not needed: the `.js` form is built by the generator)."""
import shutil, subprocess

import pytest
from tooldef.gen_ts import RT_JS, generate_ts_files
from tooldef.ir import build_tool_ir
from tooldef.source import load_file

NODE = shutil.which("node")

TOOL = '''
from tooldef import tool, flag, Stream

@tool(effect="control")
def two() -> Stream[str]:
    yield "first"
    flag("after", "this ran after the first yield")
    yield "second"
'''

MAIN = '''
import { Ctx } from "./rt.js";
import { _tool } from "./two.js";
const ctx = new Ctx(null, {}, { params: {} }, {}, 10, null, {});
const seen = [];
const gen = _tool(ctx);
seen.push(["called", ctx.flags.length]);
const a = await gen.next();
seen.push([a.value, ctx.flags.length]);
const b = await gen.next();
seen.push([b.value, ctx.flags.length]);
const c = await gen.next();
seen.push([c.done, ctx.flags.length]);
console.log(JSON.stringify(seen));
'''


def test_the_ts_body_after_the_first_yield_runs_only_when_the_second_item_is_read(tmp_path):
    if not NODE:
        pytest.skip("needs node")
    p = tmp_path / "two.py"
    p.write_text(TOOL)
    js = generate_ts_files(build_tool_ir(load_file(p), "two"))["js"] + "\nexport { two as _tool };\n"
    (tmp_path / "two.js").write_text(js)
    shutil.copy(RT_JS, tmp_path / "rt.js")
    (tmp_path / "package.json").write_text('{"type": "module"}')
    (tmp_path / "main.mjs").write_text(MAIN)
    r = subprocess.run([NODE, str(tmp_path / "main.mjs")], capture_output=True, text=True, cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    # [step, number of flags raised so far]: none at the call, none after the first item, one after the second
    assert r.stdout.strip() == '[["called",0],["first",0],["second",1],[true,1]]'
